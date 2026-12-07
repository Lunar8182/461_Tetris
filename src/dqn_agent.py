import math
import numpy as np
import torch
from torch import nn
from src.baseline import candidate_tensor
from src.replay_buffer import ReplayBuffer


class NoisyLinear(nn.Module):
    def __init__(self, inputs, outputs, sigma=0.5):
        super().__init__()
        bound = 1 / math.sqrt(inputs)
        self.weight = nn.Parameter(torch.empty(outputs, inputs).uniform_(-bound, bound))
        self.bias = nn.Parameter(torch.empty(outputs).uniform_(-bound, bound))
        self.weight_sigma = nn.Parameter(torch.full((outputs, inputs), sigma * bound))
        self.bias_sigma = nn.Parameter(torch.full((outputs,), sigma / math.sqrt(outputs)))
        self.register_buffer('weight_noise', torch.zeros(outputs, inputs))
        self.register_buffer('bias_noise', torch.zeros(outputs))
        self.reset_noise()

    def reset_noise(self):
        def noise(size):
            x = torch.randn(size, device=self.weight.device)
            return x.sign() * x.abs().sqrt()
        x = noise(self.weight.shape[1])
        y = noise(self.weight.shape[0])
        self.weight_noise.copy_(y.outer(x))
        self.bias_noise.copy_(y)

    def forward(self, x):
        if self.training:
            return nn.functional.linear(x, self.weight + self.weight_sigma * self.weight_noise,
                                        self.bias + self.bias_sigma * self.bias_noise)
        return nn.functional.linear(x, self.weight, self.bias)


class RainbowNetwork(nn.Module):
    def __init__(self, atoms=51):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(5, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU())
        self.value = nn.Sequential(NoisyLinear(64, 64), nn.ReLU(), NoisyLinear(64, atoms))
        self.advantage = nn.Sequential(NoisyLinear(64, 64), nn.ReLU(), NoisyLinear(64, atoms))

    def reset_noise(self):
        for layer in self.modules():
            if isinstance(layer, NoisyLinear):
                layer.reset_noise()

    def forward(self, states):
        #pool legal after-states for the shared value and center their advantages
        encoded = self.encoder(states)
        value = self.value(encoded.mean(dim=0, keepdim=True))
        advantage = self.advantage(encoded)
        return (value + advantage - advantage.mean(dim=0, keepdim=True)).softmax(dim=-1)


class DQNAgent:
    def __init__(self, gamma=0.99, capacity=50000, batch_size=32, learning_rate=0.001,
                 target_interval=250, n_steps=3, v_min=-10, v_max=400, seed=42, device="cpu"):
        torch.manual_seed(seed)
        self.device = torch.device(device)
        self.online = RainbowNetwork().to(self.device)
        self.target = RainbowNetwork().to(self.device)
        self.target.load_state_dict(self.online.state_dict())
        self.target.requires_grad_(False)
        self.support = torch.linspace(v_min, v_max, 51, device=self.device)
        self.optimizer = torch.optim.Adam(self.online.parameters(), lr=learning_rate)
        self.replay = ReplayBuffer(capacity, n_steps, gamma, seed=seed)
        self.batch_size = batch_size
        self.target_interval = target_interval
        self.updates = 0

    @torch.no_grad()
    def choose_action(self, candidates, training=False):
        if not candidates:
            return None
        self.online.train(training)
        if training:
            self.online.reset_noise()
        states = candidate_tensor(candidates).to(self.device)
        values = self.online(states) @ self.support
        return candidates[int(values.argmax())]

    def remember(self, candidates, action_index, reward, next_candidates, done):
        states = candidate_tensor(candidates).numpy()
        next_states = candidate_tensor(next_candidates).numpy() if next_candidates else np.empty((0, 5), dtype=np.float32)
        self.replay.add(states, action_index, reward, next_states, done or not next_candidates)

    @torch.no_grad()
    def _project(self, reward, discount, done, next_states):
        #double dqn selects with the online network and evaluates with the target
        if done:
            probabilities = torch.ones_like(self.support) / len(self.support)
            values = torch.full_like(self.support, reward)
        else:
            states = torch.from_numpy(next_states).to(self.device)
            action = int((self.online(states) @ self.support).argmax())
            probabilities = self.target(states)[action]
            values = reward + discount * self.support
        #project the discounted distribution onto the fixed c51 support
        values = values.clamp(float(self.support[0]), float(self.support[-1]))
        positions = ((values - self.support[0]) / (self.support[1] - self.support[0])).clamp(0, 50)
        lower = positions.floor().long()
        upper = positions.ceil().long()
        result = torch.zeros_like(self.support)
        result.index_add_(0, lower, probabilities * (upper - positions + (lower == upper)))
        result.index_add_(0, upper, probabilities * (positions - lower))
        return result

    def train_step(self):
        if len(self.replay) < self.batch_size:
            return None
        beta = min(1.0, 0.4 + 0.6 * self.updates / 100000)
        batch, indices, weights = self.replay.sample(self.batch_size, beta)
        self.online.train()
        self.target.train()
        self.online.reset_noise()
        self.target.reset_noise()
        losses = []
        priorities = []
        for states, action, reward, next_states, done, discount in batch:
            state_tensor = torch.from_numpy(states).to(self.device)
            prediction = self.online(state_tensor)[action].clamp_min(1e-8)
            target = self._project(reward, discount, done, next_states)
            losses.append(-(target * prediction.log()).sum())
            priorities.append(float((target * (target.clamp_min(1e-8).log() - prediction.detach().log())).sum().clamp_min(0)))
        weight_tensor = torch.from_numpy(weights).to(self.device)
        loss = (torch.stack(losses) * weight_tensor).mean()
        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.online.parameters(), 10)
        self.optimizer.step()
        self.replay.update(indices, priorities)
        self.updates += 1
        if self.updates % self.target_interval == 0:
            self.target.load_state_dict(self.online.state_dict())
        return loss.item()

    def save(self, path):
        torch.save({'model': self.online.state_dict(), 'support': self.support}, path)

    def load(self, path):
        checkpoint = torch.load(path, map_location=self.device, weights_only=True)
        self.online.load_state_dict(checkpoint['model'])
        self.target.load_state_dict(checkpoint['model'])
        self.support = checkpoint["support"].to(self.device)
        self.online.eval()
