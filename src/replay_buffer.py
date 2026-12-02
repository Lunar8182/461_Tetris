from collections import deque
import numpy as np


class ReplayBuffer:
    def __init__(self, capacity=50000, n_steps=3, gamma=0.99, alpha=0.6, seed=None):
        self.capacity = capacity
        self.n_steps = n_steps
        self.gamma = gamma
        self.alpha = alpha
        self.rng = np.random.default_rng(seed)
        self.memory = []
        self.priorities = np.zeros(capacity, dtype=np.float64)
        self.pending = deque()
        self.position = 0

    def __len__(self):
        return len(self.memory)

    def _store(self):
        states, action, _, _, _ = self.pending[0]
        reward = 0.0
        for i, (_, _, r, next_states, done) in enumerate(self.pending):
            reward += self.gamma ** i * r
            if done or i + 1 == self.n_steps:
                break
        transition = (states, action, reward, next_states, done, self.gamma ** (i + 1))
        priority = max(1.0, self.priorities[:len(self.memory)].max(initial=0))
        if len(self.memory) < self.capacity:
            self.memory.append(transition)
        else:
            self.memory[self.position] = transition
        self.priorities[self.position] = priority
        self.position = (self.position + 1) % self.capacity
        self.pending.popleft()

    def add(self, states, action, reward, next_states, done):
        self.pending.append((states.copy(), action, reward, next_states.copy(), done))
        if len(self.pending) >= self.n_steps:
            self._store()
        #flush shorter returns at the end of each episode
        if done:
            while self.pending:
                self._store()

    def sample(self, size, beta):
        probabilities = self.priorities[:len(self.memory)] ** self.alpha
        probabilities /= probabilities.sum()
        indices = self.rng.choice(len(self.memory), size, replace=True, p=probabilities)
        weights = (len(self.memory) * probabilities[indices]) ** (-beta)
        weights /= weights.max()
        return [self.memory[i] for i in indices], indices, weights.astype(np.float32)

    def update(self, indices, losses):
        for i, loss in zip(indices, losses):
            self.priorities[i] = float(loss) + 1e-5
