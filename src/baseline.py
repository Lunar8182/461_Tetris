import numpy as np
import torch
from torch import nn

FEATURES = ('lines_cleared', 'holes', 'bumpiness', 'aggregate_height', 'max_height')
SCALE = np.array([4, 200, 180, 200, 20], dtype=np.float32)


def feature_vector(candidate):
    return np.array([candidate['features'][key] for key in FEATURES], dtype=np.float32) / SCALE


def candidate_tensor(candidates):
    return torch.from_numpy(np.stack([feature_vector(c) for c in candidates]))


class Baseline(nn.Module):
    def __init__(self):
        super().__init__()
        self.network = nn.Sequential(nn.Linear(5, 64), nn.ReLU(),
                                     nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 1))

    def forward(self, states):
        return self.network(states).squeeze(-1)

    def fit(self, examples, epochs=10, learning_rate=0.001):
        #rank the demonstrated placement against all alternatives
        examples = list(examples)
        if not examples:
            raise ValueError('No training examples')
        optimizer = torch.optim.Adam(self.parameters(), lr=learning_rate)
        history = []
        for _ in range(epochs):
            self.train()
            losses = []
            for candidates, chosen_index in examples:
                logits = self(candidate_tensor(candidates)).unsqueeze(0)
                loss = nn.functional.cross_entropy(logits, torch.tensor([chosen_index]))
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                losses.append(loss.item())
            history.append(float(np.mean(losses)))
        return history

    @torch.no_grad()
    def choose_action(self, candidates):
        if not candidates:
            return None
        self.eval()
        return candidates[int(self(candidate_tensor(candidates)).argmax())]

    def save(self, path):
        torch.save(self.state_dict(), path)

    def load(self, path):
        self.load_state_dict(torch.load(path, map_location='cpu', weights_only=True))
        self.eval()


def collect_examples(rows, seed=42):
    #reconstruct candidate groups by replaying the recorded actions
    from src.tetris_env import AfterStateTetrisEnv
    env = AfterStateTetrisEnv()
    examples = []
    for episode, group in rows.groupby('episode', sort=True):
        env.reset(seed=seed + int(episode))
        for _, row in group.sort_values('step').iterrows():
            if env.done or env.current_piece != row['piece'] or env.pieces_placed != int(row['step']):
                raise ValueError('Dataset does not match environment replay or seed')
            candidates = env.get_candidate_states()
            index = next((i for i, c in enumerate(candidates)
                          if c['rotation'] == row['rotation'] and c['col'] == row['col']), None)
            if index is None or any(candidates[index]['features'][k] != row[k] for k in FEATURES):
                raise ValueError('Recorded placement does not match replay')
            examples.append((candidates, index))
            env.step(int(row['rotation']), int(row['col']))
    return examples
