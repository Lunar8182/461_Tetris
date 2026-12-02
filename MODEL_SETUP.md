# Person 2: baseline and Rainbow DQN

Run from the repository root. Python 3.10+ is required by the existing environment.
Install dependencies: `python -m pip install -r requirements.txt`.
Run unit tests: `python -m unittest discover -s tests -v`.

## Supervised baseline
Generate the existing dataset using `python -m src.collect_data --seed 42`.
The CSV only contains selected placements, so replay each episode using the original seed to reconstruct the alternative placements. Do not shuffle individual rows or change the environment version before replay. Split by complete episodes before training to avoid leakage. Example:

```python
import pandas as pd
from src.baseline import Baseline, collect_examples
rows = pd.read_csv('data/tetris_dataset.csv')
episodes = sorted(rows.episode.unique())
cut = int(len(episodes) * .8)
train = rows[rows.episode.isin(episodes[:cut])]
model = Baseline()
print(model.fit(collect_examples(train, seed=42)))
model.save('baseline.pt')
```

## Rainbow training interface
The following minimal loop is an integration example, not a benchmark. The reward is the environment's cleared-line count with a terminal penalty of 1; agree on this with Person 3. The C51 support [-10,400] is provisional and should be monitored for clipping. Use identical held-out environment seeds and evaluation limits for both models. Evaluation uses `choose_action(candidates)` without noise.

```python
from src.tetris_env import AfterStateTetrisEnv
from src.dqn_agent import DQNAgent

env = AfterStateTetrisEnv(seed=42)
agent = DQNAgent(seed=42)
for episode in range(100):
    env.reset(seed=42 + episode)
    candidates = env.get_candidate_states()
    for step in range(1000):
        if not candidates:
            break
        chosen = agent.choose_action(candidates, training=True)
        index = next(i for i, c in enumerate(candidates) if c is chosen)
        _, lines, done, _ = env.step(chosen['rotation'], chosen['col'])
        next_candidates = [] if done else env.get_candidate_states()
        terminal = done or not next_candidates
        #treat the step cap as a terminal boundary for this example
        agent.remember(candidates, index, lines - int(terminal), next_candidates,
                       terminal or step == 999)
        agent.train_step()
        if terminal:
            break
        candidates = next_candidates
    print(episode, env.total_lines)
agent.save('rainbow.pt')
```

Rainbow uses double selection/evaluation, prioritized replay with importance weights, candidate-aware dueling streams, three-step returns, C51 and factorized noisy layers. This is an adaptation to variable legal after-state sets, not the original fixed-action Atari architecture. Checkpoints contain inference weights, not full training state. CPU implementation; candidate groups are processed separately for clarity. No claim of superior performance is made without experiments. Synthetic unit tests cover training, projection and terminal replay flushing; full environment training has not been run. Existing teammate files are not included or changed.

Reference: Hessel et al., Rainbow: Combining Improvements in Deep Reinforcement Learning, https://arxiv.org/abs/1710.02298
