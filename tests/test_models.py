import unittest
import numpy as np
import torch
from src.baseline import Baseline, FEATURES
from src.dqn_agent import DQNAgent
from src.replay_buffer import ReplayBuffer


def candidates():
    return [{'rotation': 0, 'col': i, 'features': dict(zip(FEATURES, [i, 0, 2, 4, 2]))}
            for i in range(3)]


class ModelTests(unittest.TestCase):
    def test_baseline(self):
        model = Baseline()
        c = candidates()
        self.assertTrue(np.isfinite(model.fit([(c, 2)], epochs=2)).all())
        self.assertIn(model.choose_action(c), c)

    def test_rainbow(self):
        agent = DQNAgent(batch_size=2, target_interval=1)
        c = candidates()
        for _ in range(4):
            agent.remember(c, 1, 1, [], True)
        self.assertTrue(np.isfinite(agent.train_step()))
        self.assertIn(agent.choose_action(c), c)
        self.assertAlmostEqual(float(agent._project(1, .99, True, None).sum()), 1, places=5)
        self.assertAlmostEqual(float(agent._project(1, .99, False, np.zeros((3, 5), dtype=np.float32)).sum()), 1, places=5)

    def test_multistep(self):
        buffer = ReplayBuffer(n_steps=3, gamma=.5)
        x = np.zeros((2, 5))
        buffer.add(x, 0, 1, x, False)
        buffer.add(x, 0, 2, x, True)
        self.assertEqual(len(buffer), 2)
        self.assertEqual(buffer.memory[0][2], 2)
        self.assertEqual(buffer.memory[1][2], 2)


if __name__ == '__main__':
    unittest.main()
