
from pathlib import Path
from time import perf_counter

import torch

from src.tetris_env import AfterStateTetrisEnv
from src.dqn_agent import DQNAgent


def main():
    # Limit CPU threads for this small local test
    torch.set_num_threads(1)

    # Initialize environment and agent
    env = AfterStateTetrisEnv(seed=42)
    agent = DQNAgent(seed=42)

    episodes = 5
    max_steps = 100

    start_time = perf_counter()

    for episode in range(episodes):

        env.reset(seed=42 + episode)
        candidates = env.get_candidate_states()

        losses = []
        total_reward = 0

        for step in range(max_steps):

            if not candidates:
                break

            # Select a placement
            chosen = agent.choose_action(
                candidates,
                training=True
            )

            index = next(
                i for i, candidate in enumerate(candidates)
                if candidate is chosen
            )

            # Execute the selected move
            _, lines, done, _ = env.step(
                chosen["rotation"],
                chosen["col"]
            )

            next_candidates = (
                [] if done
                else env.get_candidate_states()
            )

            terminal = done or not next_candidates
            boundary = terminal or step == max_steps - 1

            # Reward line clears and penalize game over
            reward = lines - int(terminal)
            total_reward += reward

            # Store gameplay experience
            agent.remember(
                candidates,
                index,
                reward,
                next_candidates,
                boundary
            )

            # Train the neural network
            loss = agent.train_step()

            if loss is not None:
                losses.append(loss)

            if boundary:
                break

            candidates = next_candidates

        average_loss = (
            sum(losses) / len(losses)
            if losses else None
        )

        print(
            f"Episode {episode + 1}/{episodes} | "
            f"Lines: {env.total_lines} | "
            f"Pieces: {env.pieces_placed} | "
            f"Reward: {total_reward} | "
            f"Loss: {average_loss}",
            flush=True
        )

    # Save the trained model
    Path("models").mkdir(exist_ok=True)

    model_path = "models/rainbow_smoke_test.pt"
    agent.save(model_path)

    elapsed = perf_counter() - start_time

    print("\n--- Training Summary ---")
    print(f"Training updates: {agent.updates}")
    print(f"Elapsed time: {elapsed:.2f} seconds")
    print(f"Model saved to: {model_path}")

    if agent.updates == 0:
        print("Warning: Not enough experiences to train.")
    else:
        print("Smoke test complete.")


if __name__ == "__main__":
    main()
