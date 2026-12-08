
import argparse
import csv
import json
import random
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from src.tetris_env import AfterStateTetrisEnv
from src.dqn_agent import DQNAgent


def train(args):
    torch.set_num_threads(1)

    # Make training reproducible
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    rng = np.random.default_rng(args.seed)

    # Create a folder for each experiment
    output = Path("results") / f"{args.name}_seed{args.seed}"
    output.mkdir(parents=True, exist_ok=False)

    # Save experiment settings
    with open(output / "config.json", "w") as file:
        json.dump(vars(args), file, indent=4)

    # Initialize the environment and agent
    env = AfterStateTetrisEnv(seed=args.seed)

    agent = DQNAgent(
        seed=args.seed,
        gamma=args.gamma,
        capacity=args.capacity,
        device=args.device
    )

    print(f"Training device: {agent.device}", flush=True)

    if agent.device.type == "cuda":
        print(
            f"GPU: {torch.cuda.get_device_name(agent.device)}",
            flush=True
        )

    def save_snapshot(path):
        temporary = path.with_suffix('.tmp')
        agent.save(str(temporary))
        temporary.replace(path)

    if args.checkpoint_every:
        checkpoint_dir = output / "checkpoints"
        checkpoint_dir.mkdir()

    start = perf_counter()
    total_steps = 0
    episode = 0

    with open(output / "training.csv", "w", newline="") as file:
        writer = csv.writer(file)

        writer.writerow([
            "episode",
            "episode_seed",
            "training_steps",
            "lines_cleared",
            "pieces_placed",
            "reward",
            "average_loss",
            "training_updates",
            "truncated",
            "elapsed_seconds"
        ])

        while total_steps < args.steps:
            episode += 1

            episode_seed = int(rng.integers(0, 2**32))
            env.reset(seed=episode_seed)

            candidates = env.get_candidate_states()

            losses = []
            total_reward = 0
            truncated = False

            while candidates and total_steps < args.steps:

                chosen = agent.choose_action(
                    candidates,
                    training=True
                )

                index = next(
                    i for i, candidate in enumerate(candidates)
                    if candidate is chosen
                )

                _, lines, done, _ = env.step(
                    chosen["rotation"],
                    chosen["col"]
                )

                total_steps += 1

                next_candidates = (
                    [] if done
                    else env.get_candidate_states()
                )

                terminal = done or not next_candidates
                truncated = (
                    total_steps == args.steps
                    and not terminal
                )

                boundary = terminal or truncated

                reward = lines - int(terminal)
                total_reward += reward

                agent.remember(
                    candidates,
                    index,
                    reward,
                    next_candidates,
                    boundary
                )

                loss = agent.train_step()

                if loss is not None:
                    losses.append(float(loss))

                if (args.checkpoint_every and
                        total_steps % args.checkpoint_every == 0):
                    snapshot = checkpoint_dir / f"step_{total_steps:07d}.pt"
                    save_snapshot(snapshot)
                    print(f"Checkpoint saved: {snapshot}", flush=True)

                if total_steps % 250 == 0:
                    print(
                        f"Progress: {total_steps}/{args.steps} moves",
                        flush=True
                    )

                if boundary:
                    break

                candidates = next_candidates

            average_loss = (
                sum(losses) / len(losses)
                if losses else None
            )

            elapsed = perf_counter() - start

            writer.writerow([
                episode,
                episode_seed,
                total_steps,
                env.total_lines,
                env.pieces_placed,
                total_reward,
                average_loss,
                agent.updates,
                truncated,
                round(elapsed, 2)
            ])

            file.flush()

            print(
                f"Episode: {episode} | "
                f"Steps: {total_steps}/{args.steps} | "
                f"Lines: {env.total_lines} | "
                f"Pieces: {env.pieces_placed} | "
                f"Loss: {average_loss}",
                flush=True
            )

    # Save trained model
    model_path = output / "rainbow.pt"
    save_snapshot(model_path)

    print("\n--- Experiment Complete ---")
    print(f"Experiment: {args.name}")
    print(f"Training moves: {total_steps}")
    print(f"Training updates: {agent.updates}")
    print(f"Elapsed time: {perf_counter() - start:.2f} seconds")
    print(f"Results saved to: {output}")


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--name", default="default")
    parser.add_argument("--steps", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--capacity", type=int, default=50000)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")

    parser.add_argument("--checkpoint-every", type=int, default=10000,
                        help="Save inference weights every N moves (0 disables).")

    args = parser.parse_args()

    if args.checkpoint_every < 0:
        parser.error("--checkpoint-every must be nonnegative")

    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA was requested but is not available.")

    if args.steps < 1:
        parser.error("--steps must be positive")

    if args.capacity < 32:
        parser.error("--capacity must be at least 32")

    if not 0 <= args.gamma <= 1:
        parser.error("--gamma must be between 0 and 1")

    train(args)


if __name__ == "__main__":
    main()
