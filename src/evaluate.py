
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from src.tetris_env import AfterStateTetrisEnv
from src.dqn_agent import DQNAgent
from src.baseline import Baseline


def evaluate(args):
    torch.set_num_threads(1)

    # Load the selected trained model
    if args.model_type == "rainbow":
        model = DQNAgent()
    else:
        model = Baseline()

    model.load(args.checkpoint)

    env = AfterStateTetrisEnv()
    results = []

    start_time = perf_counter()

    # Evaluate on reproducible game sequences
    for game in range(args.games):

        seed = args.start_seed + game
        env.reset(seed=seed)

        total_reward = 0
        terminal = False
        game_start = perf_counter()

        for step in range(args.max_steps):

            candidates = env.get_candidate_states()

            if not candidates:
                terminal = True
                break

            # Choose a move without training
            if args.model_type == "rainbow":
                chosen = model.choose_action(
                    candidates,
                    training=False
                )
            else:
                chosen = model.choose_action(candidates)

            # Execute the selected move
            _, lines, done, _ = env.step(
                chosen["rotation"],
                chosen["col"]
            )

            terminal = done or not env.get_candidate_states()

            total_reward += lines - int(terminal)

            if terminal:
                break

        truncated = not terminal

        elapsed = perf_counter() - game_start

        results.append({
            "model": args.name,
            "game": game + 1,
            "seed": seed,
            "lines_cleared": env.total_lines,
            "pieces_placed": env.pieces_placed,
            "reward": total_reward,
            "truncated": truncated,
            "elapsed_seconds": elapsed
        })

        print(
            f"Game {game + 1}/{args.games} | "
            f"Seed: {seed} | "
            f"Lines: {env.total_lines} | "
            f"Pieces: {env.pieces_placed} | "
            f"Truncated: {truncated}",
            flush=True
        )

    # Convert gameplay results into a table
    df = pd.DataFrame(results)

    output = Path("results") / "evaluation"
    output.mkdir(parents=True, exist_ok=True)

    csv_path = output / f"{args.name}.csv"
    summary_path = output / f"{args.name}_summary.json"

    # Refuse to overwrite existing results
    if csv_path.exists() or summary_path.exists():
        raise FileExistsError(
            "Evaluation results already exist. "
            "Choose a different --name."
        )

    df.to_csv(csv_path, index=False)

    # Calculate overall performance statistics
    summary = {
        "model": args.name,
        "model_type": args.model_type,
        "checkpoint": args.checkpoint,
        "games": args.games,
        "start_seed": args.start_seed,
        "max_steps": args.max_steps,

        "mean_lines": float(df["lines_cleared"].mean()),
        "median_lines": float(df["lines_cleared"].median()),
        "std_lines": float(df["lines_cleared"].std()),
        "variance_lines": float(df["lines_cleared"].var()),
        "min_lines": int(df["lines_cleared"].min()),
        "max_lines": int(df["lines_cleared"].max()),

        "mean_pieces": float(df["pieces_placed"].mean()),
        "std_pieces": float(df["pieces_placed"].std()),
        "mean_reward": float(df["reward"].mean()),

        "truncated_games": int(df["truncated"].sum()),
        "evaluation_seconds": perf_counter() - start_time
    }

    with open(summary_path, "w") as file:
        json.dump(summary, file, indent=4)

    print("\n--- Evaluation Summary ---")
    print(f"Model: {args.name}")
    print(f"Games evaluated: {args.games}")
    print(f"Average lines: {summary['mean_lines']:.2f}")
    print(f"Median lines: {summary['median_lines']:.2f}")
    print(f"Standard deviation: {summary['std_lines']:.2f}")
    print(f"Variance: {summary['variance_lines']:.2f}")
    print(f"Maximum lines: {summary['max_lines']}")
    print(f"Average pieces: {summary['mean_pieces']:.2f}")
    print(f"Games reaching move limit: {summary['truncated_games']}")
    print(f"Results saved to: {csv_path}")
    print(f"Summary saved to: {summary_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate trained Tetris models."
    )

    parser.add_argument("--name", required=True)

    parser.add_argument(
        "--model-type",
        choices=["rainbow", "baseline"],
        required=True
    )

    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--games", type=int, default=30)
    parser.add_argument("--start-seed", type=int, default=100000)
    parser.add_argument("--max-steps", type=int, default=1000)

    args = parser.parse_args()

    if args.games < 2:
        parser.error("--games must be at least 2")

    if args.max_steps < 1:
        parser.error("--max-steps must be positive")

    if args.start_seed < 0:
        parser.error("--start-seed must be nonnegative")

    if not Path(args.checkpoint).is_file():
        parser.error("Model checkpoint does not exist")

    evaluate(args)


if __name__ == "__main__":
    main()
