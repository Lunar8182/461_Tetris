
import argparse
import json
import random
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from src.baseline import Baseline, collect_examples


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--name", default="baseline_pilot")
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--data-seed", type=int, default=42)

    args = parser.parse_args()

    torch.set_num_threads(1)

    # Reproducible model initialization
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    start = perf_counter()

    # Load the gameplay dataset
    rows = pd.read_csv(args.dataset)

    # Split by entire episodes
    episodes = sorted(rows["episode"].unique())

    if len(episodes) < 2:
        raise ValueError("At least two episodes are required.")

    cut = int(len(episodes) * 0.8)

    train_episodes = episodes[:cut]
    test_episodes = episodes[cut:]

    train_rows = rows[
        rows["episode"].isin(train_episodes)
    ]

    test_rows = rows[
        rows["episode"].isin(test_episodes)
    ]

    print(f"Total dataset rows: {len(rows)}")
    print(f"Training rows: {len(train_rows)}")
    print(f"Held-out rows: {len(test_rows)}")

    output = Path("results") / f"{args.name}_seed{args.seed}"
    output.mkdir(parents=True, exist_ok=False)

    # Reconstruct all possible placements
    print("Preparing training examples...", flush=True)

    examples = collect_examples(
        train_rows,
        seed=args.data_seed
    )

    print(f"Training examples: {len(examples)}")
    print("Training supervised model...", flush=True)

    model = Baseline()

    training_start = perf_counter()

    history = model.fit(
        examples,
        epochs=args.epochs,
        learning_rate=0.001
    )

    training_seconds = perf_counter() - training_start

    # Record epoch losses
    for epoch, loss in enumerate(history, start=1):
        print(
            f"Epoch {epoch}/{args.epochs} | Loss: {loss:.4f}"
        )

    pd.DataFrame({
        "epoch": range(1, len(history) + 1),
        "loss": history
    }).to_csv(output / "training.csv", index=False)

    # Save the trained model
    model.save(str(output / "baseline.pt"))

    elapsed = perf_counter() - start

    summary = {
        **vars(args),
        "total_rows": len(rows),
        "training_rows": len(train_rows),
        "held_out_rows": len(test_rows),
        "training_episodes": len(train_episodes),
        "held_out_episodes": len(test_episodes),
        "final_loss": history[-1],
        "training_seconds": training_seconds,
        "total_seconds": elapsed
    }

    with open(output / "config.json", "w") as file:
        json.dump(summary, file, indent=4)

    print("\n--- Baseline Training Complete ---")
    print(f"Final loss: {history[-1]:.4f}")
    print(f"Training time: {training_seconds:.2f} seconds")
    print(f"Total elapsed time: {elapsed:.2f} seconds")
    print(f"Results saved to: {output}")


if __name__ == "__main__":
    main()
