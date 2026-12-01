import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from src.tetris_env import AfterStateTetrisEnv


def score_candidate(candidate: dict) -> float:
    """Simple rule-based score for choosing a placement during data collection."""
    if candidate["game_over"]:
        return -1e6

    feats = candidate["features"]
    return (
        1.5 * feats["lines_cleared"]
        - 0.75 * feats["holes"]
        - 0.50 * feats["aggregate_height"]
        - 0.25 * feats["bumpiness"]
        - 0.30 * feats["max_height"]
    )


def choose_action(candidates: list[dict], rng: np.random.Generator, explore_prob: float = 0.10) -> dict:
    """Pick the best candidate most of the time, with occasional random moves for variety."""
    if not candidates:
        return None

    # Small chance of a random valid move so the dataset isn't overly repetitive
    if rng.random() < explore_prob:
        return candidates[int(rng.integers(0, len(candidates)))]

    best = max(candidates, key=score_candidate)
    return best


def collect_dataset(target_rows: int = 25000, out_path: str = "data/tetris_dataset.csv", seed: int = 42):
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    env = AfterStateTetrisEnv(seed=seed)

    rows = []
    episode = 0
    _, piece = env.reset(seed=seed)

    while len(rows) < target_rows:
        candidates = env.get_candidate_states(piece)
        if not candidates:
            episode += 1
            _, piece = env.reset(seed=seed + episode)
            continue

        chosen = choose_action(candidates, rng, explore_prob=0.10)
        feats = chosen["features"]

        rows.append(
            {
                "episode": episode,
                "step": env.pieces_placed,
                "piece": piece,
                "rotation": chosen["rotation"],
                "col": chosen["col"],
                "lines_cleared": feats["lines_cleared"],
                "holes": feats["holes"],
                "bumpiness": feats["bumpiness"],
                "aggregate_height": feats["aggregate_height"],
                "max_height": feats["max_height"],
                "game_over": int(chosen["game_over"]),
            }
        )

        _, _, done, _ = env.step(chosen["rotation"], chosen["col"])
        if done:
            episode += 1
            _, piece = env.reset(seed=seed + episode)
        else:
            piece = env.current_piece

        if len(rows) % 5000 == 0:
            print(f"Collected {len(rows)} / {target_rows} rows (episodes played: {episode})")

    df = pd.DataFrame(rows[:target_rows])
    df.to_csv(out_path, index=False)
    print(f"Done! Saved {len(df)} rows across {df['episode'].nunique()} episodes to {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Collect Tetris after-state gameplay dataset.")
    parser.add_argument("--rows", type=int, default=25000, help="Number of rows to collect")
    parser.add_argument("--out", type=str, default="data/tetris_dataset.csv", help="Output CSV path")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    args = parser.parse_args()

    collect_dataset(target_rows=args.rows, out_path=args.out, seed=args.seed)