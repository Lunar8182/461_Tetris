import argparse
import json
import re
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PILOT = {'pilot_eval': 'Rainbow pilot', 'baseline_pilot_eval': 'Supervised pilot'}
FINAL = {'baseline_full': 'Supervised baseline', 'default': 'Default Rainbow',
         'small_memory': 'Small replay memory', 'lower_gamma': 'Lower gamma'}


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def finish(fig, output, name):
    fig.tight_layout()
    fig.savefig(output / (name + '.png'), dpi=300, bbox_inches='tight')
    plt.close(fig)


def read_evaluations(root, mode):
    frames, rows = [], []
    expected_seeds = list(range(100000, 100010)) if mode == 'pilot' else list(range(200000, 200030))
    for path in sorted((root / 'evaluation').glob('*.csv')):
        name = path.stem
        if mode == 'pilot':
            if name not in PILOT:
                continue
            group, seed = PILOT[name], 42
            training_dir = 'pilot_seed42' if name == 'pilot_eval' else 'baseline_pilot_seed42'
        else:
            match = re.fullmatch(r'(baseline_full|default|small_memory|lower_gamma)_seed(\d+)', name)
            if not match:
                continue
            group, seed = FINAL[match[1]], int(match[2])
            training_dir = name
        summary_path = path.with_name(name + '_summary.json')
        if not summary_path.is_file():
            raise ValueError(f'Missing evaluation summary: {summary_path}')
        meta = read_json(summary_path)
        df = pd.read_csv(path)
        required = {'seed', 'lines_cleared', 'pieces_placed', 'truncated'}
        if not required.issubset(df.columns):
            raise ValueError(f'Missing evaluation columns in {path}')
        if sorted(df['seed'].tolist()) != expected_seeds or meta['max_steps'] != 1000:
            raise ValueError(f'Unexpected evaluation seeds or move limit: {path}')
        for col in ('lines_cleared', 'pieces_placed'):
            df[col] = pd.to_numeric(df[col], errors='raise')
            if not np.isfinite(df[col]).all() or (df[col] < 0).any():
                raise ValueError(f'Invalid {col} in {path}')
        truncated = df['truncated'].astype(str).str.lower().map({'true': True, 'false': False, '1': True, '0': False})
        if truncated.isna().any():
            raise ValueError(f'Invalid truncated flags in {path}')
        df['truncated'] = truncated
        config_path = root / training_dir / 'config.json'
        config = read_json(config_path) if config_path.exists() else {}
        training_path = root / training_dir / 'training.csv'
        if training_path.exists():
            train = pd.read_csv(training_path)
            if 'episode_seed' in train and set(train['episode_seed']) & set(expected_seeds):
                raise ValueError(f'Training/evaluation seed overlap in {training_path}')
        df = df.assign(configuration=group, training_seed=seed, run=name)
        frames.append(df)
        lines = df['lines_cleared']
        rows.append({'configuration': group, 'training_seed': seed, 'run': name,
                     'games': len(df), 'mean_lines': lines.mean(), 'median_lines': lines.median(),
                     'std_lines': lines.std(), 'variance_lines': lines.var(),
                     'min_lines': lines.min(), 'max_lines': lines.max(),
                     'mean_pieces': df['pieces_placed'].mean(), 'truncated_games': int(truncated.sum()),
                     'training_steps': config.get('steps'), 'device': config.get('device'),
                     'gamma': config.get('gamma'), 'capacity': config.get('capacity')})
    if not frames:
        raise ValueError(f'No matching {mode} evaluation CSV files in {root / "evaluation"}')
    return pd.concat(frames, ignore_index=True), pd.DataFrame(rows)


def evaluation_figures(games, runs, output, mode):
    order = [g for g in (PILOT if mode == 'pilot' else FINAL).values() if g in set(runs.configuration)]
    groups = []
    for name in order:
        r = runs[runs.configuration == name]
        g = games[games.configuration == name]
        groups.append({'configuration': name, 'training_runs': len(r), 'evaluation_games': len(g),
                       'mean_lines': r.mean_lines.mean(), 'median_lines_pooled': g.lines_cleared.median(),
                       'game_std_pooled': g.lines_cleared.std(), 'game_variance_pooled': g.lines_cleared.var(),
                       'between_run_std_mean_lines': r.mean_lines.std(), 'max_lines': g.lines_cleared.max(),
                       'mean_pieces': r.mean_pieces.mean(), 'truncated_games': int(g.truncated.sum())})
    stats = pd.DataFrame(groups)
    runs.to_csv(output / 'per_run_summary.csv', index=False)
    stats.to_csv(output / 'summary_table.csv', index=False)
    games.to_csv(output / 'combined_evaluation.csv', index=False)
    print(stats.to_string(index=False))
    if mode == 'final':
        for name in FINAL.values():
            actual = set(runs.loc[runs.configuration == name, 'training_seed'])
            if actual != {42, 43, 44}:
                print(f'NOTE: {name} has training seeds {sorted(actual)}; planned seeds are 42, 43, 44.')
        rainbow = runs[runs.configuration.isin(list(FINAL.values())[1:])]
        if len(rainbow) and (rainbow.training_steps.isna().any() or rainbow.training_steps.nunique() != 1 or rainbow.device.isna().any() or rainbow.device.nunique() != 1):
            print('WARNING: Rainbow training budgets/devices differ or are missing. Verify before interpreting controlled comparisons.')
    x = np.arange(len(order))
    for col, title, ylabel, file in [('mean_lines', 'Average lines cleared', 'Lines per game', 'model_comparison'),
                                     ('mean_pieces', 'Average pieces placed', 'Pieces per game (capped at 1,000)', 'survival_comparison')]:
        fig, ax = plt.subplots(figsize=(8, 4.8))
        bars = ax.bar(x, stats[col], alpha=.8)
        for i, name in enumerate(order):
            rr = runs[runs.configuration == name]
            ax.scatter(np.full(len(rr), i), rr[col], color='black', s=24, zorder=3)
        ax.bar_label(bars, fmt='%.1f', padding=3)
        ax.set_xticks(x, order, rotation=15, ha='right')
        ax.set(title=f'{mode.title()}: {title}', ylabel=ylabel)
        ax.margins(y=.15)
        ax.grid(axis='y', alpha=.2)
        ax.text(.01, .98, 'Dots: independent training runs', transform=ax.transAxes, va='top', fontsize=9)
        finish(fig, output, file)
    fig, ax = plt.subplots(figsize=(8, 4.8))
    ax.boxplot([games.loc[games.configuration == n, 'lines_cleared'].to_numpy() for n in order])
    ax.set_xticks(np.arange(1, len(order)+1), order, rotation=15, ha='right')
    ax.set(title=f'{mode.title()}: Gameplay score distribution (pooled games)', ylabel='Lines cleared')
    ax.grid(axis='y', alpha=.2)
    finish(fig, output, 'performance_distribution')
    fig, ax = plt.subplots(figsize=(9, 4.8))
    for name in order:
        curve = games[games.configuration == name].groupby('seed').lines_cleared.mean()
        ax.plot(curve.index, curve.values, marker='o', markersize=3, label=name)
    ax.set(title=f'{mode.title()}: Performance on matched game seeds', xlabel='Evaluation seed', ylabel='Mean lines across training runs')
    ax.ticklabel_format(style='plain', axis='x', useOffset=False)
    ax.legend(); ax.grid(alpha=.2)
    finish(fig, output, 'evaluation_comparison')


def training_figures(root, output, mode):
    rainbow, baseline = [], []
    for path in sorted(root.glob('*/training.csv')):
        name = path.parent.name
        if mode == 'pilot' and name not in ('pilot_seed42', 'baseline_pilot_seed42'):
            continue
        if mode == 'final' and not re.fullmatch(r'(baseline_full|default|small_memory|lower_gamma)_seed\d+', name):
            continue
        df = pd.read_csv(path)
        if df.empty:
            continue
        if {'training_steps', 'lines_cleared', 'pieces_placed', 'average_loss'}.issubset(df.columns):
            rainbow.append((name, df))
        elif {'epoch', 'loss'}.issubset(df.columns):
            baseline.append((name, df))
    if rainbow:
        for metric, ylabel, filename in [('rate', 'Lines cleared per 100 placed pieces', 'learning_curves'),
                                          ('loss', 'Average training loss', 'rainbow_loss')]:
            fig, ax = plt.subplots(figsize=(9, 4.8))
            for name, df in rainbow:
                if metric == 'rate':
                    y = 100 * df.lines_cleared.rolling(20, min_periods=1).sum() / df.pieces_placed.rolling(20, min_periods=1).sum().replace(0, np.nan)
                else:
                    y = df.average_loss.rolling(20, min_periods=1).mean()
                ax.plot(df.training_steps, y, label=name)
            ax.set(title='Rainbow training (rolling 20 episodes; not independent evaluation)', xlabel='Training moves', ylabel=ylabel)
            ax.legend(fontsize=7); ax.grid(alpha=.2)
            finish(fig, output, filename)
    if baseline:
        fig, ax = plt.subplots(figsize=(8, 4.8))
        for name, df in baseline:
            ax.plot(df.epoch, df.loss, marker='o', label=name)
        ax.set(title='Supervised training loss', xlabel='Epoch', ylabel='Training loss')
        ax.legend(fontsize=8); ax.grid(alpha=.2)
        finish(fig, output, 'supervised_loss')


def hardware_figure(root, output):
    rows = []
    for folder, label in [('pilot_seed42', 'Windows CPU pilot'), ('benchmark_cpu_seed42', 'Server CPU'), ('benchmark_gpu_seed42', 'Server GPU')]:
        path = root / folder / 'training.csv'
        if not path.exists():
            continue
        df = pd.read_csv(path)
        if len(df) and {'training_steps', 'elapsed_seconds'}.issubset(df.columns) and df.iloc[-1].training_steps == 1000:
            rows.append((label, float(df.iloc[-1].elapsed_seconds)))
    if not rows:
        return
    pd.DataFrame(rows, columns=['run', 'logged_seconds']).to_csv(output / 'hardware_benchmark.csv', index=False)
    fig, ax = plt.subplots(figsize=(7, 4))
    bars = ax.bar([r[0] for r in rows], [r[1] for r in rows])
    ax.bar_label(bars, fmt='%.2f', padding=3)
    ax.set(title='Recorded time through 1,000 training moves', ylabel='Seconds (before final checkpoint save)')
    ax.margins(y=.15); ax.grid(axis='y', alpha=.2)
    finish(fig, output, 'hardware_benchmark')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=['pilot', 'final'], default='pilot')
    parser.add_argument('--results', type=Path, default=Path('results'))
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    output = args.output or args.results / 'figures' / args.mode
    games, runs = read_evaluations(args.results, args.mode)
    output.mkdir(parents=True, exist_ok=True)
    evaluation_figures(games, runs, output, args.mode)
    training_figures(args.results, output, args.mode)
    hardware_figure(args.results, output)
    print(f'Figures and tables saved to {output}')


if __name__ == '__main__':
    main()
