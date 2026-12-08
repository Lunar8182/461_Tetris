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
FINAL = {'baseline_full': 'Supervised baseline', 'default': 'Default GPU',
         'small_memory': 'Small memory GPU', 'lower_gamma': 'Lower gamma GPU',
         'default_cpu': 'Default CPU', 'small_memory_cpu': 'Small memory CPU',
         'lower_gamma_cpu': 'Lower gamma CPU'}
RUN_PATTERN = r'(' + '|'.join(FINAL) + r')_seed(\d+)'
COLORS = {'Supervised baseline': '#64748b', 'Supervised pilot': '#64748b',
          'Rainbow pilot': '#3679b5'}
COLORS.update({v: '#087f8c' if k.endswith('_cpu') else '#3679b5'
               for k, v in FINAL.items() if k != 'baseline_full'})
PAIRS = [('Default', 'default', 'default_cpu'),
         ('Small memory', 'small_memory', 'small_memory_cpu'),
         ('Lower gamma', 'lower_gamma', 'lower_gamma_cpu')]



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
            match = re.fullmatch(RUN_PATTERN, name)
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
        if mode == 'final' and not name.startswith('baseline_full'):
            key = match[1]
            expected = {'steps': 25000, 'seed': seed,
                        'device': 'cpu' if key.endswith('_cpu') else 'cuda',
                        'gamma': .95 if key.startswith('lower_gamma') else .99,
                        'capacity': 1000 if key.startswith('small_memory') else 50000}
            if not config or any(config.get(k) != v for k, v in expected.items()):
                raise ValueError(f'Unexpected or missing training configuration: {config_path}; expected {expected}')
            if not training_path.exists():
                raise ValueError(f'Missing Rainbow training log: {training_path}')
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
                       'mean_pieces': r.mean_pieces.mean(), 'truncated_games': int(g.truncated.sum()),
                       'truncated_pct': 100 * g.truncated.mean()})
    stats = pd.DataFrame(groups)
    runs.to_csv(output / 'per_run_summary.csv', index=False)
    stats.to_csv(output / 'summary_table.csv', index=False)
    games.to_csv(output / 'combined_evaluation.csv', index=False)
    print(stats.to_string(index=False))
    if mode == 'final':
        for name in FINAL.values():
            actual = set(runs.loc[runs.configuration == name, 'training_seed'])
            if not actual:
                print(f'WARNING: Missing configuration: {name}')
            elif len(actual) == 1:
                print(f'NOTE: {name}: one training seed {sorted(actual)}; between-run variability is unavailable.')
        rainbow = runs[runs.configuration.isin(list(FINAL.values())[1:])]
        for device, part in rainbow.groupby('device'):
            if part.training_steps.isna().any() or part.training_steps.nunique() != 1:
                print(f'WARNING: Training budgets differ within {device}.')
        print('Evaluation outcomes are capped at 1,000 moves. Compare hyperparameters within each device.')
    x = np.arange(len(order))
    for col, title, ylabel, file in [('mean_lines', 'Average lines cleared', 'Lines per game', 'model_comparison'),
                                     ('mean_pieces', 'Average pieces placed', 'Pieces per game (capped at 1,000)', 'survival_comparison'),
                                     ('game_std_pooled', 'Gameplay score variability', 'Sample standard deviation (lines)', 'performance_variability'),
                                     ('truncated_pct', 'Games reaching the move limit', 'Truncated games (%)', 'move_limit_comparison')]:
        fig, ax = plt.subplots(figsize=(10, 5.5))
        bars = ax.bar(x, stats[col], color=[COLORS.get(n, '#3679b5') for n in order], alpha=.88)
        for i, name in enumerate(order):
            rr = runs[runs.configuration == name]
            if col in ('mean_lines', 'mean_pieces'):
                ax.scatter(np.full(len(rr), i), rr[col], color='black', s=24, zorder=3)
        ax.bar_label(bars, fmt='%.1f', padding=3)
        ax.set_xticks(x, order, rotation=15, ha='right')
        ax.set(title=f'{mode.title()}: {title}', ylabel=ylabel)
        ax.margins(y=.15)
        ax.grid(axis='y', alpha=.2)
        if col in ('mean_lines', 'mean_pieces'):
            ax.text(.01, .98, 'Dots: individual training runs', transform=ax.transAxes, va='top', fontsize=9)
        finish(fig, output, file)
    fig, ax = plt.subplots(figsize=(10, 5.5))
    bp = ax.boxplot([games.loc[games.configuration == n, 'lines_cleared'].to_numpy() for n in order], patch_artist=True)
    for box, name in zip(bp['boxes'], order):
        box.set_facecolor(COLORS.get(name, '#3679b5')); box.set_alpha(.65)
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
        if mode == 'final' and not re.fullmatch(RUN_PATTERN, name):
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



def full_comparisons(root, runs, output):
    """Compare matched CPU/GPU runs and one-variable changes within each device."""
    rows = []
    for _, run in runs.iterrows():
        name = run['run']
        match = re.fullmatch(RUN_PATTERN, name)
        if not match or match[1] == 'baseline_full':
            continue
        path = root / name / 'training.csv'
        df = pd.read_csv(path)
        if df.empty or df.iloc[-1]['training_steps'] != 25000:
            raise ValueError(f'Incomplete training log: {path}')
        seconds = float(df.iloc[-1]['elapsed_seconds'])
        if not np.isfinite(seconds) or seconds <= 0:
            raise ValueError(f'Invalid elapsed time: {path}')
        key = match[1]
        rows.append({'run': name, 'training_seed': int(match[2]),
                     'configuration': key.removesuffix('_cpu'),
                     'device': 'CPU' if key.endswith('_cpu') else 'GPU',
                     'training_moves': 25000, 'logged_seconds': seconds,
                     'moves_per_second': 25000 / seconds,
                     'mean_lines': run['mean_lines'], 'std_lines': run['std_lines'],
                     'variance_lines': run['variance_lines'],
                     'truncated_games': run['truncated_games']})
    if not rows:
        return
    data = pd.DataFrame(rows)
    data.to_csv(output / 'full_hardware_comparison.csv', index=False)
    # Match seeds before comparing devices; do not pool unmatched training runs.
    cpu = data[data.device == 'CPU'].drop(columns='device')
    gpu = data[data.device == 'GPU'].drop(columns='device')
    matched = cpu.merge(gpu, on=['configuration', 'training_seed'], suffixes=('_cpu', '_gpu'))
    if not matched.empty:
        matched['cpu_speedup'] = matched.logged_seconds_gpu / matched.logged_seconds_cpu
        matched['cpu_time_reduction_pct'] = 100 * (1 - matched.logged_seconds_cpu / matched.logged_seconds_gpu)
        matched.to_csv(output / 'matched_hardware_comparison.csv', index=False)
        labels, cp, gp = [], [], []
        for label, key, _ in PAIRS:
            g = matched[matched.configuration == key]
            if len(g):
                labels.append(label); cp.append(g.logged_seconds_cpu.mean()/60); gp.append(g.logged_seconds_gpu.mean()/60)
        grouped_bars(labels, cp, gp, 'CPU', 'GPU', 'Training time for 25,000 moves',
                     'Minutes (through final logged episode)', output, 'full_hardware_comparison')
    changes = []
    for label, key in [('Replay memory', 'small_memory'), ('Discount factor', 'lower_gamma')]:
        controls, modified, devices = [], [], []
        for device in ('CPU', 'GPU'):
            subset = data[data.device == device]
            ctrl = subset[subset.configuration == 'default']
            alt = subset[subset.configuration == key]
            pairs = ctrl.merge(alt, on=['device', 'training_seed'], suffixes=('_control', '_modified'))
            if pairs.empty:
                continue
            a, b = pairs.mean_lines_control.mean(), pairs.mean_lines_modified.mean()
            devices.append(device); controls.append(a); modified.append(b)
            for _, r in pairs.iterrows():
                base, change = r.mean_lines_control, r.mean_lines_modified
                changes.append({'experiment': label, 'device': device,
                                'training_seed': r.training_seed,
                                'control_mean_lines': base, 'modified_mean_lines': change,
                                'difference_lines': change - base,
                                'change_pct': 100*(change-base)/base if base else np.nan})
        if devices:
            legends = ('Capacity 50,000', 'Capacity 1,000') if key == 'small_memory' else ('Gamma 0.99', 'Gamma 0.95')
            grouped_bars(devices, controls, modified, *legends, f'{label}: matched training seeds',
                         'Average lines (1,000-move limit)', output,
                         'replay_memory_comparison' if key == 'small_memory' else 'gamma_comparison')
    if changes:
        pd.DataFrame(changes).to_csv(output / 'controlled_comparison.csv', index=False)


def grouped_bars(labels, left, right, left_label, right_label, title, ylabel, output, filename):
    fig, ax = plt.subplots(figsize=(8, 5))
    x = np.arange(len(labels))
    a = ax.bar(x - .19, left, .36, label=left_label, color='#087f8c')
    b = ax.bar(x + .19, right, .36, label=right_label, color='#3679b5')
    ax.bar_label(a, fmt='%.1f', padding=3)
    ax.bar_label(b, fmt='%.1f', padding=3)
    ax.set_xticks(x, labels)
    ax.set(title=title, ylabel=ylabel)
    ax.legend(); ax.margins(y=.22); ax.grid(axis='y', alpha=.2)
    finish(fig, output, filename)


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
    if args.mode == 'final':
        full_comparisons(args.results, runs, output)
    print(f'Figures and tables saved to {output}')


if __name__ == '__main__':
    main()
