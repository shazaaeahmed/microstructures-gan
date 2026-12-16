'''
Graphs and a table from a training run's log.csv, to judge a run or compare runs.

    python scripts/plot_log.py <run-id>                       # one run
    python scripts/plot_log.py <before-id> <after-id> [...]   # overlaid, cut to the shortest
    options: --labels "with BN,without BN" (legend names; default from config.json)
             --separate (also one PNG per panel, in a folder named like the figure)

Writes log_plot.png + log_table.md (one run), or log_vs_<first-run-id>.png + .md in the
last run's records folder (several runs). Table: median [min, max] per iteration range.
'''
import argparse
import csv
import json
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from microgan import runs  # noqa: E402

DEFAULT_RUNS_DIR = runs.DEFAULT_RUNS_DIR
COLUMNS = ['critic_real', 'critic_fake', 'wasserstein', 'gradient_penalty', 'grad_norm', 'gen_loss']
WINDOW = 50  # rolling-median width, in iterations
COLOURS = ['#257de0', '#f47230', '#00b894', '#f2a600', '#ee7fac', '#008a17']  # one per run, in order


def read_log(path):
    """log.csv → {column: (iterations, values)}; gen_loss only from rows that have it."""
    with open(path) as f:
        rows = list(csv.DictReader(f))
    log = {}
    for c in COLUMNS:
        pairs = [(int(r['iteration']), float(r[c])) for r in rows if r.get(c, '') != '']
        it, v = (np.array(x) for x in zip(*pairs)) if pairs else (np.array([]), np.array([]))
        keep = np.isfinite(v)
        log[c] = (it[keep], v[keep])
    log['length'] = len(rows)
    return log


def cut(log, n):
    """The log up to iteration n."""
    return {c: (log[c][0][log[c][0] <= n], log[c][1][log[c][0] <= n]) for c in COLUMNS}


def rolling_median(it, v, window=WINDOW):
    """Centred rolling median (no lag, robust to single spikes)."""
    half = window / 2
    return np.array([np.median(v[(it > i - half) & (it <= i + half)]) for i in it])


def ranges(n):
    """1-10, 11-100, 101-500, then the rest in three parts (edges rounded to 50)."""
    edges = [e for e in (10, 100, 500) if e < n]
    rest = n - 500
    if rest >= 150:
        edges += [500 + round(rest * k / 3 / 50) * 50 for k in (1, 2)]
    edges.append(n)
    return [(a + 1, b) for a, b in zip([0] + edges[:-1], edges)]


def fmt(x):
    return f'{x:,.0f}' if abs(x) >= 1000 else f'{x:.3g}'


def table(logs, names, n):
    """Markdown: median [min, max] per column and range; one row per run within each range."""
    lines = ['| iterations | run | ' + ' | '.join(COLUMNS) + ' |', '| --- ' * (len(COLUMNS) + 2) + '|']
    for a, b in ranges(n):
        for log, name in zip(logs, names):
            cells = []
            for c in COLUMNS:
                it, v = log[c]
                v = v[(it >= a) & (it <= b)]
                cells.append(f'{fmt(np.median(v))} [{fmt(v.min())}, {fmt(v.max())}]' if len(v) else '-')
            lines.append(f'| {a}–{b} | {name} | ' + ' | '.join(cells) + ' |')
    return '\n'.join(lines)


PANELS = [('critic_scores', 'critic_real and critic_fake', ['critic_real', 'critic_fake']),
          ('wasserstein', 'wasserstein', ['wasserstein']),
          ('gradient_penalty', 'gradient_penalty (log axis)', ['gradient_penalty']),
          ('grad_norm', 'grad_norm (target 1)', ['grad_norm']),
          ('gen_loss', 'gen_loss', ['gen_loss'])]
# Settings that may tell runs apart, (section, key) in config.json
SETTINGS = [('run', 'seed'), ('run', 'git_commit'), ('data', 'patch_stride'), ('training', 'batch_size'),
            ('training', 'lrg'), ('training', 'lrd'), ('training', 'beta1'), ('training', 'beta2'),
            ('training', 'Lambda'), ('training', 'critic_iters'), ('training', 'z_channels')]


def auto_labels(configs, run_ids):
    """Device and patch size plus any differing setting; run IDs if not unique or no config.json."""
    if any(c is None for c in configs):
        return list(run_ids)
    labels = [f"{c['run']['device'].upper()} {c['data']['patch_size']}³" for c in configs]
    for sec, key in SETTINGS:
        values = [str(c[sec].get(key))[:7] for c in configs]
        if len(set(values)) > 1:
            labels = [f'{lab}, {key} {v}' for lab, v in zip(labels, values)]
    return labels if len(set(labels)) == len(labels) else list(run_ids)


def footnote(run_ids, labels, n, several):
    runs_text = '; '.join(f'{lab} = {r}' if lab != r else r for lab, r in zip(labels, run_ids))
    return (f'Runs: {runs_text}. Faint: raw values; solid: rolling median over {WINDOW} iterations (centred). '
            f'Up to iteration {n}' + (' (the shortest run).' if several else '.'))


def draw(ax, title, cols, logs, labels, n):
    for k, (log, name) in enumerate(zip(logs, labels)):
        for c in cols:
            it, v = log[c]
            if not len(it):
                continue
            style = '--' if c == 'critic_fake' else '-'
            label = f'{name} {c[7:]}' if len(cols) > 1 else name
            ax.plot(it, v, style, color=COLOURS[k % len(COLOURS)], lw=0.5, alpha=0.25)
            ax.plot(it, rolling_median(it, v), style, color=COLOURS[k % len(COLOURS)], lw=1.6, label=label)
    if cols == ['gradient_penalty']:
        ax.set_yscale('log')
    if cols == ['grad_norm']:
        ax.axhline(1, color='#555555', lw=0.8, ls=':')
    ax.set_title(title, fontsize=10, loc='left')
    ax.set_xlim(0, n)
    ax.set_xlabel('iteration', fontsize=8)
    ax.tick_params(labelsize=8)
    ax.grid(color='#e5e5e5', lw=0.6)
    ax.legend(fontsize=7)


def plot(logs, labels, n, run_ids):
    """All panels in one figure, runs overlaid."""
    fig, axes = plt.subplots(3, 2, figsize=(11, 9), dpi=150)
    for ax, (_, title, cols) in zip(axes.flat, PANELS):
        draw(ax, title, cols, logs, labels, n)
    axes.flat[-1].axis('off')
    fig.text(0.01, 0.005, footnote(run_ids, labels, n, len(logs) > 1), fontsize=6.5, color='#555555', wrap=True)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    return fig


def plot_separate(logs, labels, n, run_ids, folder):
    """One PNG per panel in folder; returns the file names."""
    os.makedirs(folder, exist_ok=True)
    names = []
    for name, title, cols in PANELS:
        fig, ax = plt.subplots(figsize=(6.5, 4), dpi=200)
        draw(ax, title, cols, logs, labels, n)
        fig.text(0.01, 0.005, footnote(run_ids, labels, n, len(logs) > 1), fontsize=5.5, color='#555555', wrap=True)
        fig.tight_layout(rect=(0, 0.06, 1, 1))
        fig.savefig(os.path.join(folder, name + '.png'))
        plt.close(fig)
        names.append(name + '.png')
    return names


def main(argv):
    p = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0],
                                epilog=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('run_ids', nargs='+', help='one run ID, or several to overlay (the last one gets the files)')
    p.add_argument('--labels', help='comma-separated names for the legend and table, one per run '
                   '(default: device and patch size, plus any setting that differs between the runs)')
    p.add_argument('--separate', action='store_true', help='also save each panel as its own PNG')
    args = p.parse_args(argv)
    run_ids = args.run_ids
    root = runs.runs_dir(DEFAULT_RUNS_DIR)
    folders = [os.path.join(root, 'records', r) for r in run_ids]
    for r, f in zip(run_ids, folders):
        if not os.path.isfile(os.path.join(f, 'log.csv')):
            sys.exit(f'No log.csv for run {r!r} in {root}/records.')
    if args.labels:
        labels = [x.strip() for x in args.labels.split(',')]
        if len(labels) != len(run_ids):
            sys.exit(f'--labels has {len(labels)} names for {len(run_ids)} runs.')
    else:
        configs = [json.load(open(os.path.join(f, 'config.json')))
                   if os.path.isfile(os.path.join(f, 'config.json')) else None for f in folders]
        labels = auto_labels(configs, run_ids)

    logs = [read_log(os.path.join(f, 'log.csv')) for f in folders]
    n = min(log['length'] for log in logs)
    logs = [cut(log, n) for log in logs]
    out_dir = folders[-1]
    base = 'log_plot' if len(run_ids) == 1 else f'log_vs_{run_ids[0]}'
    table_name = ('log_table' if len(run_ids) == 1 else base) + '.md'
    md = '\n'.join(f'- {lab}: {r}' for lab, r in zip(labels, run_ids)) + '\n\n' + table(logs, labels, n)
    print(md)
    with open(os.path.join(out_dir, table_name), 'w') as f:
        f.write(md + '\n')
    plot(logs, labels, n, run_ids).savefig(os.path.join(out_dir, base + '.png'))
    print(f'\nSaved {base}.png and {table_name} in {out_dir}')
    if args.separate:
        names = plot_separate(logs, labels, n, run_ids, os.path.join(out_dir, base))
        print(f'Saved {", ".join(names)} in {os.path.join(out_dir, base)}')


if __name__ == '__main__':
    main(sys.argv[1:])
