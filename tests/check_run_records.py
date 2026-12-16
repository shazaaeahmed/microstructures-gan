'''
Check: a training run writes the records that the training check doesn't look at.

    python tests/check_run_records.py [--keep]

Short run on the first 40 NMC patches (baseline settings, 2 epochs = 10 iterations), CPU:
  1. log.csv: 10 rows, grad_norm finite and >= 0 in every row, elapsed_s never decreases,
     gen_loss the last column, a finite number in rows 5 and 10 (critic_iters 5) and empty
     in all others
  2. config.json: git_commit is HEAD and git_dirty matches git status; git_info() still
     finds HEAD when started from another folder; the ETA line is printed (graphs_every 5)
  3. keep_checkpoint_every 5 keeps Gen_iter000005.pt and Gen_iter000010.pt, the last equal
     to the final Gen.pt; a second run with it off (0) keeps none and gives the same weights
~25 s on CPU (two runs).
'''
import harness

args = harness.parser(__doc__.strip().splitlines()[0]).parse_args()

with harness.Checker('Run records', device='cpu', keep=args.keep) as c:
    import csv
    import math
    import contextlib
    import io
    import json
    import os
    import sys
    import torch
    from microgan import model

    check = harness.load_reference()['training_check']
    settings = check['architectures']['baseline']['settings']
    n_patches = 40
    harness.use_first_patches(n_patches)
    epochs = 2
    iterations = epochs * (n_patches // settings['batch_size'])

    head = harness.git('rev-parse', 'HEAD')
    dirty = bool(harness.git('status', '--porcelain', '--untracked-files=no'))

    # Training output is shown as usual and also kept, to look for the ETA line
    class Tee(io.StringIO):
        def write(self, text):
            sys.__stdout__.write(text)
            return super().write(text)
    output = Tee()
    with contextlib.redirect_stdout(output):
        weights, records, run_id = harness.train({**settings, 'graphs_every': 5, 'keep_checkpoint_every': 5},
                                                 check['seed'], epochs, 'records')
    printed = output.getvalue()

    # 1. log.csv columns
    with open(os.path.join(records, 'log.csv')) as f:
        rows = list(csv.DictReader(f))
    c.result(f'log.csv: {iterations} rows', len(rows) == iterations, f'{len(rows)}')
    norms = [float(r['grad_norm']) for r in rows]
    c.result('log.csv: grad_norm finite and >= 0 in every row',
             rows and all(math.isfinite(x) and x >= 0 for x in norms),
             f'first {norms[0]:.4g}, last {norms[-1]:.4g}' if norms else 'no rows')
    times = [float(r['elapsed_s']) for r in rows]
    c.result('log.csv: elapsed_s never decreases',
             rows and all(b >= a for a, b in zip(times, times[1:])),
             f'{times[0]} s to {times[-1]} s' if times else 'no rows')
    with open(os.path.join(records, 'log.csv')) as f:
        header = next(csv.reader(f))
    c.result('log.csv: gen_loss is the last column', header[-1] == 'gen_loss', f'{header[-2:]}')
    critic_iters = settings['critic_iters']
    filled = [int(r['iteration']) for r in rows if r.get('gen_loss', '') != '']
    expected = list(range(critic_iters, iterations + 1, critic_iters))
    finite = all(math.isfinite(float(r['gen_loss'])) for r in rows if r.get('gen_loss', '') != '')
    c.result(f'log.csv: gen_loss a finite number in rows {expected} only (critic_iters {critic_iters})',
             filled == expected and finite,
             f'filled in {filled}: ' + ', '.join(r['gen_loss'][:8] for r in rows if r.get('gen_loss', '')))

    # 2. git state and ETA
    with open(os.path.join(records, 'config.json')) as f:
        run = json.load(f)['run']
    c.result('config.json: git_commit is HEAD', run.get('git_commit') == head,
             f'{run.get("git_commit")}, HEAD {head}')
    c.result('config.json: git_dirty matches git status', run.get('git_dirty') is dirty,
             f'{run.get("git_dirty")}, git status says {dirty}')
    here = os.getcwd()
    os.chdir(c.scratch)  # outside the repo
    try:
        info = model.git_info()
    finally:
        os.chdir(here)
    c.result('git_info() from a folder outside the repo still gives HEAD', info['git_commit'] == head,
             f'{info["git_commit"]}')
    eta_lines = [line for line in printed.splitlines() if 'ETA' in line]
    c.result(f'ETA printed at iterations 5 and 10 (graphs_every 5)',
             [l.split(']')[0] for l in eta_lines] == [f'[iteration 5/{iterations}', f'[iteration 10/{iterations}'],
             eta_lines[-1] if eta_lines else 'no ETA line')

    # 3. Numbered generator copies
    checkpoints = os.path.join(os.environ['MICROGAN_RUNS_DIR'], 'checkpoints', run_id)
    copies = sorted(f for f in os.listdir(checkpoints) if f.startswith('Gen_iter'))
    c.result('keep_checkpoint_every 5: copies at iterations 5 and 10',
             copies == ['Gen_iter000005.pt', 'Gen_iter000010.pt'], f'{copies}')
    if 'Gen_iter000010.pt' in copies:
        last = torch.load(os.path.join(checkpoints, 'Gen_iter000010.pt'), map_location='cpu')
        final = weights[0]
        c.result('Gen_iter000010.pt equals the final Gen.pt',
                 last.keys() == final.keys() and all(torch.equal(last[k], final[k]) for k in final))
    weights_off, _, run_off = harness.train({**settings, 'graphs_every': 5, 'keep_checkpoint_every': 0},
                                            check['seed'], epochs, 'records_off')
    off_copies = [f for f in os.listdir(os.path.join(os.environ['MICROGAN_RUNS_DIR'], 'checkpoints', run_off))
                  if f.startswith('Gen_iter')]
    c.result('keep_checkpoint_every 0: no copies', not off_copies, f'{off_copies}')
    fps = [(harness.fingerprint(g), harness.fingerprint(d)) for g, d in (weights, weights_off)]
    c.result('same weights with copies on and off', fps[0] == fps[1], f'{fps[0]} vs {fps[1]}')
