'''
Run every check in tests/ and print a summary.

    python tests/run_all.py           # all checks (~5 min)
    python tests/run_all.py --quick   # skip the training check (~2.5 min)

Each check runs in its own process, in alphabetical order. Exit code 2 from a check is
listed as XFAIL (expected failures only), exit code 3 as SKIP (some items skipped); neither fails the run. Exit code 0 unless a check failed.
'''
import argparse
import glob
import os
import subprocess
import sys
import time

SLOW = ['check_training.py']
EXIT_EXPECTED_FAILURES = 2  # same as harness.EXIT_EXPECTED_FAILURES
EXIT_SKIPPED = 3  # same as harness.EXIT_SKIPPED

p = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
p.add_argument('--quick', action='store_true', help=f'skip {", ".join(SLOW)}')
args = p.parse_args()

here = os.path.dirname(os.path.abspath(__file__))
scripts = sorted(os.path.basename(s) for s in glob.glob(os.path.join(here, 'check_*.py')))
if args.quick:
    scripts = [s for s in scripts if s not in SLOW]

summary = []
for script in scripts:
    print(f'\n######## {script}', flush=True)
    start = time.time()
    code = subprocess.call([sys.executable, os.path.join(here, script)])
    status = {0: 'PASS', EXIT_EXPECTED_FAILURES: 'XFAIL', EXIT_SKIPPED: 'SKIP'}.get(code, 'FAIL')
    summary.append((script, status, time.time() - start))

print('\n' + '=' * 70)
for script, status, seconds in summary:
    note = {'XFAIL': '  expected failures only, see its XFAIL lines',
            'SKIP': '  passed, some items skipped, see its SKIP lines'}.get(status, '')
    print(f'{status:5} {script}  ({seconds:.0f} s){note}')
failed = [s for s, status, _ in summary if status == 'FAIL']
xfail = [s for s, status, _ in summary if status == 'XFAIL']
skipped = [s for s, status, _ in summary if status == 'SKIP']
print(f'{"FAIL" if failed else "PASS"}: {len(summary) - len(failed)} of {len(summary)} check scripts passed'
      + (f' ({len(xfail)} with expected failures: {", ".join(xfail)})' if xfail else '')
      + (f' ({len(skipped)} with skipped items: {", ".join(skipped)})' if skipped else '')
      + (' (training check skipped)' if args.quick else ''))
sys.exit(1 if failed else 0)
