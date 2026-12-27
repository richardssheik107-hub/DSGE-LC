"""Preview #627–630 in registered order. Only --execute starts child processes."""
import argparse
import os
from pathlib import Path
import shlex
import subprocess
import sys

from .record import ROOT, read, require


THREADS = ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS',
           'BLIS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS')
REG = ROOT/'references'
FILES = [Path(__file__).resolve(), REG/'lc_evidence_dispatch_six_20261227.json',
         REG/'lc_evidence_dispatch_roll_six_20261227.json']
REPORTS = (('delay', 'delay629.json'), ('transfer', 'transfer630.json'),
           ('transfer_check', 'lp630.json'))


def commands(base, root, workers=6):
    base, root = Path(base).resolve(), Path(root).resolve()
    require(type(workers) is int and 1 <= workers <= 8, 'One to eight Schur workers')
    require(all(not root.is_relative_to(d) and not d.is_relative_to(root) for d in (ROOT, base)),
            'Output must be separate from the repository and prior inputs')
    six, roll = map(read, FILES[1:])
    require((six['id'], six['positions'], roll['id'], roll['rank']) == (627, 7, 628, 0)
            and six['arms'] == roll['arms'] == ['identity', 'both'], 'Registered rank and arm order')

    def command(module):
        return [sys.executable, '-B', '-X', 'utf8', '-W', 'error', '-u', '-m',
                'scripts.lc_evidence.dispatch_'+module, '--root', str(root)]

    jobs = []
    for module, index, count in [('six', 'rank', six['positions']), ('roll_six', 'child', 8)]:
        prefix = command(module) + ['--base', str(base)]
        for i in range(count):
            for arm in six['arms']:
                for action in ('run', 'verify'):
                    jobs.append(prefix + ['--arm', arm, '--'+index, str(i),
                                          '--action', action, '--workers', str(workers)])
    jobs.append(command('roll_six') + ['--base', str(base), '--action', 'summary'])
    for module, name in REPORTS:
        jobs.append(command(module) + ['--out', str(root/name)])
    return jobs


def preflight(base, root):
    require(base.is_dir() and root.is_dir() and (root/'roll_review.json').is_file()
            and (root/'pool625.json').is_file() and read(root/'pool625.json')['id'] == 625,
            'Expected the existing private inputs including #619 review and #625 pool')
    # The tree entry points also validate each destination and its existing receipts.
    for name in ('runs627', 'runs628', 'roll628.json', *(f for _, f in REPORTS)):
        path = root/name
        require(path.resolve() == path and not path.is_symlink(), 'Redirected output: '+name)


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--base', required=True, type=Path)
    cli.add_argument('--root', required=True, type=Path)
    cli.add_argument('--workers', type=int, default=6, choices=range(1, 9))
    cli.add_argument('--execute', action='store_true')
    args = cli.parse_args(argv)
    jobs = commands(args.base, args.root, args.workers)
    if args.execute:
        preflight(args.base.resolve(), args.root.resolve())
    env = {**os.environ, **dict.fromkeys(THREADS, '1')}
    for job in jobs:
        print(subprocess.list2cmdline(job) if os.name == 'nt' else shlex.join(job), flush=True)
        if args.execute:
            subprocess.run(job, cwd=ROOT, env=env, check=True)


if __name__ == '__main__':
    main()
