"""Preview #636–641 or use --execute for the private replay.

Requires the prior #571 study, signed #607 both and #613 identity/both trees,
depth_review, #627 both/rank0, original score archives and public receipts.
The original #636 verdicts control #637. Only #638 changes the leaf rule.
#639 audits the terminal comparison, #640 checks the original worker budgets
and #641 uses the full signed five-step panel. No release command publishes.
"""
import argparse
import os
from pathlib import Path
import shlex
import subprocess
import sys

from .dispatch_six_replay import THREADS
from .record import ROOT, VERIFY, read, require


REG = [ROOT/'references'/f'lc_evidence_dispatch_{k}_20261228.json'
       for k in ('high', 'violation', 'terminal')]
FILES = [Path(__file__).resolve(), Path(__file__).with_name('dispatch_six_replay.py'), *REG]
PRIVATE_CHECKS = (('terminal_release', 'terminal'), ('worker_bridge', 'worker_bridge'),
                  ('demand_panel', 'demand_panel'))


def saved_rejections(report):
    """#636 load_case adds limit only after reading a saved candidate."""
    body, cases = report['summary'], report['cases']
    require(body['id'] == 636 and body['attempts'] == 8 and
            [c['pair'] for c in cases] == list(range(8)) and
            all(type(c['pair']) is int and type(c['passed']) is bool for c in cases)
            and cases[0]['passed'] and body['passed'] == sum(c['passed'] for c in cases),
            'Expected the complete ordered high-anchor receipt including signed pair zero')
    return [c['pair'] for c in cases if not c['passed'] and 'limit' in c]


def preflight(base, root, baseline=False):
    require((base/'前期载荷571').is_dir() and (root/'runs607/both').is_dir()
            and all((root/'runs613full'/arm).is_dir() for arm in ('identity','both'))
            and (root/'depth_review.json').is_file()
            and (root/'runs627/both/rank0/review.json').is_file(),
            'Expected private #571, #607, #613 and #627 inputs')
    require((VERIFY/REG[0].name).is_file(), 'Replay needs the published #636 receipt')
    for module, name in PRIVATE_CHECKS:
        if module=='terminal_release' and baseline:
            name='census'
        require(Path(__file__).with_name(f'dispatch_{module}.py').is_file()
                and (VERIFY/f'lc_evidence_dispatch_{name}_20261228.json').is_file(),
                f'Replay needs dispatch_{module} and its public receipt')


def commands(base, root, workers=6, execute=False, baseline=False):
    """Consume lazily so #637 sees the receipt produced by the preceding process."""
    base, root = Path(base).resolve(), Path(root).resolve()
    require(type(workers) is int and 1 <= workers <= 8, 'One to eight Schur workers')
    require(all(not root.is_relative_to(p) and not p.is_relative_to(root) for p in (ROOT, base)),
            'Separate private output directory outside the repository and prior inputs')
    for name in ('runs636', 'high636.json', 'runs638', *(f'violation637_{k}.json' for k in range(1,8))):
        path = root/name
        require(path.resolve() == path and not path.is_symlink(), 'Redirected destination: '+name)
    a, b, c = map(read, REG)
    require((a['id'], b['id'], c['id'], a['arm'], a['rule']) == (636,637,638,'both','i1_near'),
            'Registered high-cover both experiment')
    if execute:
        if baseline:
            preflight(base, root, True)
        else:
            preflight(base, root)

    def job(module, *args):
        return [sys.executable, '-B', '-X', 'utf8', '-W', 'error', '-u', '-m',
                'scripts.lc_evidence.dispatch_'+module, *map(str, args)]

    common = ('--base', base, '--root', root)
    for k in range(1,8):
        for action in ('run','verify'):
            yield job('high', *common, '--pair', k, '--action', action, '--workers', workers)
    yield job('high_release', '--base', base, '--private', root)
    receipt = root/'high636.json'
    if execute or receipt.is_file():
        report = read(receipt)
        rejected = saved_rejections(report)
        for k in rejected:
            yield job('violation', *common, '--pair', k)
        require(4 in rejected and all(item['passed'] for item in report['cases'][:4]),
                '#638 requires the registered first rejection with a saved tree at pair four')
    else:
        yield None
    if not baseline:
        for action in ('preflight', 'run', 'verify'):
            yield job('terminal_run', *common, '--action', action, '--workers', workers)
    for module, _ in PRIVATE_CHECKS:
        if module=='terminal_release':
            yield job(module,'--baseline','--private',root,'--base',base)
            if baseline:
                continue
        yield job(module, '--private', root, '--base', base)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('--base', required=True, type=Path)
    parser.add_argument('--root', '--private', required=True, type=Path)
    parser.add_argument('--workers', type=int, default=6, choices=range(1,9))
    parser.add_argument('--execute', action='store_true')
    parser.add_argument('--baseline', action='store_true', help='No alternative terminal solve')
    args = parser.parse_args(argv)
    env = {**os.environ, **dict.fromkeys(THREADS, '1')}
    for cmd in commands(**vars(args)):
        if cmd is None:
            print('# After high636.json, run dispatch_violation for each rejected saved candidate.'
                  ' #638 requires pair 4 as the first rejection.')
            continue
        print(subprocess.list2cmdline(cmd) if os.name == 'nt' else shlex.join(cmd), flush=True)
        if args.execute:
            subprocess.run(cmd, cwd=ROOT, env=env, check=True)


if __name__ == '__main__':
    main()
