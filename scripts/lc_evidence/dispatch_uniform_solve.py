"""#645. Apply the #638 whole-tree correction to other saved worker-only failures.

Pair zero remains the accepted #627 case. Pair four belongs exclusively to
#638. This entry point neither pools outcomes nor revises a #636 receipt.
"""
import argparse
from pathlib import Path

import numpy as np

from . import dispatch_terminal_run as previous
from .record import ROOT, digest, fingerprints, private_directory, read, require, write_json


REG = ROOT/'references/lc_evidence_dispatch_uniform_20261228.json'
FILES = list(dict.fromkeys([*previous.FILES, REG, Path(__file__).resolve()]))
high, check, six = previous.high, previous.check, previous.six
tp, guard = previous.tp, previous.guard
PAIRS = tuple(k for k in range(1, 8) if k != previous.PAIR)


def offending(pair, audit, diagnosis, receipt):
    """Reconcile both signed verdicts and all reduced terminal addresses."""
    require(type(pair) is int and pair in PAIRS and audit['passed'] is False and 'checks' in audit,
            'Only other rejected saved #636 candidates')
    checks, results = audit['checks'], diagnosis['results']
    require(diagnosis['id'] == 637 and diagnosis['receipt'] == receipt
            and diagnosis['sha256_lf'] == fingerprints(check.FILES)
            and diagnosis['summary'] == check.summarize(results)
            and list(diagnosis['summary']) == ['debt_W']
            and list(diagnosis['summary']['debt_W']) == ['6']
            and [r['sign'] for r in results] == [2*pair+1, 2*pair]
            and not high.release.review.check_pair(checks, pair, six.EDGES),
            'Signed original rejection solely at the worker leaf')
    indexes = []
    for old, report in zip(checks, results, strict=True):
        high.release.margins_check(old)
        require(old['fraction'] == 1. and not old['passed'] and not old['failed']
                and list(old['bad']) == ['strict'] and old['limit'] <= 1.e-8
                and not any(m['over'] or m['nonpositive'] for m in old['margins'])
                and abs(report['minimum']-old['minima']['strict']) <= 1.e-11
                and list(report['issues']) == ['debt_W'] and list(report['issues']['debt_W']) == ['6'],
                'Original full-shock trial has no additional failure')
        leaf = report['issues']['debt_W']['6']
        ids = leaf['rows']
        require(ids and all(type(k) is int and 0 <= k < 8**6 for k in ids)
                and ids == sorted(set(ids)) and leaf['minimum'] == report['minimum'] < 0.,
                'Strictly negative terminal worker debt at valid addresses')
        indexes.append(ids)
    require(indexes[0] == indexes[1], 'Both signs identify the same worker breaches')
    return indexes[0]


def prepare(base, root, pair, edition):
    require(type(pair) is int and pair in PAIRS and edition in ('A', 'B')
            and read(REG)['id'] == 645, 'Registered additional pair and archive')
    stamp = fingerprints(FILES)
    t, key, _, reference = high.prepare(base, root, pair, edition)
    origin = root/'runs636'/f'pair{pair}'
    require(key['sign'] == 2*pair+1 and origin.resolve() == root.resolve()/'runs636'/f'pair{pair}',
            'Same #636 opening and archive')
    audit = six.signed(origin, reference)
    path = root/f'violation637_{pair}.json'
    source = digest(path)
    ids = offending(pair, audit, read(path), digest(origin/'review.json'))
    trial = read(origin/'trial.json')
    six.trace(trial)
    require('sha' in trial and 'error' not in trial
            and trial['trace'][-1]['limit'] == audit['checks'][0]['limit'], 'Saved candidate and trace')
    x, v = six.load(origin/'tree.npz', trial['sha'])
    np.testing.assert_array_equal(x[0][0], t.s)
    with six.d5.model.installed(t, 'both'):
        old = t.residual(x[-1][ids], v[-1][ids])
        with tp.terminal(t):
            changed = t.residual(x[-1][ids], v[-1][ids])
            derivative = previous.verify_projection(t, x[-1], v[-1], ids)
        other = np.arange(32) != tp.LEAF_ROW
        np.testing.assert_array_equal(old[:, other], changed[:, other])
        worker = changed[:, tp.LEAF_ROW]
        require(np.max(abs(old)) <= 1.e-8 and np.isfinite(worker).all() and max(worker) < 0.,
                'Projection detects each old worker breach and preserves all other rows')
    require(source == digest(path) and stamp == fingerprints(FILES), 'Stable #637 input and program')
    return t, key, v, dict(id=645, pair=pair, source=source, sha256_lf=stamp, offending=len(ids),
                           derivative=derivative, initial_peak=float(np.max(abs(worker))))


def inspect(t, folder, key):
    trial = read(folder/'trial.json')
    six.trace(trial)
    result = dict(trial=digest(folder/'trial.json'), kernel=digest(folder/'kernel.json'))
    require(('error' in trial) != ('sha' in trial), 'One recorded numerical outcome')
    if 'error' in trial:
        return dict(result, passed=False, error=trial['error'])
    x, v = six.load(folder/'tree.npz', trial['sha'])
    checks = guard.verify(t, x, v, key)
    passed = high.release.review.check_pair(checks, key['sign']//2, six.EDGES)
    require(checks[0]['limit'] == trial['trace'][-1]['limit'], 'Independent whole-tree norm')
    return dict(result, passed=passed, checks=checks, after=six.d5.snapshot(t, x, v, key) if passed else None)


def run(base, root, pair, action, workers):
    require(action in ('run', 'verify') and type(workers) is int and 1 <= workers <= 8,
            'A computation or B replay with one to eight workers')
    verify = action == 'verify'
    t, key, seed, head = prepare(base, root, pair, 'B' if verify else 'A')
    folder = root/'runs645'/f'pair{pair}'
    require(folder.resolve() == root.resolve()/'runs645'/f'pair{pair}', 'Dedicated #645 directory')
    if not verify and not folder.exists():
        write_json(private_directory(folder)/'registration.json', head)
    require(read(folder/'registration.json') == head, 'Registered alternate closure and prior candidate')
    with six.d5.model.installed(t, 'both'), tp.terminal(t):
        if not verify and not (folder/'trial.json').exists():
            with tp.installed(t, base, 'both', workers) as counts:
                six.correct(t, folder, seed)
            write_json(folder/'kernel.json', dict(workers=workers, counts=counts))
        del seed
        record = inspect(t, folder, key)
    require(head['sha256_lf'] == fingerprints(FILES)
            and head['source'] == digest(root/f'violation637_{pair}.json'), 'Stable procedure and diagnosis')
    if not verify and not (folder/'audit.json').exists():
        write_json(folder/'audit.json', record)
    require(read(folder/'audit.json') == record, 'Full signed projected-tree replay')
    if verify:
        if not (folder/'review.json').exists():
            write_json(folder/'review.json', dict(edition='B', source=digest(folder/'registration.json'),
                       audit=digest(folder/'audit.json'), passed=record['passed']))
        six.signed(folder, head)
    print('uniform', pair, action, record['passed'], flush=True)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ('base', 'root'):
        cli.add_argument('--'+name, type=Path, required=True)
    cli.add_argument('--pair', type=int, required=True, choices=PAIRS)
    cli.add_argument('--action', choices=('run','verify'), required=True)
    cli.add_argument('--workers', type=int, default=6, choices=range(1,9))
    run(**vars(cli.parse_args()))
