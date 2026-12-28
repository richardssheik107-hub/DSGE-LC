"""#655. Reconcile the original receipts and both #654 corrections before pooling."""
from math import fsum, isclose
from pathlib import Path

import numpy as np

from . import dispatch_uniform_release as prior, dispatch_uniform_pool as uniform
from .record import ROOT, digest, fingerprints, read, require

previous, interior, old, six = prior.previous, prior.interior, prior.old, prior.six
FILES = list(dict.fromkeys([*prior.FILES, prior.INTERIOR, Path(__file__).resolve()]))
WARM = (4, 5)


def _attempt(k, audit):
    ok = audit['passed']
    require(type(ok) is bool, 'Explicit projected verdict')
    info = dict(pair=k, route='resolved' if k in WARM else 'rechecked', passed=ok)
    if 'checks' not in audit:
        require(not ok and 'error' in audit, 'Only signed numerical failures may omit checks')
        return info
    checks = audit['checks']
    require(interior._verdict(checks, k, True) == ok
            and checks[0]['worker_binding'] == checks[1]['worker_binding'],
            'Both signs under one terminal rule')
    info.update(peak=max(c['limit'] for c in checks), bound=checks[0]['worker_binding'],
                strict_min=min(c['minima']['strict'] for c in checks),
                worker=max(c['maxima'][n] for c in checks for n in previous.alt.guard.leaf.WORKER_KEYS))
    if ok:
        require(0 <= info['peak'] <= 1.e-8 and 0 <= info['worker'] <= 1.e-8
                and np.isfinite(info['strict_min']) and info['strict_min'] > 0,
                'Same residual and strict-margin gates')
    return info


def _pair(root, case, rank0, stamp):
    k = case['pair']
    folder = root/'runs636'/f'pair{k}' if k else root/'runs627/both/rank0'
    head = read(folder/'registration.json')
    receipt = digest(folder/'review.json')
    require(head['arm'] == 'both' and head['sha256_lf'] == fingerprints(old.run.FILES if k else six.FILES)
            and (head['id'] == 636 and head['pair'] == k and head['reference'] == rank0 if k
                 else head['id'] == 627 and head['rank'] == 0 and receipt == rank0),
            'Same original high-cover anchor and code')
    original, sha = previous.record(folder, head, k)
    require(case['receipt'] == receipt and sha and case['passed'] is original['passed']
            and original['passed'] is (k not in WARM), 'Preserve all original verdicts')
    if k in WARM:
        four, five = head['four']['mean'], head['five']['mean']
        folder = root/'runs654'/f'pair{k}'
        new = read(folder/'registration.json')
        file = root/f'violation637_{k}.json'
        diagnosis = read(file)
        require(new['id'] == 654 and type(new['pair']) is int and new['pair'] == k
                and new['sha256_lf'] == stamp and new['prior'] == receipt
                and new['source'] == digest(file) and new['parent_sha'] == sha
                and new['initialization']['converged'] is True and 0 <= new['derivative'] < 1.e-11
                and diagnosis['id'] == 637 and diagnosis['receipt'] == receipt
                and diagnosis['sha256_lf'] == fingerprints(previous.alt.check.FILES)
                and [r['sign'] for r in diagnosis['results']] == [2*k+1, 2*k]
                and all(new['offending'] == len(r['issues']['debt_W']['6']['rows']) > 0
                        for r in diagnosis['results']),
                'Correction bound to this original candidate, diagnosis and program')
        audit, _ = previous.record(folder, new, k)
    else:
        audit = read(root/f'interior645_{k}.json')
        four, five, incumbent = case['means']
        require(audit['id'] == 645 and audit['pair'] == k and audit['receipt'] == receipt
                and audit['sha256_lf'] == fingerprints(interior.FILES)
                and audit['after'] == original['after'] and incumbent == original['after']['mean']
                and (five == head['five']['mean'] and four == head['four']['mean'] if k
                     else five == head['before']['mean']), 'Unchanged interior snapshots')
        # Rank zero predates #636 and has no four-step mean in its signed header.
        paths = np.asarray(case['paths'])
        require(paths.shape in ((3, 8, 4), (3, 64, 4)) and np.isfinite(paths).all()
                and np.allclose(paths.mean(1), case['means'], atol=1.e-11, rtol=0.),
                'Reconcile all matched path means')
    info = _attempt(k, audit)
    return info, dict(pair=k, passed=info['passed'], four=four, five=five,
                      six=audit['after']['mean'] if info['passed'] else None)


def _reduce(rows):
    summary = uniform.pool(rows)
    if summary is None:
        return None, None
    # Recompute the eight equal-weight means independently of the array reduction.
    means = [[fsum(row[d][j] for row in rows)/8 for j in range(4)] for d in uniform.DEPTHS]
    tol = uniform.TOL
    signs = [[int(v > tol)-int(v < -tol) for v in a] for a in means]
    draws = [sum(row[d][2] < -tol for row in rows) for d in uniform.DEPTHS]
    require(signs == summary['signs'] and draws == summary['draws']
            and all(isclose(abs(means[i+1][j]-means[i][j]), summary['changes'][i][j],
                            rel_tol=1.e-13, abs_tol=1.e-14) for i in range(2) for j in range(4)),
            'Same directions, inventory draws and absolute changes of means')
    return summary, means[-1]


def pool(root, warm_files):
    """Return (public summary, private six-step mean). Never average a subset.

    A signed failure leaves both the distribution and mean unset. Missing or
    inconsistent receipts are input errors, not signed numerical failures.
    Include warm_files alongside FILES when fingerprinting the calling release.
    """
    root = Path(root)
    require(not root.resolve().is_relative_to(ROOT), 'Use the private archive')
    warm_files = list(warm_files)
    stamp = fingerprints(warm_files)
    ref = read(prior.INTERIOR)
    prior.verify(ref, interior_only=True)
    source = read(root/'high636.json')
    cases = source['cases']
    require(stamp and source['summary'] == read(old.PUBLIC) and source['market'] is None
            and len(cases) == 8 and all(type(c['pair']) is int and c['pair'] == i
                                        for i, c in enumerate(cases)), 'Eight ordered original pairs')
    details, rows = zip(*(_pair(root, c, cases[0]['receipt'], stamp) for c in cases), strict=True)
    require([u for u in details if u['pair'] not in WARM] == ref['attempts']
            and fingerprints(warm_files) == stamp, 'Unchanged interior audit and correction program')
    summary, mean = _reduce(list(rows))
    return dict(id=655, signs_per_pair=2, edges_per_sign=six.EDGES, attempts=list(details),
                passed=sum(u['passed'] for u in details), uniform=summary), mean
