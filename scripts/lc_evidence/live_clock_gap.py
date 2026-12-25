"""Post-result, equal-count omissions and residual covariance accounting for 366."""
import argparse
from itertools import combinations, product
from pathlib import Path

import numpy as np

from . import live_clock as clock
from .record import (ROOT, VERIFY, check_hashes, close, digest, fingerprints, finish, private_directory,
                     read, require, rows, write_json)

PLAN = ROOT/'references/lc_evidence_live_clock_gap_plan_20261225.json'
require(digest(PLAN, True) == 'c5a831df170c92636f3b3135077d9a062a8e7643f3a44bd6b2c1079e290a859a',
        'Changed follow-up protocol')
OUT = VERIFY/'lc_evidence_live_clock_gap_20261225.json'
FILES = [Path(__file__).resolve(), PLAN, clock.OUT, *clock.FILES]
EVENTS = ['long_gap', 'missed_week']
TARGETS = ['d_end', 'early', 'after_pre', 'tail']
COLS = TARGETS+['s', 'b', 'prod', 'price']


def residual(x, mode, group=None):
    controls = [np.ones(len(x))]
    if mode == 'pq':
        controls.extend(x[:, -2:].T)
    if group is not None:
        controls.append(group)
    a = np.column_stack(controls)
    coef, _, rank, _ = np.linalg.lstsq(a, x, rcond=None)
    require(rank == a.shape[1], 'Group or controls redundant')
    return x-a@coef


def correlations(z):
    q = z[:, :6]
    lengths = np.linalg.norm(q, axis=0)
    require(np.all(lengths > 1.e-12), 'No variation')
    a = q/lengths
    return a[:, :4].T@a[:, 4:]


def decomposition(x, mask, mode):
    original = residual(x, mode)
    outside = correlations(residual(x[~mask], mode))
    indicator = correlations(residual(x, mode, mask))
    result = {}
    for i, item in enumerate(TARGETS):
        for j, quote in enumerate(['s', 'b'], 4):
            a, z = original[:, i], original[:, j]
            den = np.linalg.norm(a)*np.linalg.norm(z)
            v = {}
            for key, ix in [('event', mask), ('other', ~mask)]:
                aa, zz = a[ix], z[ix]
                v[key] = float(((aa-aa.mean())@(zz-zz.mean()))/den)
            n, m = int(sum(mask)), int(sum(~mask))
            v['between'] = float(n*m/(n+m)*(a[mask].mean()-a[~mask].mean())
                                 *(z[mask].mean()-z[~mask].mean())/den)
            total = float(a@z/den)
            close(sum(v.values()), total, 1.e-11)
            v.update(full=total, excluded=float(outside[i, j-4]), indicator=float(indicator[i, j-4]))
            result[item+'_'+quote] = v
    return result


def deletion_rows(x, mask, quote, flag):
    n = len(x)
    rows_out = []
    for deleted in combinations(range(n), int(mask.sum())):
        omit = np.isin(np.arange(n), deleted)
        y = correlations(residual(x[~omit], 'pq'))
        rows_out.append(dict(quote=quote, flag=flag, subset='_'.join(str(k) for k in deleted),
                             common=int(sum(omit & mask)), target=int(np.array_equal(omit, mask)),
                             d_end=float(y[0, 0]), early=float(y[1, 0])))
    return rows_out


def deletion_summary(data):
    chosen, = [r for r in data if r['target']]
    result = {}
    for col in ['d_end', 'early']:
        score = chosen[col]
        vals = np.array([r[col] for r in data])
        untouched = [r[col] for r in data if r['common'] == 0]
        result[col] = dict(cases=len(data), score=score, higher=int(sum(vals > score+1.e-11)),
                           ties=int(sum(abs(vals-score) <= 1.e-11)), low=float(vals.min()),
                           high=float(vals.max()), nonnegative=int(sum(vals >= 0)),
                           no_overlap=len(untouched), no_overlap_nonnegative=sum(x >= 0 for x in untouched))
    return result


def run(first, out):
    root = private_directory(out)
    base = read(clock.OUT)
    clock.verify(base)
    links = rows(first/'linked.csv', base['local_sha256']['linked.csv'])
    extra, checks, sensitivity = [], {}, {}
    for quote, event in product(['close', 'settle'], EVENTS):
        key = quote+'.'+event
        for rank in range(6, 11):
            active = [r for r in links if r['quote'] == quote and r['spot'] == 'spot' and int(r['rank']) == rank]
            x = np.array([[float(r[k]) for k in COLS] for r in active])
            mask = np.array([bool(int(r[event])) for r in active])
            require(len(active) == 16 and sum(mask) == (4 if event == 'long_gap' else 3), 'Event support')
            for mode in ['pq', 'raw']:
                d = decomposition(x, mask, mode)
                if rank == 10:
                    checks[key+'.'+mode] = d
                for item in ['early_s', 'd_end_s', 'tail_b']:
                    for approach in ['excluded', 'indicator']:
                        label = '.'.join([event, mode, item, approach])
                        sensitivity.setdefault(label, []).append(d[item][approach])
            if rank == 10:
                cases = deletion_rows(x, mask, quote, event)
                checks[key+'.omissions'] = deletion_summary(cases)
                extra.extend(cases)
                checks[key+'.q'] = {k: [float(np.corrcoef(x[:, COLS.index(k)], x[:, -2])[0, 1]),
                                        float(np.corrcoef(x[~mask, COLS.index(k)], x[~mask, -2])[0, 1])]
                                    for k in ['early', 'd_end', 'tail', 's']}
    bands = {k: dict(n=len(v), low=min(v), high=max(v), negative=sum(z < 0 for z in v))
             for k, v in sensitivity.items()}
    report = dict(sha256_lf=fingerprints(FILES), after_prior=True, rows=len(extra), tenth=checks, bands=bands)
    return finish(root, report, {'equal_count.csv': extra})


def verify(r):
    check_hashes(r, FILES)
    require(r['after_prior'] and r['rows'] == 4760 and len(r['bands']) == 24, 'Follow-up grid')
    for k, metrics in r['tenth'].items():
        if k.endswith('omissions'):
            for item, row in metrics.items():
                close(row['score'], r['tenth'][k[:-9]+'pq'][item+'_s']['excluded'])
                require(row['higher']+row['ties'] <= row['cases'] and row['ties'] >= 1, 'Ranks')
        if k.endswith(('pq', 'raw')):
            for row in metrics.values():
                close(row['full'], row['between']+row['event']+row['other'])
    return True


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    for key in ('first', 'out'):
        p.add_argument('--'+key, type=Path, required=True)
    p.add_argument('--public', action='store_true')
    v = p.parse_args()
    result = run(v.first, v.out)
    verify(result)
    if v.public:
        write_json(OUT, result)
    else:
        require(result == read(OUT), 'Gap checks differ')
    print(result['rows'])
