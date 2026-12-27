"""Frozen #571 seller delivery floor. Never change stocks, prices or controls.

The buffer is a claim on existing free inventory, billed only on delivery.
It is not a second batch, paid material or an equilibrium with a new floor.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path

if __name__ == '__main__':
    for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS',
                 'BLIS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
        os.environ[name] = '1'

import numpy as np

from . import dispatch_ledger as ledger
from .record import ROOT, check_hashes, digest, fingerprints, read, require, write_json

lag = ledger.lag
OUT = ROOT/'local/dispatch_20261227/floor_bound'
FILES = list(dict.fromkeys([*ledger.FILES, Path(__file__).resolve()]))
RHOS = (.25, .5, 1.)
NAMES = ('quarter', 'half', 'full')
EPS = 1.e-8
DEPTH = 4
LEAVES = 8**DEPTH
STAGES = ('inherited', 'parent', 'target', 'other_dynamic', 'terminal')


def screen(free, due, survival, tau, advance):
    """Each ratio is the largest unconstrained rho on this fixed branch."""
    require(free.shape == due.shape and free.ndim == 1 and len(free)
            and np.isfinite(free).all() and np.isfinite(due).all()
            and free.min() >= -EPS and due.min() > 0. and 0. < survival <= 1.
            and 0. <= tau < 1. and 0. <= advance < 1., 'Positive uncovered seller commitment')
    exposed = (1.-tau)*(1.-advance)*due/survival
    cap = free/exposed
    slack = free[:, None]-exposed[:, None]*np.asarray(RHOS)
    require(np.isfinite(cap).all() and np.isfinite(slack).all(), 'Finite seller floor')
    status = (slack > EPS).astype(np.int8)-(slack < -EPS).astype(np.int8)
    return cap, status


def balances(t, x, v):
    """Check inherited stock before the first action and each end-of-period balance."""
    m = t.m
    require(len(x) == len(v) == 5 and m.loss == m.p.inventory_survival
            and np.array_equal(t.prob, np.full(8, 1/8)), 'Original depth and weights')
    yield x[0][:, 18], x[0][:, 19]
    for k, (state, controls) in enumerate(zip(x, v, strict=True)):
        require(state.shape == (8**k, 27) and controls.shape == (8**k, 32), 'Complete signed tree')
        free = m.positive_anchor[17]*np.exp(controls[:, 17])-m.qref
        order = m.positive_anchor[2]*np.exp(controls[:, 2])
        due = (1.-m.late)*order+m.late*state[:, 5]
        if k < DEPTH:
            # All children carry the same seller balance and original next due.
            ledger.close(np.repeat(free, 8), x[k+1][:, 18], 'Physical free-stock transfer')
            ledger.close(np.repeat(due, 8), x[k+1][:, 19], 'Next obligation transfer')
        else:
            z = t.allocation(state, controls)
            ledger.close(free, z['inv'], 'Terminal free stock')
            ledger.close(due, z['due_next'], 'Terminal scheduled delivery')
        yield free, due


def inspect(levels, j, survival, tau, advance):
    """Return compressed node classes and first-hit counts in terminal-path units."""
    require(j in (1, 2), 'Original ordinary or delayed target')
    alive = np.ones((1, len(RHOS)), dtype=bool)
    dynamic = alive.copy()
    rows = []
    for k, (free, due) in enumerate(levels, -1):
        require(len(free) == 8**max(k, 0) and k <= DEPTH, 'One canonical layer')
        cap, status = screen(free, due, survival, tau, advance)
        if k > 0:
            alive, dynamic = (np.repeat(z, 8, axis=0) for z in (alive, dynamic))
        role = {-1:'inherited', j-1:'parent', j:'target', DEPTH:'terminal'}.get(k, 'other_dynamic')
        touch = status <= 0
        scale = LEAVES//len(free)
        first = (alive & touch).sum(0)*scale
        alive &= ~touch
        first_dynamic = np.zeros(len(RHOS), dtype=int)
        if 0 <= k < DEPTH:
            first_dynamic = (dynamic & touch).sum(0)*scale
            dynamic &= ~touch
        rows.append(dict(layer=k, role=role, cap=cap, status=status, first=first,
                         first_dynamic=first_dynamic))
    require(len(rows) == DEPTH+2 and
            np.all(sum(r['first'] for r in rows)+alive.sum(0) == LEAVES) and
            np.all(sum(r['first_dynamic'] for r in rows)+dynamic.sum(0) == LEAVES),
            'Complete first-touch accounting')
    return rows


def describe(block):
    """Node medians pool compressed nodes. Pair and target flags give each history one vote."""
    ratios = np.concatenate([r['cap'] for _, _, r in block])
    pairs = {(d, k) for d, k, _ in block}
    days = {d for d, _ in pairs}
    statuses = np.concatenate([r['status'] for _, _, r in block])
    report = dict(nodes=len(ratios), pairs=len(pairs), targets=len(days),
                  min_supported=float(ratios.min()), median_supported=float(np.median(ratios)))
    for i, name in enumerate(NAMES):
        s = statuses[:, i]
        touched = {(d, k) for d, k, r in block if (r['status'][:, i] <= 0).any()}
        breached = {(d, k) for d, k, r in block if (r['status'][:, i] < 0).any()}
        report[name] = dict(strict=int((s > 0).sum()), boundary=int((s == 0).sum()),
                            violation=int((s < 0).sum()), covered=int((s >= 0).sum()),
                            touch_pairs=len(touched), touch_targets=len({d for d, _ in touched}),
                            violation_pairs=len(breached), violation_targets=len({d for d, _ in breached}),
                            first_leaves=int(sum(r['first'][i] for _, _, r in block)),
                            first_dynamic_leaves=int(sum(r['first_dynamic'][i] for _, _, r in block)))
    return report


def summary(entries):
    require(set(entries) == {(d, k) for d in lag.DAYS for k in range(8)}, 'All original pairs')
    rows = [(d, k, r) for (d, k), parts in entries.items() for r in parts]
    layers = {str(i):describe([z for z in rows if z[2]['layer'] == i]) for i in range(-1, DEPTH+1)}
    stages = {role:describe([z for z in rows if z[2]['role'] == role]) for role in STAGES}
    stages['dynamic'] = describe([z for z in rows if 0 <= z[2]['layer'] < DEPTH])
    paths = len(entries)*LEAVES
    require(stages['dynamic']['nodes'] == 176*sum(8**j for j in range(DEPTH))
            and stages['terminal']['nodes'] == paths
            and all(sum(stages[k][name]['first_leaves'] for k in STAGES) <= paths
                    and stages['dynamic'][name]['first_dynamic_leaves'] <= paths for name in NAMES),
            'Complete coverage and disjoint first hits')
    return dict(paths=paths, stages=stages, layers=layers)


def study(base, ix, mode, edition, benchmark):
    code = f'i{ix}_{mode}'
    path = base/'载荷核查572'/code/edition/'audit.json'
    pin = digest(path)
    note = read(path)
    check_hashes(note, lag.FILES)
    require(lag.projection(note) == benchmark and note['audit']['accepted'] == 176,
            'Original complete #572 panel')
    t, _, stamp, news, terms = lag.src.prepare(base, ix, mode, edition)
    root = base/'前期载荷571'
    sealed, lanes = lag.attest(root, ix, mode, stamp)
    require(lanes == note['lanes'] and stamp['local'] == note['local'], 'Same four signed lanes')
    source, proof = {}, hashlib.sha256()
    for d in lag.DAYS:
        month, layer = lag.physical.market.opening(d)
        j, old = layer-1, news[month]
        delta = terms[d]['response']['nearest']['control']
        require(old['layers'][d] == j-1, 'Identical target clock')
        for k in range(8):
            # Same key as #571 prepare, without loading an unrelated #544 seed.
            key = dict(**stamp, month=month, day=d, layer=j, sign=2*k+1, cover=old['cover'],
                       ratio=old['ratio'], delta=delta)
            p = lag.src.prev.path(root, ix, mode, k % lag.src.LANES)/d/f'pair{k}'
            require(sealed[d, k]['passed'] and digest(p/'audit.json') == sealed[d, k]['receipt'],
                    'Accepted and signed #571 witness')
            attempt, archive = lag.src.prev.load(t, p, key, False)
            require(attempt['passed'] and archive is not None, 'No substituted control')
            x, v = archive
            lag.src.prev.identity(t, lag.src.prev.old.root(t, key), x[0][0], delta)
            results = inspect(balances(t, x, v), j, t.m.loss, t.m.tau, t.m.e)
            for z in results:
                proof.update(z['cap'].tobytes())
                proof.update(z['status'].tobytes())
            source[d, k] = results
            del archive, x, v
    require(pin == digest(path), 'Stable #572 receipt')
    return summary(source), proof.hexdigest()


def run(base, ix, mode):
    base = Path(base).resolve()
    require((ix, mode) in lag.DESIGNS and not base.is_relative_to(ROOT), 'Signed private inputs')
    code = f'i{ix}_{mode}'
    stamp = fingerprints(FILES)
    public = read(lag.PUBLIC)
    lag.portable(public)
    a, b = (study(base, ix, mode, ed, public['groups'][code]) for ed in 'AB')
    require(a == b and stamp == fingerprints(FILES), 'Identical A/B branches and aggregate counts')
    require(OUT.resolve().is_relative_to(ROOT/'local'), 'Local private output')
    write_json(OUT/f'{code}.json', dict(family=571, policy=code, sha256_lf=stamp,
               thresholds=dict(zip(NAMES, RHOS, strict=True)), tolerance=EPS,
               paired=True, **a[0]))
    return a[0]


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--base', type=Path, required=True)
    cli.add_argument('--ix', type=int, choices=(1, 3), required=True)
    cli.add_argument('--mode', choices=('free', 'near'), required=True)
    out = run(**vars(cli.parse_args()))
    print(json.dumps({k:{q:z[q]['touch_targets'] for q in NAMES} for k,z in out['stages'].items()}))
