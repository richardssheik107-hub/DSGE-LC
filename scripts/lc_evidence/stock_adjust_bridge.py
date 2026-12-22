"""Reopen all 76 tapes. Compare first-month signed responses and section 68 rectangles."""
import argparse
import json
from pathlib import Path

import numpy as np

from . import stock_adjust_paths as paths
from .record import (VERIFY, check_hashes, close, fingerprints, finish, private_directory,
                     read, require, rows, write_json)

band = paths.sc.stock.market
la = paths.lin.la
OUT = VERIFY/'lc_evidence_stock_adjust_bridge_20261222.json'
FILES = list(dict.fromkeys([*paths.FILES, paths.OUT, band.OUT, Path(__file__).resolve()]))
PLAN = dict(rules=[0, 1], chart=[5, .50], shock=[0, 1], horizon=69, all_pairs=40*68,
            note='Monthly CPI-deflated prices and three-route output. Finite rectangular envelope '
                 'over all observed T6 paths, not a support statement. Impact is positive branch less negative branch '
                 'in levels at the deterministic anchor. Separate the inventory ownership classes.')


def channel(levels, signs):
    require(len(levels['spot']) == len(signs) == 16 and
            len(np.unique(signs, axis=0)) == 16 and set(np.unique(signs)) == {-1, 1},
            'Sign grid')
    result = []
    for k in PLAN['shock']:
        pairs = []
        for i in np.flatnonzero(signs[:, k] == 1):
            target = signs[i].copy()
            target[k] = -1
            j = np.flatnonzero(np.all(signs == target, axis=1))
            require(len(j) == 1, 'Unpaired branch')
            pairs.append((i, j[0]))
        left, right = np.asarray(pairs).T
        values = {name: data[left]-data[right] for name, data in levels.items()}
        close(float(abs(values['inv']+values['locked']-values['physical']).max()), 0., 1e-12)
        close(float(abs(values['own']+values['toll']-values['q']).max()), 0., 1e-12)
        result.append({key: [float(r.mean()), float(r.min()), float(r.max())]
                       for key, r in values.items()})
    return result


def verify_tape(folder, ref):
    data = rows(folder/'rows.csv', ref['local_sha256']['rows.csv'])
    signs = rows(folder/'tapes.csv', ref['local_sha256']['tapes.csv'])
    tape = {(r['group'], int(r['path'])): json.loads(r['signs']) for r in signs}
    require(tape == {(tag, i): s.tolist() for tag, a in paths.tapes() for i, s in enumerate(a)},
            'Seed or path mismatch')
    result = {}
    for tag, expected in ref['groups'].items():
        block = sorted([r for r in data if r['tag'] == tag], key=lambda u: (int(u['path']), int(u['t'])))
        require(len(block) == expected['attempted'] and
                sum(r['valid'] == 'True' for r in block) == expected['passed'], 'Missing rows')
        for row in block:
            raw = json.loads(row['raw'])
            require(int(row['sign']) == tape[tag, int(row['path'])][int(row['t'])], 'Wrong shock')
            if row['error']:
                continue
            close(float(row['peak']), max(map(abs, raw.values())), 1.e-14)
        result[tag] = block
    return result


def leave_one_path(block, known, targets):
    """Distinguish pooled movement from finite-path dispersion, with no refitting."""
    fields = ('pq', 'ps', 'qs', 'sd_ratio')
    sizes = paths.PLAN['matched']
    y = np.array([[float(r[k]) for r in block] for k in ('spot', 'q', 'physical')])
    g = np.diff(np.log(y.reshape(3, sizes, 69)[:, :, 52:]), axis=2)
    # By path, taking all adjacent-change pairs is equivalent to demeaning.
    left, right = np.triu_indices(16, 1)
    z = g[:, :, left] - g[:, :, right]
    gram = np.einsum('ipd,jpd->pij', z, z)
    total = gram.sum(0)
    full = paths.lin.score(total)
    for k in fields:
        close(full[k], known[k], 1e-11)
    omitted = [paths.lin.score(total-r) for r in gram]
    individual = [paths.lin.score(r) for r in gram]
    bounds = {k: [min(t[k] for t in targets), max(t[k] for t in targets)] for k in fields}
    def count(keys):
        return sum(all(bounds[k][0] <= r[k] <= bounds[k][1] for k in keys) for r in individual)
    return dict(leave_one={k: [min(t[k] for t in omitted), max(t[k] for t in omitted)] for k in fields},
                in_range={k: count([k]) for k in fields}, simultaneous=count(fields),
                pq_ps=count(['pq', 'ps']))


def bridge(folder, record, box, quotes, out):
    table = verify_tape(folder, record)
    levels = {k: np.array([float(row[k]) for row in table['impact']])
              for k in ('spot', 'q', 'own', 'toll', 'physical', 'inv')}
    levels['locked'] = np.array([float(row['earmarked']) + float(row['client']) for row in table['impact']])
    eps = paths.sa.Adjustment(0.).eps
    require([int(row['sign']) for row in table['impact']] == list(range(16)), 'Impact order')
    v = dict(impact=channel(levels, eps), all_pass=record['all_pass'], prices=[])
    if any(g['requested'] != g['audited'] for g in record['groups'].values()):
        v['incomplete'] = True
        return v
    observed = read(paths.lin.OUT)['observed']
    targets = [r for k in ('monthly', 'common_last', 'common_nearest') for r in observed[k]]
    v['matched'] = leave_one_path(table['matched'], record['groups']['matched']['windows']['monthly'], targets)
    changes = []
    for tag in ('matched', 'extra'):
        block = table[tag]
        n = paths.PLAN[tag]
        require([(int(row['path']), int(row['t'])) for row in block] ==
                [(i, t) for i in range(n) for t in range(69)], 'Order')
        p, q = [np.array([float(row[k]) for row in block]).reshape(n, 69) for k in ('spot', 'q')]
        changes.append(np.diff(np.log([p, q]), axis=2).reshape(2, -1))
    for rule in PLAN['rules']:
        lo, hi = band.market(box, quotes[rule][0])
        r, gap = band.coverage(np.hstack(changes), lo, hi)
        out.extend(dict(factor=record['factor'], rule=rule, index=37+t, price=float(a), output=float(b))
                   for t, (a, b) in enumerate(gap.T))
        v['prices'].append(r)
    return v


def validate(v):
    check_hashes(v, FILES)
    ref = paths.validate(read(paths.OUT))
    require(v['plan'] == PLAN and list(v['results']) == paths.PLAN['design'], 'Scope')
    for k, r in v['results'].items():
        require(r['all_pass'] == ref['runs'][k]['all_pass'] and
                len(r['prices']) == (0 if r.get('incomplete') else 2), 'Missing cases')
        for s in r['impact']:
            close(s['inv'][0]+s['locked'][0], s['physical'][0], 1e-12)
            close(s['own'][0]+s['toll'][0], s['q'][0], 1e-12)
            require(all(t[1] <= t[0] + 1e-14 and t[0] <= t[2] + 1e-14 for t in s.values()), 'Impact')
        if 'matched' in r:
            t = r['matched']
            require(0 <= t['simultaneous'] <= t['pq_ps'] <= min(t['in_range'][k] for k in ['pq', 'ps'])
                    and max(t['in_range'].values()) <= 32, 'Individual overlap')
            for key, (lo, hi) in t['leave_one'].items():
                require((0 < lo <= hi if key == 'sd_ratio' else -1 <= lo <= hi <= 1), 'Omission range')
        for t in r['prices']:
            require(t['n'] == PLAN['all_pairs'] and 0 <= t['zero_joint'] <= min(t['zero']) <= 27 and
                    t['zero_joint'] <= t['shifted_joint'] <= min(t['shifted']) <= 27, 'Coverage')
    return v


def run(base, e, root, out):
    private_directory(out)
    ref = paths.validate(read(paths.OUT))
    src = la.inputs(base, e/'产能口径/正式核验')
    box, _ = la.ledger(src, *PLAN['chart'])
    quotes = la.price_clocks(base, src)
    details = []
    results = {k: bridge(root/k, r, box, quotes, details) for k, r in ref['runs'].items()}
    require(bool(details), 'No complete panel')
    v = validate(dict(plan=PLAN, sha256_lf=fingerprints(FILES), results=results))
    return finish(out, v, {'gaps.csv': details})


if __name__ == '__main__':
    cli = argparse.ArgumentParser()
    for k in ('base', 'e', 'root', 'out'):
        cli.add_argument('--'+k, type=Path, required=True)
    cli.add_argument('--publish', action='store_true')
    args = cli.parse_args()
    result = run(args.base, args.e, args.root, args.out)
    if args.publish:
        write_json(OUT, result)
