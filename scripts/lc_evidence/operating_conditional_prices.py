"""Use archived 16-way forks at t+1 to price the previous R7 state at t.

One quote per history and date. The realized child is just a consistency check.
No policy evaluations, interpolation of missing branches or selection on success.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from . import conditional_forks as forks, operating_balances as balances
from .record import (VERIFY, check_hashes, digest, fingerprints, finish, private_directory,
                     read, require, rows, write_json)

FILES = list(dict.fromkeys([*balances.FILES, *forks.FILES, Path(__file__).resolve()]))
OUT = VERIFY/'lc_evidence_operating_conditional_prices_20261220.json'
PLAN = dict(models=list(balances.SOURCES), rule='R7', seed=forks.PLAN['seed'], paths=32,
            valuation=[34, 61], delivery=[35, 62], signs=16, probability=1/16,
            identity=1e-11, limit=1e-8, settlement=1e-12,
            premium='E_t[P(t+1)]-F(t)', basis='F(t)-P(t)',
            note='Inclusive dates. Equal masses on all 16 successors of each realized history. '
                 'Keep failed branches. No inference of a pricing kernel from realized returns.')


def prices(spot, forward, children, selected):
    p = np.asarray(children, dtype=float)
    require(p.shape == (16,) and 0 <= selected < 16 and np.isfinite([spot, forward, *p]).all()
            and min(spot, forward, p.min()) > 0, 'Price support')
    mean = float(np.mean(p))
    variance = float(np.mean((p-mean)**2))
    basis, premium = forward-spot, mean-forward
    payoff = float(p[selected]-forward)
    innovation = float(p[selected]-mean)
    identity = max(abs(basis+premium-(mean-spot)), abs(payoff-premium-innovation),
                   abs(float(np.mean((p-forward)**2))-variance-premium**2))
    return dict(spot=spot, forward=forward, expected=mean, variance=variance,
                basis=basis, premium=premium, expected_change=mean-spot, payoff=payoff,
                innovation=innovation, identity=identity, collateral_pair=float(max(abs(p[::2]-p[1::2]))))


def history(source, tape):
    result = {}
    with (source/'observations.csv').open(encoding='utf-8-sig', newline='') as f:
        for r in csv.DictReader(f):
            if r['tag'] == 'fresh':
                key = int(r['path']), int(r['t'])
                require(key not in result and 0 <= key[0] < 32 and 0 <= key[1] < 69 and
                        int(r['sign']) == tape[key], 'History ID')
                result[key] = dict(spot=float(r['spot']), forward=float(r['forward']),
                                   state=np.array(json.loads(r['state'])), valid=r['valid'] == 'True')
    require(len(result) == tape.size, 'Missing histories')
    return result


def panel(name, m, tape, old, block, data, output):
    i = block['id']
    require(len(data) == block['count'] == 448, '16 signs on 28 dates')
    failed, gap = 0, 0.
    for j, t in enumerate(range(34, 62)):
        prior, child = old[i, t], old[i, t+1]
        selected = int(tape[i, t+1])
        p, bad = [], 0
        for k, row in enumerate(data[j*16:(j+1)*16]):
            require([int(row[x]) for x in ('path', 't', 'sign', 'selected')] ==
                    [i, t+1, k, selected], 'Fork clock or ordering')
            x = np.array(json.loads(row['state']))
            expected = child['state'].copy()
            expected[:4] = (prior['state'][:4]*m.p.shock_persistence + m.eps[k]*m.p.shock_scales)
            require(x.shape == expected.shape and np.isfinite(x).all(), 'State')
            gap = max(gap, float(np.max(abs(x-expected))), abs(float(row['previous'])-prior['spot']),
                      abs(x[16]-prior['forward']))
            p.append(float(row['spot']))
            if row['peak']:
                rejected = (float(row['peak']) > PLAN['limit'] or float(row['floor']) <= 0
                            or abs(float(row['settle'])) > PLAN['settlement'])
                require(rejected == bool(row['failure']), 'Branch gate')
            else:
                require(row['failure'] == 'domain', 'Unreported branch')
            bad += int(bool(row['failure']))
        gap = max(gap, abs(p[selected]-child['spot']))
        v = prices(prior['spot'], prior['forward'], p, selected)
        output.append(dict(case=name, path=i, t=t, delivery=t+1, selected=selected, failed=bad,
                           history_ok=prior['valid'] and child['valid'], **v))
        failed += bad
    require(failed == block['failed'] and gap <= PLAN['identity'], 'Branch recount or match')
    return float(gap)


def recount(base, e, name, output, pilot=None):
    m, _, sig = balances.inputs(base, e, name)
    require((m.eps[::2, :3] == m.eps[1::2, :3]).all() and
            len(np.unique(m.eps, axis=0)) == 16 and (abs(m.eps) == 1).all(), 'Sign ordering')
    tape = forks.core.draw()
    old = history(e/balances.SOURCES[name], tape)
    start, link = len(output), 0.
    for part in range(2):
        folder = e/f'条件分解{name}_{part}'
        filename = folder/('start.json' if pilot else 'audit.json')
        h = read(filename)
        check_hashes(h, forks.FILES)
        sig[f'part{part}'] = digest(filename)
        ids = list(range(part, 32, 2))
        require(h['plan'] == forks.PLAN and h['model'] == name and h['weights'] == sig['weights']
                and h['indices'] == ids and h['tape'] == tape[part::2].tolist()
                and h['part'] == part and np.array_equal(h['eps'], m.eps)
                and np.array_equal(h['scales'], m.p.shock_scales), 'Shard')
        if pilot:
            blocks = [read(folder/f'fork{i:02}.json') for i in ids if i < pilot]
        else:
            blocks = h['blocks']
        require([r['id'] for r in blocks] == [i for i in ids if not pilot or i < pilot], 'Shard IDs')
        for b in blocks:
            i = b['id']
            data = rows(folder/f'fork{i:02}.csv', b['sha256'])
            sig[f'fork{i:02}'] = b['sha256']
            link = max(link, panel(name, m, tape, old, b, data, output))
    subset = output[start:]
    def values(k):
        return [r[k] for r in subset]
    columns = ['spot', 'forward', 'expected', 'variance', 'basis', 'premium', 'expected_change',
               'payoff', 'innovation']
    stats = {k: dict(low=min(values(k)), high=max(values(k)), mean=float(np.mean(values(k))))
             for k in columns}
    nbad, prior = sum(values('failed')), int(len(subset)-sum(values('history_ok')))
    print(name, 'dates', len(subset), 'failures', nbad, 'mean basis / premium / variance',
          *(stats[k]['mean'] for k in ('basis', 'premium', 'variance')), 'link', link, flush=True)
    return dict(inputs=sig, n=len(subset), branches=len(subset)*16, failed=nbad,
                history_failed=prior, complete=not (nbad or prior), bridge=link, moments=stats,
                gap=max(values('identity')), collateral_gap=max(values('collateral_pair')))


def validate(v):
    check_hashes(v, FILES)
    require(v['plan'] == PLAN and list(v['cases']) == PLAN['models'], 'All cases')
    for r in v['cases'].values():
        require(r['n'] == 32*28 and r['branches'] == 32*28*16 and
                0 <= r['failed'] <= r['branches'] and 0 <= r['history_failed'] <= r['n']
                and r['complete'] == (r['failed'] == r['history_failed'] == 0), 'Coverage')
        require(len(r['inputs']) == 38 and all(len(s) == 64 for s in r['inputs'].values())
                and all(0 <= r[k] <= PLAN['identity'] for k in ('gap', 'bridge', 'collateral_gap')),
                'Branch identity')
        d = r['moments']
        require(all(np.isfinite(list(s.values())).all() and s['low'] <= s['mean'] <= s['high']
                    for s in d.values()) and d['variance']['low'] >= 0, 'Moments')
        u = {k: s['mean'] for k, s in d.items()}
        require(max(abs(u['basis']-u['forward']+u['spot']),
                    abs(u['premium']-u['expected']+u['forward']),
                    abs(u['premium']+u['basis']-u['expected_change']),
                    abs(u['payoff']-u['innovation']-u['premium'])) <= PLAN['identity'], 'Price identities')
    return v


def run(base, e, out, name=None, pilot=None):
    require(pilot is None or name is not None and 1 <= pilot <= 32, 'Pilot prefix')
    private_directory(out)
    sig, output = fingerprints(FILES), []
    cases = {k: recount(base, e, k, output, pilot) for k in ([name] if name else PLAN['models'])}
    v = dict(sha256_lf=sig, plan=PLAN, cases=cases)
    check_hashes(v, FILES)
    if not name:
        validate(v)
    return finish(out, v, {'prices.csv': output})


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ('base', 'e', 'out'):
        cli.add_argument('--'+key, type=Path, required=True)
    cli.add_argument('--name', choices=PLAN['models'])
    cli.add_argument('--pilot', type=int, help='First N archived paths, local only')
    cli.add_argument('--publish', action='store_true')
    a = cli.parse_args()
    require(not (a.name and a.publish), 'Only publish all cases')
    result = run(a.base, a.e, a.out, a.name, a.pilot)
    if a.publish:
        write_json(OUT, validate(result))
