"""Price and service terms of the interior E24 condition on archived R7 states.

Evaluate the same frozen policy at the current state and all 16 successors.
This is a decomposition at fixed decisions, not a no-service equilibrium.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from . import conditional_forks as forks, operating_balances as bal
from .record import (VERIFY, check_hashes, close, digest, fingerprints, finish,
                     private_directory, read, require, rows, write_json)

FILES = list(dict.fromkeys([*bal.FILES, *forks.FILES, Path(__file__).resolve()]))
OUT = VERIFY/'lc_evidence_operating_carry_20261220.json'
PLAN = dict(models=list(bal.SOURCES), rule='R7', seed=forks.PLAN['seed'], group='fresh',
            dates=[34, 61], paths=32, branches=16, batch=32, limit=1e-8, settle=1e-12,
            identity=1e-11, stock='inv', owner=1,
            note='Inclusive dates. Interior free-stock marginal values only. '
                 'Loss applies to the expected spot first, discount to surviving units. '
                 'The service side includes its own covariance. No mechanism switched off.')
LEFT = ('price_decline', 'loss', 'discount', 'price_risk', 'marginal_linear', 'marginal_quadratic')
RIGHT = ('current_service', 'next_service_mean', 'service_risk')


def service(m, x, z):
    """V is gross delivery. E is a new reserve gross of physical losses."""
    a = m.p.inventory_survival
    V = z['q'] + a*x[:, 18] - z['inv']
    E = m.e*((1-m.late)*z['c'] + m.late*x[:, 5])/a
    urgent = m.share*(V-E) - a*x[:, 18]
    positive = np.maximum(urgent, 0.)
    U = m.u*positive
    check = np.maximum.reduce([abs(z['delivered']-V), abs(z['earmarked']+z['client']-E),
                               abs(z['hurry']-positive), abs(z['U']-U)])
    return U, urgent, check


def terms(p, d, P, I, U, M, next_p, next_u):
    """All rows use equal probabilities. Covariances are population moments."""
    a = p.inventory_survival
    require(M.shape == next_p.shape == next_u.shape == (len(P), 16) and
            np.all(M > 0) and np.all(next_p > 0), 'Conditional kernel')
    em, ep, eu = (np.mean(z, axis=1) for z in (M, next_p, next_u))
    cp = np.mean((M-em[:, None])*(next_p-ep[:, None]), axis=1)
    cu = np.mean((M-em[:, None])*(next_u-eu[:, None]), axis=1)
    linear = np.full(len(P), p.storage_linear, dtype=float)
    quadratic = p.storage_quadratic*I
    lhs = P + linear + quadratic - a*np.mean(M*next_p, axis=1)
    rhs = d*U + a*(1-d)*np.mean(M*next_u, axis=1)
    r = dict(spot=P, inventory=I, U=U, mean_m=em, mean_spot=ep, mean_U=eu,
             cov_spot=cp, cov_U=cu, price_decline=P-ep, loss=(1-a)*ep,
             discount=a*(1-em)*ep, price_risk=-a*cp,
             marginal_linear=linear, marginal_quadratic=quadratic,
             spending_linear=linear*I, spending_quadratic=.5*quadratic*I,
             current_service=d*U, next_service_mean=a*(1-d)*em*eu,
             service_risk=a*(1-d)*cu, next_service=rhs-d*U,
             carrying_cost=lhs, service_value=rhs, residual=lhs-rhs)
    r['identity'] = np.maximum(abs(lhs-sum(r[k] for k in LEFT)), abs(rhs-sum(r[k] for k in RIGHT)))
    return r


def archived(source):
    tape = forks.core.draw()
    old = {}
    with (source/'observations.csv').open(encoding='utf-8-sig', newline='') as f:
        for r in csv.DictReader(f):
            if r['tag'] != PLAN['group']:
                continue
            k = int(r['path']), int(r['t'])
            require(k not in old and 0 <= k[0] < 32 and 0 <= k[1] < 69
                    and int(r['sign']) == tape[k], 'Fresh history')
            ok, _ = bal.raw_checks(r)
            u = {key: float(r[key]) for key in ('spot', 'U', 'inv', 'q', 'c', 'forward')}
            if 34 <= k[1] <= 61:
                raw = json.loads(r['raw'])
                require(not r['error'] and raw['stock_interior'] == float(r['inventory']),
                        'Archived E24 unavailable')
                u.update(residual=raw['stock_interior'], bond=raw['E35.bond_euler_WID[1]'],
                         comp=raw['E24.inventory.complementarity'],
                         dual=raw['E24.inventory.dual_violation'])
            old[k] = dict(u, state=np.array(json.loads(r['state'])), ok=ok)
    require(len(old) == 32*69, 'No dropped histories')
    return old, tape


def evaluate(m, f, x):
    n, a = len(x), m.p.inventory_survival
    z = f(x)
    y = m.successors(x, z)
    require(y.shape == (n, 16, m.ns), 'Successor count')
    flat = y.reshape(-1, m.ns)
    b = f(flat)
    u, now, check = service(m, x, z)
    u1, later, check1 = service(m, flat, b)
    owner = PLAN['owner']
    c0 = z['consumption'][:, owner, None]
    c1 = b['consumption'][:, owner].reshape(n, 16)
    require(np.min(c0) > 0 and np.min(c1) > 0, 'Producer consumption')
    M = m.p.beta*(c1/c0)**(-m.p.gamma[owner])
    p1, u1 = b['spot'].reshape(n, 16), u1.reshape(n, 16)
    values = terms(m.p, m.share, z['spot'], z['inv'], u, M, p1, u1)
    # Direct E24 form with combined future payoff, independent of the additive split.
    raw = z['spot']-m.share*u+m.p.storage_linear+m.p.storage_quadratic*z['inv']
    raw -= a*np.sum(m.prob*M*(p1+(1-m.share)*u1), axis=1)
    def minimum(current, future):
        return np.minimum(current, future.reshape(n, 16).min(1))
    values.update(stock_floor=minimum(z['inv'], b['inv']), urgent_floor=minimum(now, later),
                  U_error=np.maximum(check, check1.reshape(n, 16).max(1)),
                  settlement=-minimum(-z['settlement_error'], -b['settlement_error']),
                  raw_gap=abs(raw-values['residual']), bond=z['bond_price']-values['mean_m'],
                  storage_gap=abs(z['storage']-values['spending_linear']-values['spending_quadratic']))
    require(np.isfinite(list(values.values())).all(), 'Nonfinite E24 input or output')
    return z, y, b, values, M, p1, u1


def accepted(r):
    return (r['source_ok'] and r['stock_floor'] > 0 and r['urgent_floor'] > 0
            and r['settlement'] <= PLAN['settle'] and abs(r['residual']) <= PLAN['limit']
            and abs(r['bond']) <= PLAN['limit']
            and max(r[k] for k in ('identity', 'U_error', 'raw_gap', 'bridge',
                                    'storage_gap', 'archived_gap')) <= PLAN['identity'])


def summary(data):
    fields = [k for k in data[0] if k not in ('path', 't', 'source_ok', 'accepted')]
    def stats(v):
        return dict(low=min(v), mean=float(np.mean(v)), high=max(v))
    moments = {k: stats([r[k] for r in data]) for k in fields}
    return dict(n=len(data), branches=16*len(data), failed=sum(not r['accepted'] for r in data),
                source_failed=sum(not r['source_ok'] for r in data),
                peak=max(abs(r['residual']) for r in data), moments=moments)


def run(base, e, out, name):
    private_directory(out)
    sig = fingerprints(FILES)
    _, _, source = bal.inputs(base, e, name)
    old, tape = archived(e/bal.SOURCES[name])
    path, m, f, _ = forks.open_model(base, e, name)
    require(m.interior and digest(path) == source['weights'], 'Interior policy')
    ids = [(i, t) for i in range(32) for t in range(34, 62)]
    data, children = [], []
    for start in range(0, len(ids), PLAN['batch']):
        keys = ids[start:start+PLAN['batch']]
        x = np.array([old[k]['state'] for k in keys])
        z, y, b, v, M, p1, u1 = evaluate(m, f, x)
        for l, (i, t) in enumerate(keys):
            prev, nxt = old[i, t], old[i, t+1]
            j = int(tape[i, t+1])
            bridge = float(max(abs(y[l, j]-nxt['state'])))
            for k in ('spot', 'U', 'inv', 'q', 'c', 'forward'):
                bridge = max(bridge, abs(float(z[k][l])-prev[k]), abs(float(b[k][16*l+j])-nxt[k]))
            r = dict(path=i, t=t, source_ok=prev['ok'], bridge=bridge,
                     **{k: float(a[l]) for k, a in v.items()})
            gap = r['residual']
            r['archived_gap'] = max(abs(gap-prev['residual']), abs(gap*r['inventory']-prev['comp']),
                                    abs(min(0., gap)-prev['dual']), abs(r['bond']-prev['bond']))
            r['accepted'] = accepted(r)
            data.append(r)
            children.extend(dict(path=i, t=t, sign=h, selected=h == j, M=M[l, h],
                                 next_spot=p1[l, h], next_U=u1[l, h], next_inv=b['inv'][16*l+h])
                            for h in range(16))
        if len(data) % 128 == 0:
            print(name, len(data), sum(not r['accepted'] for r in data), flush=True)
    require(digest(path) == source['weights'], 'Policy changed')
    params = dict(survival=m.p.inventory_survival, share=m.share, linear=m.p.storage_linear,
                  quadratic=m.p.storage_quadratic, coefficient=m.u)
    v = dict(sha256_lf=sig, plan=PLAN, model=name, source=source, params=params, **summary(data))
    check_hashes(v, FILES)
    print(name, v['peak'], v['moments']['carrying_cost'], v['moments']['service_value'], flush=True)
    return finish(out, v, {'carry.csv': data, 'children.csv': children})


def validate(v):
    check_hashes(v, FILES)
    require(v['plan'] == PLAN and list(v['cases']) == PLAN['models'], 'Scope')
    for r in v['cases'].values():
        require(r['n'] == 896 and r['branches'] == 14336
                and 0 <= r['source_failed'] <= r['failed'] <= 896, 'Coverage')
        s = r['moments']
        require(all(np.isfinite(list(u.values())).all() and u['low']-1e-14 <= u['mean']
                    <= u['high']+1e-14 for u in s.values()), 'Moment bounds')
        avg = {k: u['mean'] for k, u in s.items()}
        d, a = r['params']['share'], r['params']['survival']
        for k, target in [('carrying_cost', sum(avg[k] for k in LEFT)),
                          ('service_value', sum(avg[k] for k in RIGHT)),
                          ('residual', avg['carrying_cost']-avg['service_value']),
                          ('current_service', d*avg['U']),
                          ('next_service', avg['next_service_mean']+avg['service_risk']),
                          ('loss', (1-a)*avg['mean_spot']),
                          ('price_decline', avg['spot']-avg['mean_spot']),
                          ('price_risk', -a*avg['cov_spot']),
                          ('service_risk', a*(1-d)*avg['cov_U']),
                          ('marginal_linear', r['params']['linear']),
                          ('marginal_quadratic', r['params']['quadratic']*avg['inventory'])]:
            require(abs(avg[k]-target) <= PLAN['identity'], 'Carry decomposition')
        require(r['peak'] == max(abs(s['residual'][k]) for k in ('low', 'high')), 'Peak')
        if r['failed'] == 0:
            require(accepted({k: max(abs(u['low']), abs(u['high'])) for k, u in s.items()}
                             | dict(source_ok=True, stock_floor=s['stock_floor']['low'],
                                    urgent_floor=s['urgent_floor']['low'])), 'False pass')
    return v


def merge(base, e, out, parts):
    private_directory(out)
    sig, cases, table = fingerprints(FILES), {}, []
    for name, folder in zip(PLAN['models'], parts, strict=True):
        rec = read(folder/'audit.json')
        check_hashes(rec, FILES)
        _, _, source = bal.inputs(base, e, name)
        require(rec['plan'] == PLAN and rec['source'] == source and rec['model'] == name,
                'Archive identity')
        raw = rows(folder/'carry.csv', rec['local_sha256']['carry.csv'])
        branches = rows(folder/'children.csv', rec['local_sha256']['children.csv'])
        tape = forks.core.draw()
        require(len(raw) == 896 and len(branches) == 14336, 'Complete files')
        data = []
        for j, row in enumerate(raw):
            i, t = j//28, j%28+34
            require((int(row['path']), int(row['t'])) == (i, t), 'Row ID')
            r = {k: (v == 'True' if k in ('source_ok', 'accepted') else float(v))
                 for k, v in row.items()}
            require(accepted(r) == r['accepted'], 'Archived gate')
            data.append(r)
            kids = branches[j*16:(j+1)*16]
            for sign, child in enumerate(kids):
                require([int(child[k]) for k in ('path', 't', 'sign')] == [i, t, sign]
                        and child['selected'] == str(sign == tape[i, t+1]), 'Child ID')
            for key, column in [('mean_m', 'M'), ('mean_spot', 'next_spot'), ('mean_U', 'next_U')]:
                close(r[key], float(np.mean([float(c[column]) for c in kids])), 1e-13)
        stats = summary(data)
        require(all(rec[k] == x for k, x in stats.items()), 'Summary recount')
        cases[name] = dict(**stats, params=rec['params'], source=source, archive=digest(folder/'audit.json'))
        table.extend(dict(model=name, quantity=k, **u) for k, u in stats['moments'].items())
    v = validate(dict(sha256_lf=sig, plan=PLAN, cases=cases))
    return finish(out, v, {'components.csv': table})


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ('base', 'e', 'out'):
        cli.add_argument('--'+k, type=Path, required=True)
    action = cli.add_mutually_exclusive_group(required=True)
    action.add_argument('--name', choices=PLAN['models'])
    action.add_argument('--parts', type=Path, nargs=3, metavar=('R26', 'O114', 'R116'))
    cli.add_argument('--publish', action='store_true')
    a = cli.parse_args()
    if a.name:
        require(not a.publish, 'Only publish the three-policy comparison')
        run(a.base, a.e, a.out, a.name)
    else:
        result = merge(a.base, a.e, a.out, a.parts)
        if a.publish:
            write_json(OUT, validate(result))
