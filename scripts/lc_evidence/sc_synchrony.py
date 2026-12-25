"""#312. Signed accounting of route co-movement on the four frozen long tapes.

No inference about interventions or firm shares. No dropped failed nodes.
"""
import argparse
from calendar import monthrange
from pathlib import Path

import numpy as np

from . import sc_market as market, sc_mix as mix, sc_solution as solution
from .record import (ROOT, VERIFY, check_hashes, fingerprints, finish, mapped, months,
                     private_directory, read, require, write_json)

t = market.t
prior = solution.sr
REF = ROOT/'references/lc_evidence_sc_synchrony_20261225.json'
OUT = VERIFY/REF.name
PLAN = read(REF)
FILES = [Path(__file__).resolve(), REF, prior.OUT, solution.OUT, market.OUT, mix.DOC,
         Path(mix.__file__).resolve()]
ROUTES, CASES, STARTS = PLAN['routes'], PLAN['cases'], PLAN['starts']
GROUP = PLAN['groups']


def parents():
    """Require the three full upstream certificates, never an unfinished rolling archive."""
    a = prior.validate(read(prior.OUT))
    b = solution.validate(read(solution.OUT))
    c = market.validate(read(market.OUT))
    require(CASES == [['expanded', 'separate'], *[['supply', k] for k in solution.rule.ss.CASES]]
            and PLAN['design'] == 'long' and STARTS == t.mc.PLAN['starts']['long']
            and PLAN['levels'] == 22 and [*GROUP] == mix.PLAN['groups'], 'History design')
    columns = ['equipment', 'common_activity', 'route_activity_gap', 'common_net_mc',
               'arrival_pressure', 'toll_flow']
    require(PLAN['columns'] == columns and PLAN['rearranged'] == columns[:4]+['buffer_flow_change', 'toll_flow'],
            'Contribution order')
    inputs = {}
    for group, label in CASES:
        rec = a if group == 'expanded' else b
        item, = [r for r in rec['paths'] if r['design'] == 'long' and r['label'] == label]
        source, = {r['source'] for r in c['results'] if r['group'] == group and r['label'] == label}
        inputs[label] = dict(archive=item['archive'], policy=item['policy'], correction=item['correction'],
                             failures=item['failures'], points=item['points'], source=source)
    return inputs


def centered(x):
    return x-x.mean(axis=1, keepdims=True)


def delta(x):
    return np.diff(x, axis=1)


def mid(x):
    return .5*(x[:, 1:]+x[:, :-1])


def growth(x):
    require(x.min() > 0, 'Positive quantity')
    return delta(np.log(x))


def check(a, b, eps=1.e-12):
    err = float(np.max(abs(a-b)))
    require(err <= eps, ('Identity error', err))
    return err


def parts(m, z):
    """Rebuild physical accounts and two equivalent midpoint decompositions of quantities."""
    state = z['state']
    K = (state[:, :, 6]+state[:, :, 9:11]@m.p.ramp_weights)[:, :, None]

    def arr(x, d=3):
        return np.stack([z[x+'_'+r] for r in ROUTES[:d]], axis=2)

    a, r, q, own, T = [arr(k) for k in ['a', 'rate', 'q', 'own', 'toll']]
    rho, buy, use, start, end = [arr(k, 2) for k in ['pressure', 'arrivals', 'use', 'opening', 'reserve']]
    p = np.concatenate([rho, np.zeros_like(rho[:, :, :1])], axis=2)
    total = T.sum(axis=2, keepdims=True)
    fresh = (1-m.late)*z['c']+m.late*state[:, :, 5]
    due = state[:, :, 19]
    activity = a/K
    base = activity@m.shares[:, None]
    f = m.shares-m.ded*m.mix
    sl = m.slopes
    rush = m.kR*np.array([getattr(m, 'ore', 1.), 1.])
    F = m.feed0
    require(np.all(m.expo == 1.) and min(own.min(), T.min(), a.min(), K.min()) > 0,
            'Common cost exposure and interior')
    err = {}
    err['route_output'] = check(q, own+T)
    err['primary'] = check(q.sum(2), z['q'])
    err['own_rate'] = check(own, a*f*r)
    err['toll_mix'] = check(T, total*m.mix)
    err['toll_commitments'] = check(total[:, :, 0], m.tau*((1-m.e)*due+m.e/m.loss*fresh))
    err['next_due'] = check(due[:, 1:], fresh[:, :-1])
    err['next_hours'] = check(a[:, :-1], state[:, 1:, 20:23])
    err['start'] = check(start, state[:, :, 25:27])
    err['end'] = check(end[:, :-1], start[:, 1:])
    err['input_balance'] = check(end-start, buy-use)
    err['input_use'] = check(use*F, own[:, :, :2])
    err['arrival_foc'] = check(rho, (buy-1)*rush)
    # U is net of the common cost shock. Brine has no ore charge.
    weights = f*a/sl
    U = (z['q'][:, :, None]-total-m.r0*(f*a).sum(2, keepdims=True)
         +(weights*p).sum(2, keepdims=True))/weights.sum(2, keepdims=True)
    err['common_net_mc'] = check(U, sl*(r-m.r0)+p)
    err['recover_299'] = check(t.recover(m, z)[0], q[:, :-1])
    err['feed_denominator'] = check(F, f[:2]*m.c0.q)
    u = np.r_[rush, 0.]
    net_flow = np.concatenate([end-start, np.zeros_like(end[:, :, :1])], axis=2)
    err['level_rate'] = check((sl+u*a/m.c0.q)*(r-m.r0), U-u*((a-m.A)/m.A+net_flow))
    # Split the activity change first into equipment, common load and route departure.
    coeff = mid(r)*f
    alpha = mid(a)*f/sl
    common = [coeff*mid(activity)*delta(K), coeff*mid(K)*delta(base),
              coeff*mid(K)*delta(activity-base), alpha*delta(U)]
    toll = delta(total)*m.mix
    direct = np.stack([*common, -alpha*delta(p), toll], axis=-1)
    err['direct'] = check(direct.sum(3), delta(q))
    # Move own-use feedback to the left. The buffer flow remains endogenous.
    loading = 1/(1+alpha*np.r_[rush/F, 0.])
    buffer = -alpha*u*delta(net_flow)
    rearranged = np.stack([*(v*loading for v in common), buffer*loading, toll], axis=-1)
    err['feedback'] = check(rearranged.sum(3), delta(q))
    return dict(q=q, own=own, T=T, a=a*f, passed=z['passed'], direct=direct,
                rearranged=rearranged, loading=loading, rate_slope=loading/sl), max(err.values())


def transform(q, pieces):
    d = delta(q)
    factor = np.divide(np.log1p(d/q[:, :-1]), d, out=1./q[:, :-1], where=d != 0)
    result = factor[:, :, None]*pieces
    check(result.sum(2), growth(q))
    return result


def secant(T, own):
    """Secant weight in log(1+T/O), including its limit at a constant toll share."""
    shift = growth(T)-growth(own)
    w = (T/(T+own))[:, :-1]
    factor = np.divide(np.log1p(w*np.expm1(shift)), shift, out=w.copy(), where=shift != 0)
    require(factor.min() > 0 and factor.max() < 1, 'Interior toll weight')
    check(growth(T+own), growth(own)+factor*shift)
    return factor


def corr(x, y):
    a, b = centered(x), centered(y)
    return float(np.sum(a*b)/np.sqrt(np.sum(a*a)*np.sum(b*b)))


def length(x):
    return np.sqrt(np.sum(centered(x)**2))


def stats(a, b, y):
    spread = length(a-b)
    scale = length(y)
    require(min(length(a), length(b), spread, scale) > 0, 'Positive dispersion')
    scale_mismatch = (length(a)-length(b))**2/spread**2
    cross = 2*length(a)*length(b)*(1-corr(a, b))/spread**2
    check(scale_mismatch+cross, 1., 1.e-10)
    return dict(corr=corr(a, b), opposite=float((a*b < 0).mean()), relative=float(spread/scale),
                amplitude=float(scale_mismatch), imperfect=float(np.sqrt(cross)*spread/scale))


def envelope(records):
    return {name: [min(r[name] for r in records), max(r[name] for r in records)] for name in records[0]}


def historical(day):
    """Reuse the three physical production series. Reconcile every dispersion with the 299 grids."""
    base = day.parent
    dates = months('2024-05', '2026-02')
    first = mapped(t.rs.os.costs.panel(base), 'month')[dates[0]]
    timeline, _, _, matrix, _ = t.rs.os.load(base, base/'改期与市场_20261225')
    require(dates == t.rm.PLAN['months'] == months(*mix.PLAN['dates'])
            and timeline[:20] == dates[2:] and ROUTES == t.rs.PLAN['routes'], 'Original calendar')
    q = np.vstack([[float(first[k+'_t']) for k in ROUTES], matrix[:21, :3]])
    days = np.array([monthrange(*map(int, m.split('-')))[1] for m in dates])
    records = {}
    unit = market.COLS.index('sd_q')
    with np.load(day/'市场窗口A/expanded/separate/windows.npz', allow_pickle=False) as grids:
        for mode, length_days in [('monthly', np.ones(22)), ('daily', days)]:
            for kind, indices in GROUP.items():
                cases = []
                for idx, drop in enumerate(range(-1, 22)):
                    mask = [k for k in range(21) if drop not in (k, k+1)]
                    a, b, y = [np.diff(np.log(v/length_days))[None, mask]
                               for v in (q[:, 0], q[:, indices].sum(1), q.sum(1))]
                    if kind == 'other':
                        for col, v in [('primary', y), ('sc', a)]:
                            check(grids[col+'_'+mode][:, idx, unit], v.std(ddof=1))
                    cases.append(stats(a, b, y))
                records[kind+'_'+mode] = dict(main=cases[0], bounds=envelope(cases))
    return records


def contributions(x, y, a, b):
    """Symmetric covariance allocation and signed spread-variance allocation."""
    check(x.sum(2), a)
    check(y.sum(2), b)
    sx, sy = centered(x), centered(y)
    ca, cb = centered(a), centered(b)
    cd = ca-cb
    cov = (sx*cb[:, :, None]+sy*ca[:, :, None]).sum((0, 1))/(2*length(a)*length(b))
    share = ((sx-sy)*cd[:, :, None]).sum((0, 1))/(cd*cd).sum()
    check(cov.sum(), corr(a, b))
    check(share.sum(), 1.)
    return dict(corr=cov.tolist(), spread_variance=share.tolist())


def sample(data, windowed):
    def get(k):
        if windowed:
            n = PLAN['levels']-int(k in ('direct', 'rearranged', 'loading', 'rate_slope'))
            return np.concatenate([data[k][:, t:t+n] for t in STARTS])
        return data[k][:, PLAN['warmup']:]
    return {k: get(k) for k in data}


def analyze(v, ids):
    def group(indices):
        def sums(k):
            return v[k][:, :, indices].sum(axis=2)
        q, o, T, a = [sums(k) for k in ('q', 'own', 'T', 'a')]
        return dict(g=growth(q), own=growth(o), A=growth(a), R=growth(o/a), toll=growth(T),
                    direct=transform(q, sums('direct')), rearranged=transform(q, sums('rearranged')),
                    w=secant(T, o), share=T/q)
    A, B = group([0]), group(ids)
    y = growth(v['q'].sum(2))
    s, u, go, gu = A['g'], B['g'], A['own'], B['own']
    check(A['toll'], B['toll'])
    check(go, A['A']+A['R'])
    check(gu, B['A']+B['R'])
    w, z = A['w'], B['w']
    shrink = (1.-(w+z)/2)*(go-gu)
    gap = (w-z)*(A['toll']-(go+gu)/2)
    check(s-u, shrink+gap)
    split = [float(np.sum(centered(x)*centered(s-u))/length(s-u)**2) for x in (shrink, gap)]
    check(sum(split), 1.)
    return dict(gross=stats(s, u, y), own=stats(go, gu, y), hours=stats(A['A'], B['A'], y),
                rate=stats(A['R'], B['R'], y), toll_median=[float(np.median(c['share'])) for c in (A, B)],
                toll_spread=split, direct=contributions(A['direct'], B['direct'], s, u),
                rearranged=contributions(A['rearranged'], B['rearranged'], s, u),
                own_split=contributions(np.stack([A['A'], A['R']], 2), np.stack([B['A'], B['R']], 2), go, gu))


def summary(v):
    flags = v['passed']
    c = v['rate_slope']
    return dict(blocks=len(flags), bad_blocks=int((~flags.all(1)).sum()), failures=int((~flags).sum()),
                changes=int(len(flags)*(flags.shape[1]-1)),
                loading=np.median(v['loading'], axis=(0, 1)).tolist(),
                rate_coefficient_ratio=float(np.median(c[:, :, 0]/c[:, :, 1])),
                groups={k: analyze(v, ids) for k, ids in GROUP.items()})


def verify_inputs(folder, label, group, expected, h, z, m):
    metadata, file = market.verify(folder, group, label)
    source = metadata['inputs']['long']
    require(metadata['sha'] == expected['source'] and set(source) == set(expected)-{'source'}
            and all(h[k] == value == expected[k] for k, value in source.items()), 'Source')
    with np.load(file, allow_pickle=False) as f:
        flags = f['flags']
    metrics, bad = mix.windows(z, m, STARTS)
    require(flags.shape == (352,) and np.array_equal(flags[-len(bad):], bad), '299 window order')
    return metrics, bad


def validate(j):
    check_hashes(j, FILES)
    inputs = parents()
    require(j['plan'] == PLAN and j['inputs'] == inputs and list(j['cases']) == list(inputs), 'All inputs')
    require(set(j['history']) == {k+'_'+u for k in GROUP for u in ('monthly', 'daily')}, 'Historical panel')
    for row in j['history'].values():
        for key, x in row['main'].items():
            require(row['bounds'][key][0] <= x <= row['bounds'][key][1], 'Original observation')
    for label, r in j['cases'].items():
        require(r['ledger_max'] < 1.e-12 and r['all_failures'] == inputs[label]['failures'], 'Accounting')
        for key, n, size in [('windows', 288, 6048), ('post', 32, 7008)]:
            x = r[key]
            require(x['blocks'] == n and x['changes'] == size and
                    0 <= x['bad_blocks'] <= x['failures'] <= r['all_failures'], 'Path count')
            for kind in GROUP:
                item = x['groups'][kind]
                for branch in ('direct', 'rearranged', 'own_split'):
                    check(sum(item[branch]['corr']), item['own' if branch == 'own_split' else 'gross']['corr'])
                    check(sum(item[branch]['spread_variance']), 1.)
                check(sum(item['toll_spread']), 1.)
    return j


def run(day, out):
    inputs = parents()
    cases, detail = {}, []
    tape = None
    constants = None
    for group, label in CASES:
        h, z, m = t.frozen(None, day/'整程A', day/'重解A', group, label, 'long')
        require(z['passed'].shape == (PLAN['paths'], PLAN['periods']), 'Archive dimensions')
        current = dict(installed=m.shares.tolist(), toll=m.mix.tolist(), reserved=m.ded,
                       own=m.other.tolist(), steady_output=m.c0.q, steady_activity=m.A,
                       exposure=m.expo.tolist(), shocks=list(m.p.shock_names))
        if tape is None:
            tape = z['sign'].copy()
            constants = current
        require(constants == current, 'Changed common technology')
        np.testing.assert_array_equal(tape, z['sign'])
        metrics, bad = verify_inputs(day/'市场窗口A', label, group, inputs[label], h, z, m)
        d, err = parts(m, z)
        v = sample(d, True)
        y = growth(v['q'].sum(2))
        bounds = {}
        for kind, ids in GROUP.items():
            a, b = growth(v['q'][:, :, 0]), growth(v['q'][:, :, ids].sum(2))
            entries = [stats(a[i:i+1], b[i:i+1], y[i:i+1]) for i in range(len(y))]
            bounds[kind] = envelope(entries)
            for col, name in enumerate(['relative', 'corr', 'opposite']):
                check(np.array([r[name] for r in entries]), metrics[kind][:, col])
            for i, item in enumerate(entries):
                detail.append(dict(label=label, comparison=kind, path=i % len(tape),
                                   start=STARTS[i//len(tape)], failed=int(bad[i]), **item))
        cases[label] = dict(ledger_max=err, all_failures=int((~z['passed']).sum()),
                            lines=m.slopes.tolist(), rush=[getattr(m, 'ore', 1.)*m.kR, m.kR],
                            bounds=bounds, windows=summary(v), post=summary(sample(d, False)))
        del z, d, v
    j = dict(plan=PLAN, inputs=inputs, sha256_lf=fingerprints(FILES), constants=constants,
             cases=cases, history=historical(day))
    return finish(private_directory(out), validate(j), {'windows.csv': detail})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--day', required=True, type=Path)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--publish', action='store_true')
    args = parser.parse_args()
    cert = run(args.day, args.out)
    if args.publish:
        write_json(OUT, cert)
    else:
        require(cert == read(OUT), 'Different certificate')
    print([(k, v['all_failures'], v['windows']['failures']) for k, v in cert['cases'].items()])
