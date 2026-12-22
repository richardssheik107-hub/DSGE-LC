"""Ex ante O114 inventory-cost contrasts. Exact second moments of *linearized*
changes, not a nonlinear support or goodness-of-fit test. No parameter search.
"""
import argparse
from pathlib import Path

import numpy as np

from . import line_aligned as la, stock_comovement as sc, stock_adjust as sa
from .record import (VERIFY, check_hashes, close, digest, fingerprints, finish,
                     private_directory, read, require, rows, write_json)

sr = sa.sr
PLAN = dict(factors=list(sa.FACTORS), policy='O114', main=sa.MAIN, horizon=69, kernel=16,
            windows=dict(routes=[37, 63], weekly=[43, 68], monthly=[53, 68], renamed=[62, 68]),
            values=['p', 'q', 's', 'i', 'held'], steps=[1e-3, 1e-4],
            note='Fixed shock amplitudes. Ratios of expected demeaned sums over adjacent changes. '
                 's = i + held in log-linear contributions. No strict support or empirical fit claim.')
FILES = list(dict.fromkeys([*sa.FILES, *sc.FILES, sc.OUT, *la.FILES, la.OUT, Path(__file__).resolve()]))
OUT = VERIFY/'lc_evidence_stock_adjust_linear_20261222.json'


def linear(factor):
    m = sa.Adjustment(factor)
    result = sa.jets.op.b.op.re.select_portfolio(m)
    s = result['solution']
    q = sr.news.queue(m, sa.jets.CASE)
    ext = sr.rev.augment(m, q, s, sa.jets.CASE)
    eig = np.linalg.eigvals(s['transition'])
    def raw(step):
        return sr.original_raw(m, q, s, ext, sa.jets.CASE, step)
    errors = [float(abs((raw(h) - raw(-h))/(2*h)).max()) for h in PLAN['steps']]
    at_target = abs(raw(1.))
    quality = dict(steady=float(m.stationary_check(s)), slopes=errors,
                   radius=float(max(abs(eig))), neutral=int(sum(abs(eig - 1) < 2e-7)),
                   margin=float(result['zero_risk_anchor_collateral_slack']),
                   variance=float(result['pricing']['conditional_spot_variance']),
                   hedge=float(result['portfolio_scaled_residual']),
                   equation=float(s['linear_equation_max_residual']),
                   qz=float(sr.lead.schur(ext)), direct=float(ext['check']),
                   nonlinear_peak=float(at_target.max()),
                   nonlinear_failures=int(sum(at_target.max(1) > 1e-8)))
    # First derivatives alone do not certify high-order residuals.
    verify(quality)
    state = np.eye(m.ns, 4) * (np.array(m.p.shock_scales)/m.scale[:4])
    total = m.c0.inventory + m.e*m.c0.commitment/m.loss
    impulse = []
    for _ in range(PLAN['horizon']):
        z = s['policy'] @ state
        free = m.positive_anchor[17] * z[17]
        locked = m.e/m.loss * ((1-m.late)*m.c0.commitment*z[2] + m.late*m.scale[5]*state[5])
        impulse.append([z[4], z[0], (free+locked)/total, free/total, locked/total])
        state = s['transition'] @ state
    ir = np.array(impulse)
    require(abs(ir[:, :, 3]).max() < 1e-12, 'Unexpected collateral sensitivity')
    return ir, dict(factor=factor, cost=m.kI, tests=quality, total=float(total),
                    linear_floor=float(m.c0.inventory - np.sum(abs(ir[:, 3]))*total))


def verify(test):
    require(test['radius'] < 1.00002 and test['neutral'] == 3 and
            min(test['margin'], test['variance']) > 0 and test['hedge'] < 1e-7 and
            max(test['steady'], test['equation'], test['qz'], test['direct'], *test['slopes']) < 1e-8,
            'Linear equilibrium or raw derivative')


def matrix(ir, first, last):
    """For each change, exposure to the complete dated impulse vector."""
    lag = np.arange(first, last+1)[:, None] - np.arange(len(ir))
    def expose(k):
        return np.where((k >= 0)[:, :, None, None], ir[k], 0.)
    return expose(lag) - expose(lag-1)


def score(cov):
    p, q, s = np.sqrt(cov.diagonal())[:3]
    require(min(p, q, s) > 0 and np.isfinite(cov).all(), 'Zero variance')
    return dict(pq=float(cov[0, 1]/p/q), ps=float(cov[0, 2]/p/s), qs=float(cov[1, 2]/q/s),
                sd_p=float(p), sd_q=float(q), sd_s=float(s), sd_ratio=float(s/q))


def contrast(ir, first, last):
    u = matrix(ir, first, last)
    a = u - u.mean(0)
    cov = np.einsum('tdik,tdjk->ij', a, a)/(last-first)
    v = score(cov)
    v['abs_p_bound'] = float(abs(u[:, :, 0]).sum((1, 2)).max())
    den = (last-first)*v['sd_p']*v['sd_s']
    v['stock_parts'] = [float(cov[0, j]/v['sd_p']/v['sd_s']) for j in (3, 4)]
    v['shock_parts'] = [float((a[:, :, 0, i]*a[:, :, 2, i]).sum()/den) for i in range(4)]
    for k in ['stock_parts', 'shock_parts']:
        close(sum(v[k]), v['ps'], 1e-11)
    return v


ALIASES = dict(weekly_last='weekly', weekly_nearest='weekly', monthly='monthly',
               renamed='renamed', common_last='monthly', common_nearest='monthly')


def measurements(base, e):
    src = la.inputs(base, e/'产能口径/正式核验')
    box, detail = la.ledger(src, *la.PLAN['main'])
    target = la.market(box, *src[-2:])
    ref = next(r for r in read(la.OUT)['scenarios'] if [r['px'], r['pt']] == la.PLAN['main'])
    for key in ('now_Q', 'Q_sd', 'P'):
        for a, b in zip(target[key], ref['target'][key], strict=True):
            close(a, b, 1e-11)
    p = src[-2]
    q = np.diff(np.log([r['center'] for r in detail]))
    require(len(p) == len(q) == 27, 'Route dates')
    actual = dict(routes=[dict(pq=float(np.corrcoef(p, q)[0, 1]), sd_p=float(p.std(ddof=1)),
                               sd_q=float(q.std(ddof=1)), peak=float(abs(p).max()))])
    bridge = sc.validate(read(sc.OUT))
    table = rows(e/'价量库存同期/changes.csv', bridge['local_sha256']['changes.csv'])
    for panel, label in ALIASES.items():
        result = []
        for i, ref in enumerate(bridge['results'][panel]['observed']):
            changes = [r for r in table if r['panel'] == panel and int(r['rule']) == i]
            first, last = PLAN['windows'][label]
            span = la.months('2020-01', '2025-09')
            require([r['month'] for r in changes] == span[first:last+1], 'Common dates')
            data = np.array([[float(r[k]) for r in changes] for k in ('price', 'output', 'stock')])
            record = score(np.cov(data))
            for k in ('pq', 'ps', 'qs', 'sd_ratio'):
                close(record[k], ref[k], 1e-11)
            result.append(dict(record, peak=float(abs(data[0]).max())))
        actual[panel] = result
    return actual


def validate(v):
    check_hashes(v, FILES)
    require(v['plan'] == PLAN and [r['factor'] for r in v['cases']] == PLAN['factors'] and
            list(v['observed']) == ['routes', *ALIASES], 'Design')
    require(v['baseline_error'] < 1e-10, 'O114 mismatch')
    require(set(v['local_sha256']) == {'impulses.csv'}, 'Missing loadings')
    targets = read(sc.OUT)['results']
    for panel in ALIASES:
        for ref, tested in zip(targets[panel]['observed'], v['observed'][panel], strict=True):
            for key in ('pq', 'ps', 'qs', 'sd_ratio'):
                close(ref[key], tested[key], 1e-11)
    for row in v['cases']:
        verify(row['tests'])
        require(list(row['windows']) == list(PLAN['windows']), 'Sample changes')
        for r in row['windows'].values():
            require(max(abs(r[k]) for k in ('pq', 'ps', 'qs')) <= 1. and
                    0 < r['sd_p'] <= r['abs_p_bound'] and min(r['sd_q'], r['sd_s']) > 0,
                    'Invalid scale or correlation')
            for k in ('stock_parts', 'shock_parts'):
                close(sum(r[k]), r['ps'], 1e-11)
            close(r['sd_s']/r['sd_q'], r['sd_ratio'])
    return v


def run(base, e, out):
    private_directory(out)
    actual = measurements(base, e)
    data, cases = [], []
    for factor in PLAN['factors']:
        impulse, r = linear(factor)
        if factor == 0.:
            old = np.load(e/'建设安排/load114.npy', allow_pickle=False)
            require(read(sr.OUT)['cases'][114]['case'] == sa.jets.CASE, 'O114 design')
            baseline = float(abs(old[:, :2] - impulse[:, :2]).max())
            require(baseline < 1e-10, 'Baseline loading check')
        r['windows'] = {k: contrast(impulse, *window) for k, window in PLAN['windows'].items()}
        cases.append(r)
        data.extend(dict(factor=factor, horizon=t, shock=i,
                         **dict(zip(PLAN['values'], u.tolist(), strict=True)))
                    for t, block in enumerate(impulse) for i, u in enumerate(block.T))
        print(factor, r['windows']['monthly']['ps'], r['windows']['routes']['sd_p'], flush=True)
    v = dict(plan=PLAN, sha256_lf=fingerprints(FILES), observed=actual, cases=cases,
             baseline_error=baseline, baseline_sha256=digest(e/'建设安排/load114.npy'))
    return validate(finish(out, v, {'impulses.csv': data}))


if __name__ == '__main__':
    cli = argparse.ArgumentParser()
    for key in ('base', 'e', 'out'):
        cli.add_argument('--'+key, type=Path, required=True)
    cli.add_argument('--publish', action='store_true')
    args = cli.parse_args()
    result = run(args.base, args.e, args.out)
    if args.publish:
        write_json(OUT, result)
