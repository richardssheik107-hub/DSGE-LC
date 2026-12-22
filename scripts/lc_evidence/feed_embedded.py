"""How far can one-month physical price locks replace exchange positions?

Same terminal P, same F, simultaneous settlement, no credit or funding spread.
The contracts rearrange transfers without changing the total risk allocation.
All weights, lock sizes and positions below are local bounds, not estimates.
"""
import argparse
from pathlib import Path

import numpy as np

from . import feed_frontier as ff
from .record import (VERIFY, check_hashes, close, fingerprints, finish, private_directory,
                     read, require, write_json)

OUT = VERIFY / 'lc_evidence_feed_embedded_20261223.json'
FILES = [*ff.FILES, ff.OUT, Path(__file__).resolve()]
TOL = ff.PLAN['tol']
PLAN = dict(scope="One period; fixed base only, no lock on fees. No double counting.",
            target='routes', news='all', windows=ff.qa.PERIODS,
            caps=['none', 'own', 'fresh', 'due', 'output', 'unlimited'],
            need=['max', 'median', 'min'], tol=TOL,
            limitation="Due, output and unlimited are relaxations, not eligible trade quantities.")


def anchor(key):
    """Read physical eligibility from the next delivery, not the current batch or stored stock."""
    m = ff.fr.fa.Materials(*ff.fr.CASES[key])
    x = m.center[None].copy()
    x[:, m.hslice] = 0.
    z = m.recover(x, m.positive_anchor[None], np.zeros((1, 3)))

    def a(k):
        return float(z[k][0])

    due = (1.-m.late)*a('c')+m.late*x[0, 5]
    made = a('earmarked')+a('client')
    fresh = due-m.loss*made
    q = a('q')
    close(due, a('due_next'))
    close(due, a('due'))
    close(fresh, (1.-m.e)*due)
    close(fresh, a('batch_new')-made)
    close(m.tau*a('batch_new'), a('toll'))
    # Invoice for the fresh lot includes P on own product and on the combined
    # tolling and customer-supplied input bill. The price adjustment is left floating.
    point = (1.-m.tau)*a('spot')+m.tau*(a('fee')+.5*a('m'))
    close(point, a('point_price'))
    close(point, a('spot')+m.tau*a('charge'))
    close(a('advance_price'), point-m.share*a('U')+m.charge_store)
    collateral = m.p.beta*m.c0.next_bonds[3]/(m.p.collateral_bar*m.c0.spot*q)
    return dict(q=q, due=float(due), made=made, survival=float(m.loss), advance=float(m.e),
                toll=float(m.tau), collateral_limit=float(collateral))


def caps(a):
    l, q = a['due'], a['q']
    fresh = l-a['survival']*a['made']
    close(fresh, (1.-a['advance'])*l)
    values = [0., (1.-a['toll'])*fresh/q, fresh/q, l/q, 1., None]
    require(min(np.diff(values[:-1])) > 0., 'Nested lock quantities')
    return dict(zip(PLAN['caps'], values, strict=True))


def faces(C):
    """Eliminate lock x from |h_I+x|, |h_D-x|, |h_F| <= t and 0 <= x <= cap."""
    i, d, f = C
    return np.stack([i, -d, f, -f, -i, d]), np.r_[np.zeros(4), np.ones(2)]


def problem(eq, C, v, objective, level):
    B, relax = faces(C)
    n = len(v)
    c = np.r_[np.zeros(n), 1.]
    if objective == 'error':
        # Normalize by centered price variation. The physical cap is passed
        # in months of steady Q, independent of this normalization.
        cap, limit = level
        if cap is None:
            B, relax, cap = B[:4], relax[:4], 0.
        bounds = B - (limit + relax*cap)[:, None]*v
        Z = np.vstack([eq, -eq])
        A = np.vstack([np.c_[Z, -np.ones(len(Z))], np.c_[bounds, np.zeros(len(bounds))]])
        return c, A, np.zeros(len(A)), np.r_[np.ones(n), 0.][None], np.ones(1)
    # Normalize by price surprise variance. All three centered targets are exact.
    E = np.c_[np.vstack([v, eq]), np.zeros(len(eq)+1)]
    if objective == 'exchange':
        if level is None:
            B, relax, level = B[:4], relax[:4], 0.
        A, b = np.c_[B, -np.ones(len(B))], level*relax
    else:
        require(objective == 'lock', 'Objective')
        A, b = np.c_[B, -relax], np.full(len(B), level)
    return c, A, b, E, np.r_[1., np.zeros(len(eq))]


def split(book, limit, cap):
    i, d, f = book
    low = max(0., -i-limit, d-limit)
    high = min(limit-i, d+limit, np.inf if cap is None else cap)
    require(low <= high+TOL, 'No feasible lock')
    exchange = book + np.array([low, -low, 0.])
    close(exchange.sum(), 0., TOL)
    require(abs(exchange).sum()/2. <= limit+TOL and abs(f) <= limit+TOL, 'Single side')
    return float(low), exchange


def solve(eq, C, v, objective, level, limit, saved=None):
    data = problem(eq, C, v, objective, level)
    s = ff.result(*data) if saved is None else saved
    x, err = ff.assess(s, *data)
    risk = x[:-1]
    book = C@risk/(v@risk)
    gap = abs(eq@risk).max()/risk.sum()
    require(abs(book[-1]) < limit, 'Financial collateral')
    if objective == 'error':
        cap, t = level
        close(gap, s['value'], TOL)
    else:
        cap, t = (level, s['value']) if objective == 'exchange' else (s['value'], level)
        close(gap, 0., TOL)
    size, exchange = split(book, t, cap)
    if objective == 'exchange':
        close(abs(exchange).max(), t, TOL)
    if objective == 'lock':
        close(size, cap, TOL)
    if saved is None:
        s.update(embedded=size, exchange=exchange.tolist(), total=book.tolist(), check=err)
    else:
        close(err, s['check'], TOL)
        close(size, s['embedded'], TOL)
        close(abs(book-s['total']).max(), 0., TOL)
        close(abs(exchange-s['exchange']).max(), 0., TOL)
    return s


def reprice(key, solutions, g):
    a = ff.fr.fa.Access(*ff.fr.CASES[key])
    _, y = ff.fr.solve(a, ff.fr.derivatives(a), ff.fr.forcing())
    for s in solutions:
        x = np.array([s['x'].get(str(i), 0.) for i in range(len(g))])
        b = np.array(s['total'])
        # The claim and exchange together enter the budget. Reprice the total book.
        s['qc'] = ff.verify(a, b, x/g[:, 0], y)


def evaluate(key, record, window, limits, stock, source, a, saved=None):
    g, t = ff.prepare(window, key, stock, source)
    C, v = ff.compile_window(record, g)
    eq = ff.rows(g, t, ff.SETS['routes'])
    base = record['windows'][window]['all']['routes']
    exact = base['exact'] is not None
    result = dict(error={}, exchange={}, lock={}) if saved is None else saved

    def entry(name, label, level):
        bucket = result[name]
        old = None if saved is None else bucket[label]
        s = solve(eq, C, v, name, level, a['collateral_limit'], old)
        if saved is None:
            bucket[label] = s
        return s

    for label, cap in caps(a).items():
        s = entry('error', label, (cap, limits['median']))
        if label == 'none':
            close(s['value'], base['errors']['median']['value'], TOL)
        if exact:
            e = entry('exchange', label, cap)
            require((s['value'] < TOL) == (e['value'] <= limits['median']), 'Dual formulation')
            if cap is not None:
                require(e['value']+cap >= base['exact']['value']-TOL, 'Triangle inequality')
            if cap == 0.:
                close(e['value'], base['exact']['value'], TOL)
    if exact:
        for label in PLAN['need']:
            lim = limits[label]
            if result['exchange']['unlimited']['value'] > lim:
                if saved is None:
                    result['lock'][label] = None
                require(result['lock'][label] is None, 'Infeasible even without cap')
                continue
            req = entry('lock', label, lim)
            for tag, bound in caps(a).items():
                if bound is not None:
                    require((req['value'] <= bound+TOL) ==
                            (result['exchange'][tag]['value'] <= lim+TOL), 'Inverse lock')
        if saved is None:
            reprice(key, result['exchange'].values(), g)
        for e in result['exchange'].values():
            ff.quality_check(e['qc'])
    for group in ['error', 'exchange']:
        items = result[group]
        if group == 'exchange' and not exact:
            require(not items and not result['lock'], 'No exact pricing mix')
            continue
        require(list(items) == PLAN['caps'] and
                np.max(np.diff([r['value'] for r in items.values()])) < TOL, 'Nested bounds')
    require(list(result['lock']) == (PLAN['need'] if exact else []), 'Capacity set')
    return result


def validate(v):
    check_hashes(v, FILES)
    parent = ff.validate(read(ff.OUT))
    stock, source, limits = ff.sources()
    require(v['limits'] == limits and v['plan'] == PLAN and
            list(v['cases']) == list(parent['cases']), 'Plan and cases')
    for key, case in v['cases'].items():
        p = parent['cases'][key]
        close(p['q'], case['anchor']['q'])
        require(list(case['windows']) == list(ff.qa.PERIODS), 'Windows')
        for w, ref in case['windows'].items():
            evaluate(key, p, w, limits, stock, source, case['anchor'], ref)
    return v


def run(out):
    private_directory(out)
    parent = ff.validate(read(ff.OUT))
    stock, source, limits = ff.sources()
    v = dict(sha256_lf=fingerprints(FILES), plan=PLAN, limits=limits, cases={})
    report = []
    for key, rec in parent['cases'].items():
        a = anchor(key)
        line = v['cases'][key] = dict(anchor=a, windows={})
        for w in ff.qa.PERIODS:
            z = line['windows'][w] = evaluate(key, rec, w, limits, stock, source, a)
            for k, cap in caps(a).items():
                e = z['exchange'].get(k)
                report.append(dict(case=key, window=w, cap=k, physical=cap,
                                   exact_min_exchange=e['value'] if e else None,
                                   median_min_error=z['error'][k]['value']))
            if z['exchange']:
                print(key, w, [r['value'] for r in z['exchange'].values()],
                      [r['value'] if r else None for r in z['lock'].values()], flush=True)
    return finish(out, validate(v), {'bounds.csv': report})


if __name__ == '__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--out', type=Path)
    cli.add_argument('--publish', action='store_true')
    args = cli.parse_args()
    if args.out is None:
        require(not args.publish, 'Fresh solution required')
        validate(read(OUT))
    else:
        data = run(args.out)
        if args.publish:
            write_json(OUT, data)
