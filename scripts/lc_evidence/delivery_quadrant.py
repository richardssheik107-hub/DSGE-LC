"""#516. Joint price and output support on complete signed trees."""
import argparse
import json
from math import atan2, pi
from pathlib import Path

import numpy as np

from . import delivery_news_score as news
from .record import ROOT, finish, fingerprints, months, private_directory, read, require

DOC = ROOT / 'references/lc_evidence_delivery_quadrant_20261226.json'
P = read(DOC)
FILES = list(dict.fromkeys([*news.FILES, news.arrival.a.OUT, DOC, Path(__file__).resolve()]))
DATES = tuple(d for d in months(*P['dates']) if d != P['exclude'])
SURVEYS = ('primary', 'steel')
TRANSFORMS = ('mean_log', 'log_mean_ratio', 'log_ratio_means')
require(P['id'] == 516 and tuple(P['transforms']) == TRANSFORMS and len(DATES) == 22 and
        tuple(news.market.WINDOWS['all']) == DATES and news.DELAYED == P['delayed'],
        'Registered dates and transformations')


def inputs(family):
    require(family in (489, 495), 'Signed policy source')
    if family == 489:
        return FILES
    from . import delivery_closure_verify as closed
    return list(dict.fromkeys([*FILES, *closed.FILES, closed.c.OUT]))


def cross(a, b, c):
    return (b[0]-a[0])*(c[1]-a[1]) - (b[1]-a[1])*(c[0]-a[0])


def contains_zero(points):
    """Closed planar hull, with exact orientations of the supplied binary floats."""
    z = np.asarray(points, dtype=float)
    require(z.ndim == 2 and z.shape[1] == 2 and len(z) and np.isfinite(z).all(),
            'Nonempty finite price and output differences')
    if np.any(np.all(z == 0., axis=1)):
        return True
    ratios = [float(x).as_integer_ratio() for x in z.ravel()]
    scale = max(q for _, q in ratios)
    exact = [p*(scale//q) for p, q in ratios]
    ordered = sorted(set(zip(exact[::2], exact[1::2])))

    def half(seq):
        stack = []
        for pt in seq:
            while len(stack) >= 2 and cross(stack[-2], stack[-1], pt) <= 0:
                stack.pop()
            stack.append(pt)
        return stack[:-1]

    hull = half(ordered) + half(reversed(ordered))
    if len(ordered) == 1:
        inside = False
    elif len(hull) == 2:
        a, b = hull
        inside = cross(a, b, (0, 0)) == 0 and a[0]*b[0] + a[1]*b[1] <= 0
    else:
        inside = all(cross(a, b, (0, 0)) >= 0 for a, b in zip(hull, hull[1:]+hull[:1]))
    # A strict separating half-plane exists exactly when an angular gap exceeds pi.
    angles = sorted(atan2(y, x) for x, y in z)
    gap = max(b-a for a, b in zip(angles, angles[1:]+[angles[0]+2*pi]))
    if abs(gap-pi) > 1.e-12:
        require(inside == (gap < pi), 'Angular and hull tests disagree')
    return inside


def flags(changes):
    """Count directions, including ties in the sample size."""
    y = np.asarray(changes, dtype=float)
    require(y.ndim == 2 and y.shape[1] == 2 and len(y) and np.isfinite(y).all(),
            'Finite paired log changes')
    p, q = np.where(abs(y) <= P['dead'], 0., np.sign(y)).T
    return dict(n=len(y), same=int((p*q > 0).sum()), up_down=int(((p > 0) & (q < 0)).sum()),
                ties=int((p*q == 0).sum()))


def geometry(levels, target):
    """One weight vector for both components of each transformation."""
    a = np.asarray(levels, dtype=float)
    y = np.asarray(target, dtype=float)
    require(a.ndim == 2 and a.shape[1] == 4 and len(a) and np.isfinite(a).all() and
            (a > 0).all() and y.shape == (2,) and np.isfinite(y).all(), 'Positive levels and log target')
    parent, child = a[:, :2], a[:, 2:]
    with np.errstate(divide='raise', invalid='raise', over='raise', under='raise'):
        ratio, gross = child/parent, np.exp(y)
        logs = np.log(ratio)
        means = (logs.mean(0), np.log(ratio.mean(0)), np.log(child.mean(0)/parent.mean(0)))
        # E[C]/E[P] = exp(y) iff E[C - exp(y)*P] = 0, since P is positive.
        gaps = (logs-y, ratio-gross, child-gross*parent)
    return dict(branch=flags(logs), mean={k: v.tolist() for k, v in zip(TRANSFORMS, means)},
                joint={k: contains_zero(v) for k, v in zip(TRANSFORMS, gaps)})


def levels(rows, date):
    news.inspect(rows, date, True)
    calendar = months('2024-06', date)
    opening = calendar[-4 if date == news.DELAYED else -3]
    require(all(r['opening_month'] == opening for r in rows), 'Measured balance month')
    return np.asarray([[float(r[k]) for k in ('p_spot', 'p_q', 'c_spot', 'c_q')] for r in rows])


def design(good, bad, actual):
    require(all((d in good) != (d in bad) for d in DATES), 'Retain every success and failure')
    cells = {d: levels(good[d], d) for d in DATES if d in good}
    feb, march = '2026-02', news.DELAYED
    require((feb in cells) == (march in cells), 'Common December opening')
    if march in cells:
        require(np.allclose(cells[feb][:, 2:].repeat(8, axis=0), cells[march][:, :2],
                            rtol=0., atol=1.e-12), 'March uses the matching February child')
    series = {}
    for d, a in cells.items():
        first, other = [geometry(a, actual[q][d]) for q in SURVEYS]
        require(first['mean'] == other['mean'] and first['branch'] == other['branch'],
                'Identical model for both surveys')
        series[d] = dict(mean=first['mean'], branch=first['branch'],
                         joint={q: z['joint'] for q, z in zip(SURVEYS, (first, other))})
    return dict(series=series, missing={d: bad[d] for d in DATES if d in bad})


def counts(case):
    """Only complete calendars qualify. The integer units preserve equal date weights."""
    series = case['series']
    if case['missing'] or set(series) != set(DATES):
        return None
    rows = [series[d] for d in DATES]
    for d, z in zip(DATES, rows):
        require(z['branch']['n'] == (512 if d == news.DELAYED else 64), 'Complete monthly support')
    weight = {k: sum((512//z['branch']['n'])*z['branch'][k] for z in rows)
              for k in ('n', 'same', 'up_down', 'ties')}
    means = {k: flags([z['mean'][k] for z in rows]) for k in TRANSFORMS}
    joint = {q: {k: sum(z['joint'][q][k] for z in rows) for k in TRANSFORMS} for q in SURVEYS}
    return dict(branch_units_512_per_month=weight, month_mean=means, joint_months=joint)


def run(study, base, family, version, paths, receipt):
    require(version in ('A', 'B'), 'Replica')
    panel = news.market.panel(study, version)
    actual = {q: {d: [float(panel[d]['spot']), float(panel[d][q])] for d in DATES} for q in SURVEYS}
    if family == 489:
        signed = news.arrival.validate()
    else:
        from . import delivery_closure_verify as closed
    cases = {}
    for ix, mode in news.arrival.keys():
        good, bad = (news.arrival.observations(base, version, ix, mode, signed) if family == 489
                     else closed.observations(base, version, ix, mode))
        cases[f'i{ix}_{mode}'] = design(good, bad, actual)
    require(receipt == fingerprints(paths), 'Sources changed during replay')
    return dict(id=516, family=family, sha256_lf=receipt, cases=cases, actual=actual)


def publish(a, b):
    require(a == b and a['id'] == 516 and a['family'] in (489, 495)
            and set(a['cases']) == {f'i{i}_{m}' for i, m in news.arrival.keys()}, 'A/B replay mismatch')
    market = {q: flags([a['actual'][q][d] for d in DATES]) for q in SURVEYS}
    complete = {k: s for k, c in a['cases'].items() if (s := counts(c)) is not None}
    return dict(market=market, models=complete)


def replay(study, base, dest, family):
    require(not dest.resolve().is_relative_to(ROOT), 'Private results outside the repository')
    paths = inputs(family)
    receipt = fingerprints(paths)
    private_directory(dest)
    for v in 'AB':
        result = run(study, base, family, v, paths, receipt)
        finish(private_directory(dest/v), dict(**result, version=v), {})
    a, b = [read(dest/v/'audit.json') for v in 'AB']
    require(a.pop('version') == 'A' and b.pop('version') == 'B', 'Distinct replica identities')
    return publish(a, b)


if __name__ == '__main__':
    cli = argparse.ArgumentParser()
    for key in ('study', 'base', 'dest'):
        cli.add_argument('--'+key, type=Path, required=True)
    cli.add_argument('--family', type=int, choices=(489, 495), required=True)
    print(json.dumps(replay(**vars(cli.parse_args())), sort_keys=True))
