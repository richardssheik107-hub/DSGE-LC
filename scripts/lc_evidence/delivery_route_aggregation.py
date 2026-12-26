"""#521. Arbitrary common path weights, summing physical levels before taking ratios."""
import argparse
from collections import Counter
from decimal import Decimal, localcontext
from fractions import Fraction
from functools import lru_cache
import json
from math import inf, nextafter
from pathlib import Path

import numpy as np

from . import delivery_capacity_joint as joint
from .record import ROOT, finish, fingerprints, months, private_directory, read, require

DOC = ROOT / 'references/lc_evidence_delivery_route_aggregation_20261226.json'
P = read(DOC)
EPS = Fraction(str(P['epsilon']))
DATES = [d for d in months(*P['calendar']) if d != P['exclude']]
FILES = list(dict.fromkeys([*joint.FILES, *joint.cv.FILES, joint.a.OUT, DOC, Path(__file__).resolve()]))
require(P['id'] == 521 and DATES == joint.DATES and len(DATES) == 10
        and float(EPS) == joint.EPS and P['precision'] == 40, 'Frozen calendar and tolerance')


@lru_cache(maxsize=2048)
def log_integer(n):
    """Decimal.ln rounds to nearest. Its adjacent representable values enclose log(n)."""
    require(n > 0, 'Positive integer')
    if n == 1:
        return Fraction(0), Fraction(0)
    with localcontext() as ctx:
        ctx.prec = P['precision']
        value = Decimal(n).ln()
        return Fraction(value.next_minus()), Fraction(value.next_plus())


def difference(a, b):
    return a[0]-b[1], a[1]-b[0]


def logarithm(x):
    x = Fraction(x)
    return difference(log_integer(x.numerator), log_integer(x.denominator))


def extent(bands):
    return min(lo for lo, hi in bands), max(hi for lo, hi in bands)


def outward(interval):
    """Diagnostic floats only. Decisions below use rational endpoints."""
    a, b = interval
    lo, hi = float(a), float(b)
    return [nextafter(lo, -inf) if lo > a else lo, nextafter(hi, inf) if hi < b else hi]


def bounds(levels):
    """Bound log[(sum w C / sum w D)/(sum w A / sum w B)] in A,B,C,D row order.

    Under probabilities proportional to w*B, let f=log(A/B), b=log(D/B)
    and g=log(C/D)-f. After taking out the extrema of g the remaining
    expression is the mixed finite difference of log E exp(s*f+t*b).
    Its mixed derivative is a covariance under an exponential tilt,
    bounded by range(f)*range(b)/4 for all s,t in the unit square.
    """
    data = np.asarray(levels)
    require(data.ndim == 2 and data.shape[1] == 4 and len(data) and data.dtype.kind in 'fiu'
            and np.isfinite(data).all() and (data > 0).all(), 'Positive finite paired levels')
    rows = [tuple(Fraction(x) for x in row) for row in data.tolist()]
    f, b, g = [], [], []
    for A, B, C, D in rows:
        f.append(logarithm(A/B))
        b.append(logarithm(D/B))
        g.append(logarithm((C*B)/(A*D)))
    radius = (extent(f)[1]-extent(f)[0]) * (extent(b)[1]-extent(b)[0]) / 4
    lo, hi = extent(g)
    outer = lo-radius, hi+radius
    A, B, C, D = map(sum, zip(*rows))
    equal = logarithm((C*B)/(A*D))
    require(outer[0] <= equal[1] and equal[0] <= outer[1], 'Equal aggregate violates the envelope')
    return dict(branch=(lo, hi), radius=radius, outer=outer, equal=equal)


def status(model, observed):
    """Only a strictly positive certified separation beyond the tolerance rejects."""
    require(model[0] <= model[1] and observed[0] <= observed[1], 'Ordered intervals')
    gap = max(model[0]-observed[1], observed[0]-model[1])
    return 'separated' if gap > EPS else 'uncertain' if gap >= -EPS else 'not_excluded'


def observed_band(previous, current):
    cap = joint.data.capacity
    ranges = cap.changes(previous, current)
    result = {}
    for code, name in (('q', 'output'), ('c', 'capacity'), ('v', 'load')):
        low, high = ranges[name]
        require(isinstance(low, Fraction) and isinstance(high, Fraction) and 0 < low <= high,
                'Original exact positive survey intervals')
        result[code] = logarithm(low)[0], logarithm(high)[1]
    return result


def compare(model, measured):
    report = {}
    for method in ('outer', 'equal'):
        axes = {k: model[k][method] for k in ('q', 'c')}
        # The effective tilt differs across axes. Do not subtract pathwise g values.
        axes['v'] = difference(axes['q'], axes['c'])
        checks = {k: status(axes[k], measured[k]) for k in axes}
        checks['joint'] = ('separated' if 'separated' in checks.values() else
                           'uncertain' if 'uncertain' in checks.values() else 'not_excluded')
        report[method] = checks
    require(all(report['equal'][k] == 'separated' for k, v in report['outer'].items()
                if v == 'separated'), 'Uniform aggregation is among the allowed laws')
    return report


def dated(t, x, v, ledger, date, opening):
    require(date in DATES and opening == months('2024-06', date)[-3]
            and all(r['opening_month'] == opening for r in ledger), 'Original inventory clock')
    joint.news.inspect(ledger, date, True)
    require(len(ledger) == 64 and len(x) == len(v) == 5
            and all(x[j].shape == (8**(j+1), 27) and v[j].shape == (8**(j+1), 32)
                    for j in range(5)), 'Full signed four-transition tree')
    model = joint.model
    changes = model.changes(t, x[0], v[0], x[1], v[1]).reshape(64, 2)
    first, last = [model.levels(t, x[j], v[j]) for j in (0, 1)]
    for key, data in [('p_q', np.repeat(first['q'].sum(1), 8)), ('c_q', last['q'].sum(1))]:
        model.check(data, [float(r[key]) for r in ledger], 'Certified branch total', joint.EPS)
    results = {}
    for j, (label, name) in enumerate((('q', 'q'), ('c', 'capacity'))):
        levels = np.column_stack([first[name][:, :2].repeat(8, axis=0), last[name][:, :2]])
        z = bounds(levels)
        model.check(outward(z['branch']), [changes[:, j].min(), changes[:, j].max()],
                    'Same #509 signed route extrema')
        results[label] = z
    return results


def run(study, base, version, family, archive, paths):
    before = fingerprints(paths)
    cert = joint.r.validate() if family == 489 else joint.cv.validate()
    raw = joint.data.measured_levels(study, version)
    surveys = {d: {k: observed_band(raw[joint.news.market.PRIOR[d]][k], raw[d][k])
                   for k in joint.BANDS} for d in DATES}
    cases = {}
    for ix, mode in joint.r.keys():
        t, info, src, indices, stamp = joint.cv.sol.inputs(study, base, version, ix, mode)
        case = None
        if family == 489:
            good, bad = joint.r.observations(base, version, ix, mode, cert)
        else:
            case, = [z for z in cert['cases'] if (z['ix'], z['mode']) == (ix, mode)]
            good, bad = joint.cv.observations(base, version, ix, mode)
        series, failed = {}, {}
        for d in DATES:
            month, = [m for m, row in info.items() if d in row['dates']]
            x, v, why = joint.identify(t, month, info[month], case, family, archive, src, indices, stamp)
            require((d in good) == (x is not None) and (d in bad) == (x is None),
                    'No missing or extra signed support')
            if x is None:
                failed[d] = why
                continue
            model = dated(t, x, v, good[d], d, month)
            del x, v
            checks = {k: compare(model, surveys[d][k]) for k in joint.BANDS}
            detail = {a: {k: outward(z if k != 'radius' else (z, z)) for k, z in rec.items()}
                      for a, rec in model.items()}
            series[d] = dict(opening=month, model=detail, checks=checks)
        cases[f'i{ix}_{mode}'] = dict(series=series, failed=failed)
    intervals = {d: {k: {a: outward(z) for a, z in box.items()} for k, box in bands.items()}
                 for d, bands in surveys.items()}
    require(before == fingerprints(paths), 'Source drift')
    return dict(id=521, family=family, version=version, cases=cases,
                measured=intervals, sha256_lf=before)


def counts(a, b):
    require(a['version'] == 'A' and b['version'] == 'B'
            and {**a, 'version': 'B'} == b and a['id'] == 521 and a['family'] in joint.SOURCES
            and set(a['cases']) == {f'i{i}_{m}' for i, m in joint.r.keys()}, 'Twin replays disagree')
    result = {}
    for key, record in a['cases'].items():
        data, missing = record['series'], record['failed']
        require(set(data).isdisjoint(missing) and set(data) | set(missing) == set(DATES),
                'Retain every calendar entry')
        if missing:
            continue
        result[key] = {
            band: {law: {axis: dict(Counter(z['checks'][band][law][axis] for z in data.values()))
                         for axis in ('q', 'c', 'v', 'joint')} for law in ('outer', 'equal')}
            for band in joint.BANDS}
    return result


def replay(study, base, dest, family, archive=None):
    require(family in joint.SOURCES and (archive is None) == (family == 489)
            and not dest.resolve().is_relative_to(ROOT), 'Private destination and signed source')
    paths = FILES + ([joint.cv.c.OUT] if family == 495 else [])
    private_directory(dest)
    for v in 'AB':
        result = run(study, base, v, family, archive, paths)
        finish(private_directory(dest/v), result, {})
    return counts(*(read(dest/v/'audit.json') for v in 'AB'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    for key in ('study', 'base', 'dest', 'archive'):
        parser.add_argument('--'+key, type=Path, required=key != 'archive')
    parser.add_argument('--family', type=int, choices=joint.SOURCES, required=True)
    print(json.dumps(replay(**vars(parser.parse_args())), sort_keys=True))
