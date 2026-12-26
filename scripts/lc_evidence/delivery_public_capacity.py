"""Independently check #509 private certificates and emit coarse counts only."""

import argparse
import contextlib
from collections import Counter
from fractions import Fraction
import io
import json
from pathlib import Path

import numpy as np

from . import delivery_capacity_joint as joint
from .record import ROOT, require


MIN_MONTHS = 6
MONTH_STATES = ('compatible', 'uncertain', 'separated')
AXES = {'q': (0,), 'c': (1,), 'joint': (0, 1)}
MEANS = ('raw', 'prior', 'kernel')
FIELDS = ('q', 'c', 'v', 'hull', 'branches', *MEANS)


def private(path):
    path = path.resolve()
    require(not path.is_relative_to(ROOT), 'Authorized evidence must be outside the repository')
    return path


def opening_month(date):
    year, month = map(int, date.split('-'))
    year, month = divmod(12 * year + month - 3, 12)
    return f'{year:04}-{month + 1:02}'


def ratio(value):
    require(type(value) in (int, float) and np.isfinite(value), 'Finite certificate number')
    return Fraction(value)


def dot(a, b):
    return sum(x * y for x, y in zip(a, b, strict=True))


def verify_panel(series, measured, certificate, axes):
    """Verify a feasible primal upper bound and a Lagrange lower bound exactly."""
    dates = list(series)
    require(dates and certificate['dates'] == dates and certificate['coordinates'] == list(axes),
            'Same consecutive panel and axes')
    h = len(axes)
    earlier = joint.news.market.PRIOR[dates[0]]
    intervals = [(ratio(lo), ratio(hi)) for date in [earlier, *dates] for axis in axes
                 for lo, hi in [measured[date][joint.COORD[axis]]]]
    levels = list(map(ratio, certificate['levels']))
    require(len(levels) == len(intervals) and all(lo <= x <= hi
            for x, (lo, hi) in zip(levels, intervals, strict=True)), 'Primal uses the original boxes')
    primal = []
    points = []
    for t, (date, saved) in enumerate(zip(dates, certificate['weights'], strict=True)):
        data = [tuple(ratio(float(row[j])) for j in axes) for row in series[date]]
        weights = list(map(ratio, saved))
        total = sum(weights)
        require(len(weights) == len(data) and weights and min(weights) >= 0 and
                abs(total - 1) <= Fraction(1.e-12), 'One common monthly simplex')
        weights = [w / total for w in weights]
        points.append(data)
        for j in range(h):
            model = dot(weights, (p[j] for p in data))
            primal.append(abs(levels[(t+1)*h+j] - levels[t*h+j] - model))
    # For any l>=0 with sum(l)<=1, infimum the Lagrangian over each
    # original level box and each monthly unit simplex.
    n = len(primal)
    raw = list(map(ratio, certificate['dual']))
    require(len(raw) == 2*n and min(raw) >= 0 and sum(raw) <= 1, 'Feasible panel dual')
    dual = [a - b for a, b in zip(raw[:n], raw[n:], strict=True)]
    coefficient = [Fraction(0)] * len(levels)
    lower = Fraction(0)
    for t, branches in enumerate(points):
        d = dual[t*h:(t+1)*h]
        lower += min(-dot(d, p) for p in branches)
        for j, value in enumerate(d):
            coefficient[t*h+j] -= value
            coefficient[(t+1)*h+j] += value
    lower += sum(min(w * lo, w * hi) for w, (lo, hi) in zip(coefficient, intervals, strict=True))
    lo, hi = map(ratio, (certificate['lo'], certificate['hi']))
    tolerance = ratio(joint.EPS)
    require(0 <= lo <= max(0, lower) and max(primal) <= hi and 0 <= hi-lo < tolerance,
            'Verified primal and dual sandwich')
    state = ('separated' if lo > tolerance else
             'within_tolerance' if hi <= tolerance else 'uncertain')
    require(certificate['status'] == state, 'Panel status follows its verified bounds')
    return state


def panel_counts(series, measured, certificates):
    """Merge the registered blocks. A missing interval cannot bridge two runs."""
    canonical = joint.breaks(joint.DATES)
    require(len(canonical) == 2, 'Two registered blocks')
    membership = {date: i for i, block in enumerate(canonical) for date in block}
    state = {key: [set(), set()] for key in AXES}
    for run, record in zip(joint.breaks(series), certificates, strict=True):
        index = membership[run[0]]
        require(all(membership[d] == index for d in run) and set(record) == set(AXES),
                'No bridge or coordinate replacement across runs')
        data = {d: series[d] for d in run}
        for name, axes in AXES.items():
            state[name][index].add(verify_panel(data, measured, record[name], axes))
    fully_observed = [set(block) <= series.keys() for block in canonical]
    return {
        name: dict(separated_blocks=sum('separated' in labels for labels in blocks),
                   unresolved=any('separated' not in labels and
                                  (not complete or labels != {'within_tolerance'})
                                  for labels, complete in zip(blocks, fully_observed, strict=True)))
        for name, blocks in state.items()
    }


def verify_hull(branches, observed, saved):
    """Check the certificate against every original branch and the measured box."""
    points = [tuple(ratio(float(x)) for x in row) for row in branches]
    box = [tuple(ratio(float(x)) for x in observed[name]) for name in ('q', 'c')]
    if saved['status'] == 'compatible':
        witness = saved['witness']
        indices = witness['indices']
        weights = list(map(Fraction, witness['weights_exact']))
        require(1 <= len(indices) == len(weights) <= 3 and len(set(indices)) == len(indices)
                and all(type(i) is int and 0 <= i < len(points) for i in indices)
                and min(weights) > 0 and sum(weights) == 1, 'Sparse convex witness')
        point = [dot(weights, (points[i][j] for i in indices)) for j in range(2)]
        require(all(lo <= x <= hi for x, (lo, hi) in zip(point, box, strict=True))
                and point == list(map(Fraction, witness['point_exact'])) and saved['separator'] is None,
                'Witness lies in the observed box')
    else:
        separator = saved['separator']
        normal = list(map(Fraction, separator['normal_exact']))
        require(len(normal) == 2 and sum(abs(v) for v in normal) == 1, 'Unit L1 separator')
        model_min = min(dot(normal, point) for point in points)
        observed_max = sum(w * (hi if w >= 0 else lo)
                           for w, (lo, hi) in zip(normal, box, strict=True))
        gap = model_min - observed_max
        require(0 < gap == Fraction(saved['gap_exact']) and
                model_min == Fraction(separator['model_min_exact']) and
                observed_max == Fraction(separator['observed_max_exact']) and saved['witness'] is None,
                'Separator covers all branches and box corners')
        expected = 'separated' if gap > ratio(joint.EPS) else 'uncertain'
        require(saved['status'] == expected, 'Verified hull classification')

def validate_band(series, means, observed, measured, original):
    require(set(original['checks']) == set(series), 'Every complete date is independently checked')
    counts = {name: Counter() for name in FIELDS}
    for date, branches in series.items():
        saved = original['checks'][date]
        check = joint.test_band(branches, means[date], observed[date])
        verify_hull(branches, observed[date], saved['hull'])
        # Weighted mean dot products can differ in their last binary digits
        # across otherwise identical native BLAS builds.
        centers = saved['centroids']
        require(set(centers) == set(MEANS) and all(np.asarray(centers[k]).shape == (2,) and
                np.allclose(centers[k], means[date][k], atol=1.e-12, rtol=0.) for k in MEANS),
                'Verified original means')
        require({k: v for k, v in saved.items() if k != 'centroids'} ==
                {k: v for k, v in check.items() if k != 'centroids'}, 'Replayed branch and hull certificates')
        outcomes = {name: check['projections'][name]['status'] for name in ('q', 'c', 'v')}
        outcomes.update({name: check[name]['status'] for name in ('hull', 'branches')}, **check['weighted'])
        for name, status in outcomes.items():
            require(status in MONTH_STATES, 'Closed disclosure categories')
            counts[name][status] += 1
    expected = {name: dict(count) for name, count in counts.items() if count}
    require(original['counts'] == expected, 'Same reconstructed monthly counts')
    panel = panel_counts(series, measured, original['calendar'])
    return dict(monthly={name: {state: counts[name][state] for state in MONTH_STATES}
                         for name in FIELDS}, panel=panel)


def signed_rows(base, family, policy, certified):
    settings = []
    for version in 'AB':
        if family == 489:
            good, bad = joint.r.observations(base, version, *policy, report=certified)
        else:
            good, bad = joint.cv.observations(base, version, *policy)
        settings.append((good, bad))
    require(settings[0] == settings[1], 'Identical signed scoring inputs')
    return settings[0]


def cohort(case, family, observed, levels, prices, good, missing):
    usable = set(case['model'])
    withheld = set(case['failed'])
    registered = set(joint.DATES)
    reasons = {'missing_pair'} if family == 489 else set(joint.cv.CAUSES) - {'accepted'}
    require(set(case['failed'].values()) <= reasons, 'Registered missing support reasons')
    require(usable == registered & good.keys() and withheld == registered & missing.keys()
            and usable.isdisjoint(withheld) and usable | withheld == registered
            and type(case['observed']) is int and len(usable) == case['observed'],
            'Retain all complete and missing target months')
    series, means = {}, {}
    for date in sorted(usable):
        item = case['model'][date]
        rows = good[date]
        require(rows and all(row['opening_month'] == item['opening'] for row in rows)
                and item['opening'] == opening_month(date),
                'One signed opening and date')
        branch = joint.news.inspect(rows, date, True)
        branches = np.asarray(item['branches'], dtype=float)
        require(branches.shape == (64, 2) and np.isfinite(branches).all(), 'All 64 compressed branches')
        probabilities = joint.news.probabilities(branch, prices[date], True)
        require(set(probabilities) == set(MEANS) and all(w.shape == (8, 8) and
                np.isfinite(w).all() and min(w.ravel()) >= 0. and abs(w.sum() - 1.) <= 1.e-12
                for w in probabilities.values()), 'Original probability rules')
        series[date] = branches
        means[date] = {key: weight.ravel() @ branches for key, weight in probabilities.items()}
        require(np.allclose(means[date]['raw'], branches.mean(0), atol=1.e-12, rtol=0.),
                'Equal-sign weight check')
    require(set(case['bands']) == set(joint.BANDS), 'Both chart interpretations')
    result = dict(expected_months=len(joint.DATES), observed_months=len(usable),
                  missing_months=len(withheld), disclosed=len(usable) >= MIN_MONTHS)
    bands = {}
    for name in joint.BANDS:
        obs = {date: row[name] for date, row in observed.items()}
        measured = {date: row[name] for date, row in levels.items()}
        bands[name] = validate_band(series, means, obs, measured, case['bands'][name])
    if result['disclosed']:
        result['bands'] = bands
    return result


def run(dest, family, study=None, base=None):
    require(family in joint.SOURCES, 'Registered signed family')
    dest = private(dest)
    private(dest / 'A')
    private(dest / 'B')
    study = private(study if study is not None else dest.parent.parent)
    base = private(base if base is not None else dest.parent)
    with contextlib.redirect_stdout(io.StringIO()):
        document = joint.compare(dest, family)
        signed = joint.r.validate() if family == 489 else None
        left = (joint.data.observations(study, 'A'), joint.data.levels(study, 'A'),
                joint.news.market.panel(study, 'A'))
        right = (joint.data.observations(study, 'B'), joint.data.levels(study, 'B'),
                 joint.news.market.panel(study, 'B'))
        require(left == right and set(left[0]) == set(joint.DATES), 'Identical signed survey and market source')
        observed, levels, prices = left
        rules = {}
        for policy, case in zip(joint.r.keys(), document['cases'], strict=True):
            require(policy == (case['ix'], case['mode']), 'Exact registered policy')
            good, missing = signed_rows(base, family, policy, signed)
            rules[joint.news.REPORT.tag(*policy, joint.news.DEPTH)] = cohort(
                case, family, observed, levels, prices, good, missing)
    return dict(id=509, family=family, minimum_disclosure_months=MIN_MONTHS, rules=rules)


if __name__ == '__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--dest', type=Path, required=True)
    cli.add_argument('--family', type=int, choices=joint.SOURCES, required=True)
    cli.add_argument('--study', type=Path)
    cli.add_argument('--base', type=Path)
    try:
        value = run(**vars(cli.parse_args()))
    except (ValueError, AssertionError, KeyError, IndexError, TypeError, OSError,
            ArithmeticError, RuntimeError, RuntimeWarning):
        raise SystemExit('Private capacity audit failed. Inspect the authorized evidence locally.') from None
    print(json.dumps(value, allow_nan=False, indent=2), flush=True)
