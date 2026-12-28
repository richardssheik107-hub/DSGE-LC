"""#690. Score complete contingent-schedule panels on the frozen market clock."""

from pathlib import Path

import numpy as np

from . import dispatch_draw_count as count, dispatch_draw_moments as moments, dispatch_draw_shared as shared
from . import dispatch_titles_score as titles
from .record import ROOT, months, read, require


REG = ROOT / 'references/lc_evidence_delivery_quadrant_20261226.json'
FILES = list(dict.fromkeys([REG, *count.FILES, *moments.FILES, *shared.FILES, *titles.FILES,
                            Path(__file__).resolve()]))
EPS, BAND = titles.EPS, titles.BAND
N, BUILDS = 22, 11


def _endings():
    clock = read(REG)
    dates = [d for d in months(*clock['dates']) if d != clock['exclude']]
    require(clock['id'] == 516 and len(dates) == N and EPS == clock['dead'], 'Original 22 target dates and sign cutoff')
    return [12 * int(d[:4]) + int(d[5:]) for d in dates]


def _covariance(blocks, means, endings):
    pairs = [row[:, :2] for row in blocks]
    centers = means[:, :2]
    displaced = centers - centers.mean(axis=0)
    between = float(np.mean(displaced[:, 0] * displaced[:, 1]))
    centered = [row - mean for row, mean in zip(pairs, centers, strict=True)]
    within = float(np.mean([np.mean(row[:, 0] * row[:, 1]) for row in centered]))
    independent = moments.exact(pairs)['mean']
    calendar = shared.exact(pairs, endings)
    require(np.isclose(independent, between + (1. - 1. / N) * within, rtol=1.e-12, atol=1.e-12),
            'Independent draw and within/between moment identity')
    return dict(between=between, within=within, independent=independent, calendar=calendar)


def score(truth, samples):
    """Score 22 complete signed months in spot, output, physical stock, basis order.

    ``rmse`` and the direction counts use the original uniform monthly
    conditional means. ``build_hits`` counts positive mean stock changes
    among the eleven observed build months. Branch mass is first averaged
    within each month and then equally over months. The two maxima count
    possible positive stock changes across the whole window. The calendar
    law shares overlapping innovations but does not join opening states.
    """
    actual = titles._array(truth, (N, 4))
    require(len(samples) == N and all(isinstance(row, np.ndarray) and row.shape in ((64, 4), (512, 4))
                                     for row in samples), 'All original monthly branch grids')
    blocks = [titles._array(row, row.shape) for row in samples]
    observed_build = actual[:, 2] > EPS
    require(np.count_nonzero(observed_build) == BUILDS, 'The original eleven physical build months')
    endings = _endings()

    with np.errstate(over='raise', invalid='raise', under='ignore'):
        means = np.stack([row.mean(axis=0) for row in blocks])
        sign = titles._sign(means) == titles._sign(actual)
        close = titles._matches(means, actual)[:, -1]
        rmse = np.sqrt(np.mean(np.square(means - actual), axis=0)).tolist()
        matches = [titles._matches(row, target)[:, -1] for row, target in zip(blocks, actual, strict=True)]
        builds = [row[:, 2] > EPS for row in blocks]
        calendar_pmf = count.pmf(builds, endings, True)
        exact_dates = count.pmf([v if hit else np.zeros_like(v)
                                 for v, hit in zip(builds, observed_build, strict=True)], endings, True)
        max_builds = sum(int(flags.any()) for flags in builds)
        shared_max = int(np.flatnonzero(calendar_pmf)[-1])
        covariance = _covariance(blocks, means, endings)
    require(0 <= shared_max <= max_builds <= N, 'Calendar support is contained in separate monthly support')
    return dict(direction=sign.sum(axis=0).tolist(), joint_sign=int(sign.all(axis=1).sum()),
                joint_close=int(close.sum()), rmse=rmse,
                build_hits=int(((means[:, 2] > EPS) & observed_build).sum()),
                branch_joint_close=dict(support=sum(int(flags.any()) for flags in matches),
                                        mass=float(np.mean([flags.mean() for flags in matches]))),
                max_builds=max_builds, calendar_max_builds=shared_max,
                calendar_at_least_11=min(1., float(calendar_pmf[BUILDS:].sum())),
                calendar_all_build_dates=float(exact_dates[BUILDS]), covariance=covariance)
