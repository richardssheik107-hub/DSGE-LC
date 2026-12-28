"""#656. Attribute same-branch price and quantity misses to magnitude or direction."""

from collections import Counter
from pathlib import Path

import numpy as np

from . import dispatch_joint_screen as screen
from .record import require


FILES = list(dict.fromkeys([*screen.FILES, Path(__file__).resolve()]))
BAND = screen.BAND
N = 22
AXES = dict(P=(0,), Q=(1,), PQ=(0, 1), PQB=(0, 1, 3))
MODES = ('raw', 'same_sign')
CONDITIONS = dict(Q_given_P=(0, 1), P_given_Q=(1, 0))
OUTCOMES = ('hit', 'below', 'above', 'gap', 'no_anchor_sign', 'no_anchor_hit', 'no_target_sign')


def _conditional(error, signs, anchor, target):
    """Compare the target coordinate only over branches that hit the anchor."""
    anchor_sign = signs[:, anchor]
    if not anchor_sign.any():
        return 'no_anchor_sign'
    anchor_hit = anchor_sign & (abs(error[:, anchor]) <= BAND)
    if not anchor_hit.any():
        return 'no_anchor_hit'
    candidates = error[anchor_hit & signs[:, target], target]
    if not len(candidates):
        return 'no_target_sign'
    if (abs(candidates) <= BAND).any():
        return 'hit'
    if candidates.max() < -BAND:
        return 'below'
    if candidates.min() > BAND:
        return 'above'
    return 'gap'


def _distance(error, eligible):
    if not eligible.any():
        return None
    return float(abs(error[eligible]).max(1).min())


def _within(distance):
    return distance is not None and distance <= BAND


def _summarize(distances):
    values = [d for d in distances if d is not None]
    hit = sum(_within(d) for d in values)
    # Singleton summaries would expose a specific month's numerical distance.
    mean = float(np.mean(values)) if len(values) > 1 else None
    median = float(np.median(values)) if len(values) > 1 else None
    require(mean is None or np.isfinite([mean, median]).all(), 'Finite aggregate distances')
    return dict(available=len(values), hit=hit, outside=len(values) - hit, no_sign=N - len(values),
                mean=mean, median=median)


def evaluate(samples, truth):
    """Return anonymous 22-month summaries for unconstrained and same-sign branches.

    Each distance minimizes the largest absolute error on a single original
    branch using the listed coordinates only. The basis B is log(F/P). The
    stock coordinate stays in the input layout. Conditional `below` and
    `above` concern signed values; `gap` means both sides of the band are
    occupied but no candidate reaches it. A direction match uses #653's zero
    bin as well as its positive and negative bins. No month is dropped.
    """
    observed = np.asarray(truth)
    require(len(samples) == N and observed.shape == (N, 4) and observed.dtype.kind in 'fiu'
            and np.isfinite(observed).all(), 'All 22 finite four-coordinate observations')
    observed = observed.astype(float, copy=False)
    direction = screen.prior.directions
    distances = {mode: {label: [] for label in AXES} for mode in MODES}
    outcomes = {mode: {label: Counter() for label in CONDITIONS} for mode in MODES}
    amplitudes = {label: Counter() for label in CONDITIONS}
    for raw, actual in zip(samples, observed, strict=True):
        rows = np.asarray(raw)
        require(rows.shape in ((64, 4), (512, 4)) and rows.dtype.kind in 'fiu' and np.isfinite(rows).all(),
                'Complete finite monthly branch matrix')
        rows = rows.astype(float, copy=False)
        with np.errstate(over='ignore', invalid='ignore'):
            error = rows - actual
        require(np.isfinite(error).all(), 'Finite branch errors')
        actual_sign = direction(actual)
        for mode, signs in zip(MODES, (np.ones(error.shape, dtype=bool), direction(rows) == actual_sign),
                               strict=True):
            for label, axes in AXES.items():
                distances[mode][label].append(_distance(error[:, axes], signs[:, axes].all(1)))
            for label, (anchor, target) in CONDITIONS.items():
                outcome = _conditional(error, signs, anchor, target)
                outcomes[mode][label][outcome] += 1
                if mode == 'same_sign' and outcome in ('below', 'above'):
                    # For a contraction, below the signed value means a larger contraction.
                    larger = (outcome == 'above') == (actual_sign[target] > 0)
                    amplitudes[label]['larger' if larger else 'smaller'] += 1

    result = dict(n=N, band=BAND)
    for mode, groups in distances.items():
        p, q, pq = (groups[k] for k in ('P', 'Q', 'PQ'))
        joint_misses = [c for a, b, c in zip(p, q, pq, strict=True) if _within(a) and _within(b) and not _within(c)]
        conditional = {label: {k: counts[k] for k in OUTCOMES} for label, counts in outcomes[mode].items()}
        summary = {label: _summarize(d) for label, d in groups.items()}
        require(all(c['hit'] == summary['PQ']['hit'] and sum(c.values()) == N for c in conditional.values()),
                'Same conditional and joint coverage')
        report = dict(distance=summary, marginal_both_without_joint=len(joint_misses),
                      marginal_both_no_joint_sign=sum(d is None for d in joint_misses), conditional=conditional)
        if mode == 'same_sign':
            report['conditional_magnitude'] = {label: {k: counts[k] for k in ('smaller', 'larger')}
                                                for label, counts in amplitudes.items()}
        result[mode] = report
    return result
