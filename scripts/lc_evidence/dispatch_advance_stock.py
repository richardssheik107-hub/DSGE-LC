"""#665. Paired monthly plant stock changes on each arm's own parent output."""

from pathlib import Path

import numpy as np

from .record import require


FILES = [Path(__file__).resolve()]
N, EPS = 22, 1.e-10


def _array(value, shape):
    require(isinstance(value, np.ndarray) and value.shape == shape and value.dtype.kind in 'fiu',
            'Aligned real stock ratio vectors')
    with np.errstate(over='ignore'):
        value = value.astype(float, copy=False)
    require(np.isfinite(value).all(), 'Finite monthly stock ratios')
    return value


def _sign(values):
    return (values > EPS).astype(np.int8) - (values < -EPS).astype(np.int8)


def _states(values):
    return dict(positive=values > 0, zero=values == 0, negative=values < 0)


def _error_states(delta):
    status = _sign(delta)
    return dict(improved=status > 0, tied=status == 0, worsened=status < 0)


def _date(actual, old, new):
    old_error, new_error = old - actual, new - actual
    old_side, new_side = _sign(old_error), _sign(new_error)
    actual_sign = _sign(np.asarray(actual))
    old_sign, new_sign = _sign(old), _sign(new)
    old_hit, new_hit = old_sign == actual_sign, new_sign == actual_sign
    return dict(
        direction=dict(old=_states(old_sign), new=_states(new_sign),
                       old_match=old_hit, new_match=new_hit,
                       gained=~old_hit & new_hit, lost=old_hit & ~new_hit),
        crossing=dict(up=(old_side < 0) & (new_side > 0),
                      down=(old_side > 0) & (new_side < 0)),
        relative_to_actual=dict(old_above=old_side > 0, old_below=old_side < 0,
                                new_above=new_side > 0, new_below=new_side < 0),
        branch_absolute_error=_error_states(abs(old_error) - abs(new_error)),
    ), (old_error.mean(), new_error.mean())


def _mass(rows):
    if isinstance(rows[0], dict):
        return {key: _mass([row[key] for row in rows]) for key in rows[0]}
    return dict(support=int(sum(row.any() for row in rows)),
                mass=round(float(np.mean([row.mean() for row in rows])), 5))


def _summary(rows):
    if not rows:
        return dict(n=0)
    events, errors = zip(*rows, strict=True)
    means = np.asarray(errors)
    absolute = abs(means)
    rank = _error_states(absolute[:, 0] - absolute[:, 1])
    mean_error = dict(bias=dict(zip(('old', 'new'), means.mean(0).round(6).tolist(), strict=True)),
                      mae=dict(zip(('old', 'new'), absolute.mean(0).round(6).tolist(), strict=True)),
                      **{key: int(mask.sum()) for key, mask in rank.items()})
    return dict(n=len(rows), **_mass(events), mean_error=mean_error)


def evaluate(change, old_ratio, new_ratio):
    """Return aggregates for all 22 monthly targets and strictly positive actual builds.

    Observations are consecutive month-end plant stock differences in tonnes
    divided by prior-month lithium carbonate output in the Mysteel survey. Pass the
    unmodified ``old_ratio`` and ``new_ratio`` EXTRA arrays from the matched
    #664 path comparison. Each branch uses its own policy's parent output.
    No normalization to the old policy's parent is performed here.

    Ratios, bias and MAE are fractions of previous natural-month output.
    Branch support counts months with at least one qualifying branch. Mass
    averages each month's uniform branch probability with equal month weights.
    Mean-error statistics compare the absolute error after averaging each
    month's branch outcomes. Both crossings require strictly opposite sides
    of the actual ratio on the same branch, outside the numerical tolerance.
    """
    actual = _array(change, (N,))
    require(all(isinstance(arm, (list, tuple)) and len(arm) == N for arm in (old_ratio, new_ratio)),
            'Both arms must include all 22 ordered monthly targets')
    paired = []
    with np.errstate(over='raise', invalid='raise'):
        for y, old, new in zip(actual, old_ratio, new_ratio, strict=True):
            require(isinstance(old, np.ndarray) and old.ndim == 1 and old.size > 0,
                    'At least one original branch per month')
            paired.append(_date(y, _array(old, old.shape), _array(new, old.shape)))
        return dict(all=_summary(paired),
                    build=_summary([row for y, row in zip(actual, paired, strict=True) if y > EPS]))
