"""#510. Population covariance channels of one complete equal-weight sign tree."""

from itertools import combinations, product
from math import fsum

import numpy as np


_SIGNS = np.array(list(product((-1.0, 1.0), repeat=3)))
_BITS = (np.arange(8)[:, None] & (1 << np.arange(3))) != 0
_BASIS = np.prod(np.where(_BITS[None, :, :], _SIGNS[:, None, :], 1.0), axis=2)
_TOL = 128 * np.finfo(float).eps


def _assert_close(left, right, identity):
    if not np.allclose(left, right, atol=_TOL, rtol=_TOL):
        raise ArithmeticError(f"Sign tree failed {identity}")


def _transform(tensor, basis):
    for axis in range(tensor.ndim - 1):
        leading = np.moveaxis(tensor, axis, 0)
        updated = np.tensordot(basis, leading, axes=(1, 0))
        tensor = np.moveaxis(updated, 0, axis)
    return tensor


def _second_moment(centered):
    flat = centered.reshape(-1, centered.shape[-1])
    return flat.T @ flat / len(flat)


def _mean(column):
    try:
        return fsum(column) / len(column)
    except OverflowError:
        return fsum(column / len(column))


def _check_conditioning(tensor, observed, covariance, between):
    hidden = tuple(axis for axis in range(tensor.ndim - 1) if axis not in observed)
    expectation = tensor.mean(axis=hidden, keepdims=True)
    actual = _second_moment(expectation - tensor.mean(axis=tuple(range(tensor.ndim - 1))))
    within = _second_moment(tensor - expectation)
    _assert_close(actual, between, "conditional mean covariance")
    _assert_close(actual + within, covariance, "law of total covariance")


def decompose(y):
    """Return signed-basis coefficients and population covariance for 64 or 512 rows.

    Each level's eight signs use `product((-1, 1), repeat=3)`. Paths are in
    lexicographic order with the earliest layer outermost. Columns are outcomes.

    `masks[i, j]` identifies the subset of the three signs from layer j in
    `coefficients[i]`. Bit 0 selects the first sign. The all-zero row is the
    mean. A term contributes the outer product of its coefficient to covariance.

    `by_periods` uses one-based tuples of the exact active layers, including
    within-layer products. `parts` groups these into first, middle, last and
    interaction. Middle is zero for a two-layer tree. `single_sign` uses
    one-based (layer, sign) keys and excludes all products with other signs.
    """
    y = np.asarray(y)
    if y.ndim != 2 or y.shape[0] not in (64, 512) or not y.shape[1]:
        raise ValueError("Expected 64 or 512 complete ordered rows and at least one outcome")
    if y.dtype.kind not in "biuf":
        raise ValueError("Outcomes must be finite real numbers")
    y = y.astype(float, copy=False)
    if not np.isfinite(y).all():
        raise ValueError("Outcomes must be finite real numbers")

    layers = 2 if len(y) == 64 else 3
    dims = (8,) * layers
    masks = np.array(list(product(range(8), repeat=layers)), dtype=np.uint8)
    active = masks != 0
    num_active = active.sum(axis=1)
    width = y.shape[1]

    with np.errstate(over="raise", invalid="raise"):
        # Center before transforming so a shared large level cannot create sign terms.
        mean = np.array([_mean(column) for column in y.T])
        shifted = y - mean
        scale = np.max(abs(shifted), axis=0)
        scale[scale == 0] = 1.0
        normalized = shifted / scale
        tensor = normalized.reshape(*dims, width)
        transformed = _transform(tensor, _BASIS.T / 8.0)
        coefficients = transformed.reshape(len(y), width)
        _assert_close(coefficients[0], normalized.mean(axis=0), "constant coefficient")
        _assert_close(_transform(transformed, _BASIS), tensor, "full reconstruction")
        covariance = _second_moment(normalized - normalized.mean(axis=0))
        _assert_close(coefficients[1:].T @ coefficients[1:], covariance, "Parseval covariance")

        by_periods = {}
        for count in range(1, layers + 1):
            for periods in combinations(range(1, layers + 1), count):
                axes = tuple(period - 1 for period in periods)
                terms = coefficients[(num_active == count) & active[:, axes].all(axis=1)]
                by_periods[periods] = terms.T @ terms

        zero = np.zeros_like(covariance)
        parts = dict(first=by_periods[(1,)], middle=by_periods[(2,)] if layers == 3 else zero,
                     last=by_periods[(layers,)],
                     interaction=sum((value for key, value in by_periods.items() if len(key) > 1), zero))
        _assert_close(sum(parts.values()), covariance, "complete period partition")

        for observed in by_periods:
            if len(observed) == layers:
                continue
            between = sum((value for periods, value in by_periods.items()
                           if set(periods).issubset(observed)), zero)
            _check_conditioning(tensor, tuple(period - 1 for period in observed), covariance, between)

        binary = normalized.reshape((2,) * (3 * layers) + (width,))
        single_sign = {}
        for period, sign in product(range(layers), range(3)):
            index = [0] * layers
            index[period] = 1 << sign
            coefficient = transformed[tuple(index)]
            between = np.outer(coefficient, coefficient)
            _check_conditioning(binary, (3 * period + sign,), covariance, between)
            single_sign[period + 1, sign + 1] = between

        def restore(matrix):
            return matrix * scale * scale[:, None]

        coefficients = coefficients * scale
        coefficients[0] = mean
        return dict(mean=mean, covariance=restore(covariance), masks=masks,
                    coefficients=coefficients, parts={k: restore(v) for k, v in parts.items()},
                    by_periods={k: restore(v) for k, v in by_periods.items()},
                    single_sign={k: restore(v) for k, v in single_sign.items()})
