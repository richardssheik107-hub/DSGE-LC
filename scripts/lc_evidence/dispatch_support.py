"""Aggregate same-tree sign support on the fixed #588 nonterminal windows."""

from collections.abc import Mapping
from pathlib import Path

import numpy as np

from . import delivery_history_directions as directions, delivery_lag_paths as original
from .record import require

sequence = original.sequence
DAYS = original.DAYS
FIELDS = original.VARIABLES
GROUPS = {k: original.GROUPS[k] for k in ('all', 'drop_spot', 'drop_output', 'drop_stock', 'drop_premium', 'pq')}
FILES = list(dict.fromkeys([*original.FILES, *directions.FILES, Path(__file__).resolve()]))
LAST_LAYER = 3
WEIGHT_GRID = 8**(LAST_LAYER + 1)


def _tree(rows):
    """Sign each complete suffix of one concatenated eight-pair opening tree."""
    require(isinstance(rows, (list, tuple)) and 1 <= len(rows) <= LAST_LAYER,
            'One to three slices ending at the last dynamic layer')
    start = LAST_LAYER + 1 - len(rows)
    signs = []
    for layer, values in enumerate(rows, start):
        require(isinstance(values, np.ndarray) and values.shape == (8**(layer + 1), len(FIELDS))
                and values.dtype.kind in 'fiu', 'Complete eight-pair support in parent-index order')
        signs.append(sequence.signs(values))
    return signs


def _matches(tree, expected):
    """Count matched descendants, with each surviving ancestor repeated eight times."""
    keep = None
    for step, target in zip(tree, expected, strict=True):
        hit = step == target
        passed = np.column_stack([hit[:, axes].all(axis=1) for axes in GROUPS.values()])
        keep = passed if keep is None else np.repeat(keep, 8, axis=0) & passed
    return keep.sum(axis=0), len(keep)


def _percent_interval(known, windows, missing):
    """Enclose the equal-window mean with whole-percent outward rounding."""
    denom = windows * WEIGHT_GRID
    lo = 100 * known // denom
    hi = (100 * (known + missing * WEIGHT_GRID) + denom - 1) // denom
    return dict(lower=lo, upper=hi)


def _window(windows, trees, actual):
    counts = dict.fromkeys(GROUPS, 0)
    weights = dict.fromkeys(GROUPS, 0)
    failed_start = short_tree = 0
    for window in windows:
        tree = trees.get(window[0])
        if tree is None:
            failed_start += 1
            continue
        h = len(window)
        if len(tree) < h:
            short_tree += 1
            continue
        matched, total = _matches(tree[:h], [actual[d] for d in window])
        for name, n in zip(GROUPS, matched, strict=True):
            counts[name] += int(n > 0)
            weights[name] += int(n) * (WEIGHT_GRID // total)

    n = len(windows)
    missing = failed_start + short_tree
    evaluated = n - missing
    return dict(windows=n, evaluated=evaluated, failed_start=failed_start, short_tree=short_tree,
                support=counts, support_upper={k: v + missing for k, v in counts.items()},
                mean_weight_pct={k: _percent_interval(v, n, missing) for k, v in weights.items()}
                if evaluated >= directions.MIN_OBSERVATIONS else None)


def score(paths, observed):
    """Return aggregate one-, two- and three-month support on the #588 calendar.

    Each accepted start supplies target-to-last-dynamic arrays in eight-pair
    order. Each row has eight consecutive children in the next array. The
    caller certifies that order and the authentic underlying choices. Missing
    starts remain in the fixed denominator. A later date's separate opening
    plays no part in the support of an existing earlier tree.

    `support` counts verified windows with at least one matching lineage and
    `support_upper` also allows every unevaluated window to match. Path weight
    averages are equally weighted by window and bounded at whole-percent
    precision. Unverified windows leave their true weight unknown in [0, 1].
    """
    require(isinstance(paths, Mapping) and set(paths) <= set(DAYS), 'Only registered opening dates')
    require(isinstance(observed, Mapping) and set(observed) == set(DAYS), 'The original complete target calendar')
    actual = {}
    for d in DAYS:
        row = np.asarray(observed[d])
        require(row.shape == (len(FIELDS),) and row.dtype.kind in 'fiu', 'Four real target movements per month')
        actual[d] = sequence.signs(row)
    trees = {d: _tree(tree) for d, tree in paths.items() if tree is not None}
    return {str(h): _window(windows, trees, actual) for h, windows in sequence.cohorts().items()}
