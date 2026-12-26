"""#587. Same-lineage, separate-history and reset support on caller-certified trees."""

from pathlib import Path

import numpy as np

from . import delivery_history_market as market, delivery_sequences as sequence
from .record import ROOT, require


REG = ROOT/'references/lc_evidence_delivery_lag_paths_20261226.json'
FILES = list(dict.fromkeys([*sequence.FILES, *market.FILES, REG, Path(__file__).resolve()]))
DAYS = tuple(sequence.DAYS)
SCOPES = market.SCOPES
VARIABLES = ('spot', 'output', 'stock', 'premium')
DROPPED = {f'drop_{name}': tuple(i for i in range(4) if i != j)
           for j, name in enumerate(VARIABLES)}
GROUPS = {**sequence.GROUPS, **DROPPED}
METRICS = {'path': 'full', 'reset': 'reset', 'marginal': 'marginal'}


def evaluate(values, expected, reset):
    result = sequence.evaluate(values, expected, reset)
    for name, axes in DROPPED.items():
        if axes == sequence.GROUPS['pqi']:
            result[name] = result['pqi']
            continue
        # The existing pqi method checks the first three axes in the supplied order.
        # Putting the omitted axis last lets every relaxation reuse the same ancestry code.
        order = (*axes, next(i for i in range(4) if i not in axes))
        result[name] = sequence.evaluate([z[:, order] for z in values], expected[:, order],
                                         [z[:, order] for z in reset])['pqi']
    return result


def summarize(series, panel):
    """Return only counts for the complete caller-verified 22-month target window."""
    dates = set(DAYS)
    require(len(dates) == 22 and set(series) == set(panel) == dates,
            'The original 22 target months are required in both inputs')
    for d, tree in series.items():
        delayed = d == sequence.news.DELAYED
        n = 512 if delayed else 64
        require(isinstance(tree, list) and len(tree) == 3-int(delayed) and all(
            isinstance(z, np.ndarray) and z.shape == (n*8**j, 4) and
            z.dtype.kind in 'fiu' and np.isfinite(z).all() for j, z in enumerate(tree)),
            'Complete nonterminal slices in parent-index order')
    result = {}
    for scope in SCOPES:
        table = {}
        for h, windows in sequence.cohorts().items():
            counts = {name: dict.fromkeys(GROUPS, 0) for name in METRICS}
            for w in windows:
                matches = evaluate(series[w[0]][:h], market.observed(panel, w, scope),
                                   [series[d][0] for d in w])
                for label, indicator in METRICS.items():
                    for group in GROUPS:
                        counts[label][group] += int(matches[group][indicator])
            table[str(h)] = dict(windows=len(windows), **counts)
        result[scope] = table
    return validate_summary(result)


def validate_summary(summary):
    """Check the portable schema, integer denominators and necessary support nesting."""
    require(isinstance(summary, dict) and set(summary) == set(SCOPES),
            'One complete window table per output survey')
    cohorts = sequence.cohorts()
    sizes = {str(h): len(windows) for h, windows in cohorts.items()}
    require(sizes['1'] == 22, 'Registered one-target window')
    nesting = [(inner, outer) for inner, left in GROUPS.items() for outer, right in GROUPS.items()
               if set(left) <= set(right)]
    for table in summary.values():
        require(isinstance(table, dict) and set(table) == set(sizes), 'Original three horizons')
        for h, row in table.items():
            require(isinstance(row, dict) and set(row) == {'windows', *METRICS},
                    'Each horizon has three count tables')
            n = row['windows']
            require(type(n) is int and n == sizes[h], 'Original eligible-window denominator')
            for label in METRICS:
                counts = row[label]
                require(isinstance(counts, dict) and set(counts) == set(GROUPS) and
                        all(type(z) is int and 0 <= z <= n for z in counts.values()),
                        'Portable aggregate counts only')
                require(all(counts[outer] <= counts[inner] for inner, outer in nesting),
                        'Omitting a direction cannot shrink support')
            require(all(row['path'][k] <= row['marginal'][k] for k in GROUPS),
                    'A single matching ancestry also matches each separate step')
            if h == '1':
                require(row['path'] == row['reset'] == row['marginal'], 'One-step methods must coincide')
    return summary
