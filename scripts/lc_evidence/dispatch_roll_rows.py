"""#619. Paired root residual diagnostics for the #618 i1_near rolling check.

The caller supplies completed roots after separate successor acceptance.
Only the two original passed flags determine verdict disagreement. Row
counts describe the submitted dynamic system, never additional gates.
"""
from math import isfinite
from pathlib import Path

from .record import require


FILES = [Path(__file__).resolve()]
THRESHOLD = 1.e-8
# Dynamic t.equations order. Leaf coordinates have a different interpretation.
GROUPS = {
    'static': (0, 1, 2),  # CES price index, labor supply, bond clearing
    # Output, starts, five capacity shadows, plan, activities, feed carry
    'production': (3, 4, 13, 14, 15, 16, 17, 18, 21, 22, 23, 24, 25),
    'contract': (5, 20),  # order and due-queue shadow
    'bond': (6, 7, 8, 9),  # W, I, D (borrowing complementarity), F
    'futures': (10, 11, 12),  # common price correction, I and D position projections
    'inventory': (19,),  # unpledged inventory complementarity
    'capacity': (26, 27, 28, 29, 30, 31),  # own then toll, normalized in both calls
}
FOCUS = (5, 7, 10, 11, 12, 18, 19, 20)


def _pair_peak(pair, field):
    for root in pair:
        values = root.get(field)
        require(isinstance(values, (tuple, list)) and len(values) == 32 and
                all(type(x) in (float, int) and isfinite(x) for x in values),
                'Expected 32 finite real entries in ' + field)
    return [max(abs(a), abs(b)) for a, b in zip(pair[0][field], pair[1][field], strict=True)]


def _scale(roots, field):
    rows = [_pair_peak(pair, field) for pair in roots]
    overall = [max(r) for r in rows]
    peaks = {k: [max(r[i] for i in indices) for r in rows] for k, indices in GROUPS.items()}
    leaders = [[k for k, series in peaks.items() if series[j] == x]
               for j, x in enumerate(overall) if x > 0.]
    groups = {k: dict(over_pairs=sum(x > THRESHOLD for x in series),
                      peak_abs=max(series, default=None), unique_largest_pairs=leaders.count([k]))
              for k, series in peaks.items()}
    return dict(over_pairs=sum(x > THRESHOLD for x in overall),
                peak_abs=max(overall, default=None),
                tied_largest_pairs=sum(len(names) > 1 for names in leaders),
                zero_peak_pairs=overall.count(0),
                groups=groups,
                row_over_pairs={str(i): sum(r[i] > THRESHOLD for r in rows) for i in FOCUS})


def summarize(roots):
    """Summarize both scales separately, counting each sign pair only once.

    Each strictly positive pair peak, even below threshold, contributes one
    leader. Exact ties across groups have their own count. Multiple leaders
    in a single group count once for that group. Empty batches have null peaks.
    """
    require(isinstance(roots, (list, tuple)), 'Expected a batch of root checks')
    for pair in roots:
        require(isinstance(pair, (list, tuple)) and len(pair) == 2 and
                all(isinstance(x, dict) and type(x.get('passed')) is bool and
                    type(x.get('sign')) is int for x in pair) and
                pair[0]['sign'] in range(1, 16, 2) and pair[1]['sign'] == pair[0]['sign']-1,
                'Expected positive and negative collateral siblings with original verdicts')
    return dict(pairs=len(roots), threshold=THRESHOLD,
                verdict_disagreement_pairs=sum(a['passed'] != b['passed'] for a, b in roots),
                raw=_scale(roots, 'raw_rows'), scaled=_scale(roots, 'scaled_rows'))
