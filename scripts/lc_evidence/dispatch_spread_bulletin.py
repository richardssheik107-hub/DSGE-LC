"""#688. Display-precision bounds for three returns from a pair of steel bulletins."""

from decimal import Decimal, ROUND_CEILING, ROUND_FLOOR, localcontext
from fractions import Fraction
from pathlib import Path

import numpy as np

from . import dispatch_forward_bulletin as forward
from .record import require


FILES = [*forward.FILES, Path(__file__).resolve()]
COLUMNS = (('q', 'current_plan'), ('next_plan', 'current_plan'), ('next_plan', 'q'))


def _tonnes(row, value, half):
    centre, width = forward.rounding._measure(row[value], row[half])
    mid, slack = Fraction(centre), Fraction(width)
    return float(centre), (mid-slack, mid+slack)


def _log_edge(ratio, lower):
    with localcontext() as ctx:
        ctx.prec = 50
        ctx.rounding = ROUND_FLOOR if lower else ROUND_CEILING
        bound = (Decimal(ratio.numerator)/Decimal(ratio.denominator)).ln()
    return np.nextafter(float(bound), -np.inf if lower else np.inf)


def _assemble(issues, days, original):
    lower, upper = [], []
    for i, day in enumerate(days):
        current, upcoming = (issues[m] for m in (day, forward.calendar.shift(day, 1)))
        quantities = dict(q=_tonnes(current, 'reported', 'actual_half'),
                          current_plan=_tonnes(current, 'planned', 'plan_half'),
                          next_plan=_tonnes(upcoming, 'planned', 'plan_half'))
        require(all(mid == original[name][i] for name, (mid, _) in quantities.items()),
                'Same printed tonne levels as #685')
        row_lo, row_hi = [], []
        for num, den in COLUMNS:
            _, (n_lo, n_hi) = quantities[num]
            _, (d_lo, d_hi) = quantities[den]
            row_lo.append(_log_edge(n_lo/d_hi, lower=True))
            row_hi.append(_log_edge(n_hi/d_lo, lower=False))
        lower.append(row_lo)
        upper.append(row_hi)
    centre = np.column_stack([np.log(original[num]/original[den]) for num, den in COLUMNS])
    require(np.isfinite([lower, upper, centre]).all(), 'Finite spread bounds and #685 point values')
    # Also enclose the floating-point arithmetic used with #685 point values.
    return np.minimum(lower, centre), np.maximum(upper, centre)


def load(study, edition, days):
    """Return closed (22, 3) marginal bounds, without exporting private values.

    Columns are log(Q/H), log(Hnext/H), log(Hnext/Q). Each pointer uses its
    natural-month bulletin, even when that month is excluded as a target.
    The same Q, H and Hnext appear across columns, so simultaneous extrema
    cannot be chosen independently. Bounds cover native display rounding.
    """
    study, days = Path(study).resolve(), tuple(days)
    original = forward.load(study, edition, days)
    issues, _ = forward.rounding.signed.sources(study, edition)
    return _assemble(issues, days, original)
