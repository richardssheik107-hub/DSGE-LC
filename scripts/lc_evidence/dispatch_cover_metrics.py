"""#663. Transform one matched branch panel into four cover changes."""

from calendar import monthrange
from numbers import Number
from pathlib import Path
import re

import numpy as np

from .record import require


COLS = ('monthly', 'daily', 'rolling3', 'lagged3')
FILES = [Path(__file__).resolve()]


def _days(day):
    require(isinstance(day, str) and re.fullmatch(r'[0-9]{4}-[0-9]{2}', day) is not None,
            'Calendar month in YYYY-MM format')
    year, month = map(int, day.split('-'))
    require(year >= 1 and 1 <= month <= 12, 'Valid calendar month')
    index = 12 * year + month - 1
    calendar = [divmod(index - k, 12) for k in range(5)]
    return [monthrange(y, m + 1)[1] for y, m in calendar]


def _past_ratios(past):
    raw = np.asarray(past, dtype=object)
    require(raw.shape == (4,), 'Four calendar lags of output normalized by the first')
    ratios = []
    for value in raw:
        if value is None:
            ratios.append(None)
            continue
        require(isinstance(value, Number) and not isinstance(value, (bool, np.bool_)) and np.isrealobj(value),
                'Each known past production ratio must be real')
        try:
            ratio = float(value)
        except OverflowError as exc:
            raise ValueError('Each known past production ratio must be finite') from exc
        require(np.isfinite(ratio) and ratio > 0., 'Each known past production ratio must be finite and positive')
        ratios.append(ratio)
    require(raw[0] == 1., 'The preceding month anchors every branch at one')
    return ratios


def transform(day, past, y):
    """Return dlog inventory cover for the four production denominators.

    ``y`` has columns [dlog P, dlog Q, dlog I, log(F/P)] in one target month.
    Each branch brings its own preceding Q and current Q/Qprev. ``past`` has
    four actual calendar-month output ratios Q[t-1:t-4]/Q[t-1], recent first.
    Its older ratios condition each branch separately. Three-month production
    rates use total output divided by the total calendar days in each window.
    A missing required lag returns None for that measure.
    """
    d0, d1, d2, d3, d4 = _days(day)
    _, q2, q3, q4 = _past_ratios(past)
    rows = np.asarray(y)
    require(rows.ndim == 2 and rows.shape[1] == 4 and len(rows) > 0 and rows.dtype.kind in 'fiu',
            'Nonempty real rows in P, Q, I and basis order')
    with np.errstate(over='ignore'):
        rows = rows.astype(float, copy=False)
    require(np.isfinite(rows).all(), 'Finite branch log changes')
    logq, logi = rows[:, 1], rows[:, 2]

    with np.errstate(over='ignore'):
        monthly = logi - logq
        daily = monthly + np.log(d0 / d1)
        rolling3 = lagged3 = None
        if q2 is not None and q3 is not None:
            # Log-sums avoid exponentiating very large or small branch output.
            shared = np.logaddexp(0., np.log(q2))
            now = np.logaddexp(logq, shared)
            previous = np.logaddexp(np.log(q3), shared)
            rolling3 = logi - (now - previous) + np.log((d0 + d1 + d2) / (d1 + d2 + d3))
            if q4 is not None:
                shared = np.logaddexp(np.log(q2), np.log(q3))
                change = np.logaddexp(0., shared) - np.logaddexp(np.log(q4), shared)
                lagged3 = logi - change + np.log((d1 + d2 + d3) / (d2 + d3 + d4))
    results = (monthly, daily, rolling3, lagged3)
    require(all(x is None or np.isfinite(x).all() for x in results), 'Finite transformed cover changes')
    return dict(zip(COLS, results, strict=True))
