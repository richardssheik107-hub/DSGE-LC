"""#599. Propagate shared ownership fractions across adjacent target months."""
from fractions import Fraction
from pathlib import Path
from typing import NamedTuple

import numpy as np

from .record import ROOT, read, require

REG = ROOT/'references/lc_evidence_delivery_lag_chain_20261226.json'
FILES = [REG, Path(__file__).resolve()]
PLAN = read(REG)
EPS = PLAN['tolerance']
BAND = Fraction(EPS)
TESTS = ('direction', 'level')
KEYS = ('independent', 'segments', 'longest', 'max_months', 'all')


class Interval(NamedTuple):
    lo: Fraction | None
    hi: Fraction | None
    left_closed: bool
    right_closed: bool


UNIT = Interval(Fraction(0), Fraction(1), True, True)


def rational(z):
    if isinstance(z, np.integer):
        return Fraction(int(z))
    return Fraction(*z.as_integer_ratio())


def required(b, test):
    if test == 'level':
        return Interval(b-BAND, b+BAND, True, True)
    if b > BAND:
        return Interval(BAND, None, False, False)
    if b < -BAND:
        return Interval(None, -BAND, False, False)
    return Interval(-BAND, BAND, True, True)


def advance(previous, h, r0, r1, target):
    """Project one feasible interval. None denotes no attainable endpoint."""
    # A zero initial reserve maps even an open input interval to the point h.
    first = h+r0*previous.lo
    last = h+r0*previous.hi
    lo, hi, left, right = Fraction(0), r1, True, True
    if target.hi is not None and first-target.hi >= lo:
        lo = first-target.hi
        left = (r0 == 0 or previous.left_closed) and target.right_closed
    if target.lo is not None and last-target.lo <= hi:
        hi = last-target.lo
        right = (r0 == 0 or previous.right_closed) and target.left_closed
    if lo > hi or (lo == hi and not (left and right)):
        return None
    if r1 == 0:
        return UNIT
    return Interval(lo/r1, hi/r1, left, right)


def spell(rows):
    """Enumerate feasible windows and optimal counts on each prefix of one spell."""
    n = len(rows)
    best = [0]*(n+1)
    longest = independent = 0
    for start in range(n):
        best[start+1] = max(best[start+1], best[start])  # skip this target
        # A noninitial matched run starts just after an unmatched target.
        prefix = best[start-1] if start else 0
        interval = UNIT
        for end in range(start, n):
            interval = advance(interval, *rows[end])
            if interval is None:
                break
            length = end+1-start
            independent += int(length == 1)
            longest = max(longest, length)
            best[end+1] = max(best[end+1], prefix+length)
    return independent, int(longest == n), longest, best[n]


def validate(result, n, spells):
    require(type(n) is int and type(spells) is int and 1 <= spells <= n
            and isinstance(result, dict) and set(result) == {'n', 'spells', *TESTS}
            and type(result['n']) is int and type(result['spells']) is int
            and (result['n'], result['spells']) == (n, spells), 'Registered target and spell counts')
    for test in TESTS:
        counts = result[test]
        require(isinstance(counts, dict) and set(counts) == set(KEYS)
                and all(type(v) is int and 0 <= v <= n for v in counts.values()),
                'Only aggregate integer fields')
        single, passed, longest, best, complete = (counts[k] for k in KEYS)
        require(longest <= best <= single <= 2*best and longest <= n-spells+1
                and passed <= min(spells, best) and spells-passed <= n-best
                and best <= longest*(spells+n-best)
                and complete == int(passed == spells) == int(best == n),
                'Consistent independent, contiguous and joint coverage')


def chain(h, r0, r1, b, linked):
    """Return direction and amount counts. True links share one calendar boundary."""
    vectors = (h, r0, r1, b)
    require(PLAN['id'] == 599 and EPS == 1.e-8 and
            all(isinstance(a, np.ndarray) and a.ndim == 1 and a.size and a.shape == h.shape
                and a.dtype.kind in 'fiu' and np.isfinite(a).all() for a in vectors)
            and np.all(r0 >= 0) and np.all(r1 >= 0), 'Finite aligned inputs and nonnegative reserves')
    require(isinstance(linked, np.ndarray) and linked.shape == h.shape and linked.dtype.kind == 'b'
            and not linked[0], 'Boolean calendar links with a fresh first target')
    n = len(h)
    starts = np.flatnonzero(~linked).tolist()
    dates = [tuple(map(rational, row)) for row in zip(*vectors, strict=True)]
    out = dict(n=n, spells=len(starts))
    for test in TESTS:
        rows = [(value, start, end, required(observed, test)) for value, start, end, observed in dates]
        totals = [spell(rows[i:j]) for i, j in zip(starts, starts[1:]+[n], strict=True)]
        single, passed, longest, best = zip(*totals, strict=True)
        out[test] = dict(independent=sum(single), segments=sum(passed), longest=max(longest),
                         max_months=sum(best), all=int(sum(best) == n))
    validate(out, n, len(starts))
    return out
