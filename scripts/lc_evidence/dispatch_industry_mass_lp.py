"""Exact eight-branch mass and five-inequality feasibility certificate.

A feasible mass is a convex mixture of the 16 vectors low*e_j, high*e_j.
Use that small matrix game to minimize the largest row violation. All
prices, masses and allowances are interpreted as supplied binary64 values.
No feasibility or sign tolerance is added.
"""
from math import gcd, inf, nextafter
from pathlib import Path

import numpy as np

from .record import require


FILES = [Path(__file__).resolve()]
_LIMIT = 2048


def _units(values):
    parts = [float(a).as_integer_ratio() for a in values]
    scale = max(d for _, d in parts)
    return [n*(scale//d) for n, d in parts], scale


def _game(rows, levels):
    """Integer payoff matrix plus a common shift making every entry positive."""
    game = [[a*l-b for l in levels for a in row] for row, b in rows]
    shift = 1-min(map(min, game))
    return [[v+shift for v in row] for row in game], shift


def _simplex(game):
    """Maximize sum(x) subject to game @ x <= 1, x>=0.

    This LP and its dual have the same positive optimum. Normalizing
    both optimizers by it gives optimal mixture and row probabilities.
    Use a common determinant denominator, an integer pivot and Bland's
    tie rule. Neither optimality nor exclusion relies on the pivot status.
    """
    n = len(game[0])
    basis = list(range(n, n+5))
    table = [row+[int(i == k) for k in range(5)]+[1] for i, row in enumerate(game)]
    table.append([-1]*n+[0]*6)
    den = 1
    for step in range(_LIMIT+1):
        col = next((j for j, v in enumerate(table[-1][:-1]) if v < 0), None)
        if col is None:
            x = [0]*n
            for i, key in enumerate(basis):
                if key < n:
                    x[key] = table[i][-1]
            return x, table[-1][n:-1], table[-1][-1], den, step
        leave = None
        for i in range(5):
            row = table[i]
            if row[col] <= 0:
                continue
            if leave is None:
                leave = i
                continue
            other = table[leave]
            delta = row[-1]*other[col]-other[-1]*row[col]
            if delta < 0 or (delta == 0 and basis[i] < basis[leave]):
                leave = i
        if leave is None:
            raise ArithmeticError('No bounded pivot')
        pivot = table[leave]
        scale = pivot[col]
        for i, row in enumerate(table):
            if i != leave:
                factor = row[col]
                table[i] = [(a*scale-b*factor)//den for a, b in zip(row, pivot)]
        den = scale
        basis[leave] = col
    raise ArithmeticError('Pivot limit')


def _verify(rows, levels, m, y, total):
    """Return exact max primal violation and lower support, in common units.

    m has denominator mass_scale*total. Its numerator sum is constrained
    by the scaled mass endpoints times total. y has denominator total.
    Check against the original inequalities, independently of the game.
    """
    if not (total > 0 and min(m) >= 0 and min(y) >= 0 and sum(y) == total
            and levels[0]*total <= sum(m) <= levels[-1]*total):
        raise ArithmeticError('Invalid mass or row normalization')
    upper = max(sum(a*v for a, v in zip(row, m))-b*total for row, b in rows)
    cost = min(sum(w*row[j] for w, (row, _) in zip(y, rows)) for j in range(8))
    lower = min(cost*levels[0], cost*levels[-1])-sum(w*b for w, (_, b) in zip(y, rows))
    return lower, upper


def _pack(nums, den):
    factor = gcd(den, *nums)
    return [str(v//factor) for v in (*nums, den)]


def _out(num, den, up):
    val = num/den
    a, b = val.as_integer_ratio()
    if (a*den < num*b if up else a*den > num*b):
        return nextafter(val, inf if up else -inf)
    return val


def _dyadic(nums, den):
    """Nearest-total binary64 display, with an exactly conserved dyadic sum."""
    count = sum(nums)
    face = count/den
    k, s = face.as_integer_ratio()
    # Refine to a grid of <=53 significant bits (also for exact integers).
    shift = min(53-k.bit_length(), 1075-s.bit_length())
    multiple = 1 << max(0, -shift)
    if shift < 0:
        k //= multiple
    else:
        k, s = k << shift, s << shift
    pieces, rest = zip(*(divmod(x*k, count) for x in nums))
    out = list(pieces)
    for i in sorted(range(len(out)), key=rest.__getitem__, reverse=True)[:k-sum(out)]:
        out[i] += 1
    return [(v*multiple)/s for v in out]


def certify(low, high, A, b):
    """Bracket min max(A@m-b) on m>=0 and low<=sum(m)<=high.

    The two exact certificates are decimal integer strings, numerators
    followed by their common denominator. Use these for exact replay.
    m and dual are convenient binary64 displays. lower and upper round
    the exact bounds outwards. A true boundary (minimum zero) is kept.
    """
    arrays = []
    for value, shape in ((low, ()), (high, ()), (A, (5, 8)), (b, (5,))):
        a = np.asarray(value)
        require(a.shape == shape and a.dtype.kind in 'fiu' and np.isfinite(a).all(),
                'Two finite scalar mass bounds, five rows and eight columns')
        arrays.append(a)
    low, high, A, b = arrays
    require(0. < float(low) <= float(high), 'Finite ordered positive mass interval')
    levels, scale = _units((low, high))
    if levels[0] == levels[1]:
        levels = levels[:1]
    values, unit = _units((*A.flat, *b))
    rows = [(values[8*i:8*i+8], values[40+i]*scale) for i in range(5)]
    game, shift = _game(rows, levels)
    try:
        x, y, total, det, steps = _simplex(game)
        m = [sum(level*x[8*k+j] for k, level in enumerate(levels)) for j in range(8)]
        lower, upper = _verify(rows, levels, m, y, total)
        if not lower == upper == det-shift*total:
            raise ArithmeticError('Exact primal/dual verification failed')
        status = 'kept' if upper <= 0 else 'excluded'
        reason = 'primal' if upper <= 0 else 'strict_dual'
    except ArithmeticError as exc:
        # A finite conservative bracket remains available even if a pivot
        # fails. Such a failure is always recorded separately.
        status, reason, steps = 'unresolved', str(exc), None
        total, m, y = 1, [levels[0]]+[0]*7, [1]+[0]*4
        lower, upper = _verify(rows, levels, m, y, total)
    denom = unit*scale*total
    return dict(status=status, reason=reason, steps=steps,
                lower=_out(lower, denom, False), upper=_out(upper, denom, True),
                m=_dyadic(m, scale*total), dual=_dyadic(y, total),
                m_exact=_pack(m, scale*total), dual_exact=_pack(y, total))
