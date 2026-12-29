"""Two first-date prices supported by one positive pricing kernel's closure.

Only the probabilities and the second-date near quotes are free here.
A non-rejection is a price witness, not a portfolio or budget witness.
"""
from itertools import combinations
from math import isfinite
from numbers import Integral, Real
from pathlib import Path

from .record import require


FILES = [Path(__file__).resolve()]
TOL = 1.e-8


def _integers(values):
    """Exact common units for the supplied binary64 endpoints and tolerance."""
    parts = []
    for x in values:
        require(isinstance(x, Real) and not isinstance(x, bool)
                and isfinite(x) and x > 0., 'Finite positive price or gross ratio')
        parts.append(float(x).as_integer_ratio())
    # Every denominator is a power of two.
    scale = max(d for _, d in parts)
    return scale, [a*(scale//d) for a, d in parts]


def _vertices(p, left, right):
    """Nonzero masses (index, numerator) with denominator equal to their sum."""
    for i, value in enumerate(p):
        if left <= value <= right:
            yield ((i, 1),)
    # A slab cutting the simplex can only add vertices on its edges.
    # Edges contained in a face already have both endpoints listed.
    for i, j in combinations(sorted(range(8), key=p.__getitem__), 2):
        for level in (left, right):
            if p[i] < level < p[j]:
                yield ((i, p[j]-level), (j, level-p[i]))


def feasible(F1, P2, lower, upper, t, xlo, xhi, rlo, rhi):
    """Whether the two pricing rows can hold jointly at this fixed point.

    F1 and P2 are the witness's first near quote and eight next spots.
    The next near boxes already include their own pricing tolerances.
    The realized next quote x must also match [xlo,xhi] from the basis.
    [rlo,rhi] is the gross same-contract ratio, with no extra sign test.

    Accept nonnegative normalized weights in the closure. Only F1 and
    H1 receive a fresh absolute 1e-8 each. Inputs are binary64 levels.
    All comparisons after conversion, including the slab intersections,
    are exact integer comparisons. No additional numerical slack is used.
    """
    require(isinstance(t, Integral) and not isinstance(t, bool) and 0 <= t < 8,
            'Realized child index from zero to seven')
    t = int(t)
    for v in (P2, lower, upper):
        require(hasattr(v, '__len__') and len(v) == 8, 'Eight physical branches')
    unit, data = _integers((F1, xlo, xhi, rlo, rhi, TOL, *P2, *lower, *upper))
    f, a, b, r, s, eps = data[:6]
    p, low, high = data[6:14], data[14:22], data[22:]
    a, b = max(a, low[t]), min(b, high[t])
    if a > b or r > s or any(i > j for i, j in zip(low, high)):
        return False

    # On the product of the weight slab, x interval, other quote boxes,
    # H1 error and ratio interval, ratio*H1-x is continuous and affine
    # in each block. A zero exists iff both signs are reachable. Testing
    # the low ratio for <=0 is sufficient even if H1 could be negative;
    # at any zero H1=x/ratio is strictly positive. Different extremizers
    # are allowed because the full product is connected.
    below = above = False
    for vertex in _vertices(p, f-eps, f+eps):
        total = sum(mass for _, mass in vertex)
        realized = 0
        floor, ceiling = -total*eps, total*eps
        for i, mass in vertex:
            if i == t:
                realized = mass
            else:
                floor += mass*low[i]
                ceiling += mass*high[i]
        for x in (a, b):
            # Both evaluations use the same x in the payoff and the mark.
            target = x*unit*total
            below |= r*(floor+realized*x) <= target
            above |= s*(ceiling+realized*x) >= target
            if below and above:
                return True
    return False
