"""#557. Exact two-dimensional tangent box diagnostics for two log moments."""
from fractions import Fraction
from itertools import product
from math import hypot, inf, isfinite, nextafter
from numbers import Rational, Real
from pathlib import Path
from sys import float_info

from .record import ROOT, require


REG = ROOT/'references/lc_evidence_delivery_memory_box_20261226.json'
FILES = [REG, Path(__file__).resolve()]
TOLERANCE = 1.e-8
ZERO = Fraction()
ONE = Fraction(1)
UNIT = (-ONE, ONE)


def real(value):
    require(isinstance(value, Real) and not isinstance(value, bool), 'Finite real numeric inputs')
    if isinstance(value, Rational):
        return Fraction(int(value.numerator), int(value.denominator))
    num = float(value)
    require(isfinite(num), 'Finite real numeric inputs')
    return Fraction(num)


def vector(values):
    a, b = values
    return real(a), real(b)


def dot(a, b):
    return a[0]*b[0]+a[1]*b[1]


def difference(a, b):
    return a[0]-b[0], a[1]-b[1]


def det(a, b):
    return a[0]*b[1]-a[1]*b[0]


def box(z):
    return max(map(abs, z)) <= ONE


def clip(z):
    return min(ONE, max(-ONE, z))


def image(a, z):
    return dot(a[0], z), dot(a[1], z)


def float_or_none(num):
    try:
        out = float(num)
    except OverflowError:
        return None
    return out if isfinite(out) else None


def floats(numbers):
    return [float_or_none(num) for num in numbers]


def pair(num):
    return [num.numerator, num.denominator]


def euclidean(v):
    scale = max(map(abs, v))
    if scale == 0:
        return 0.
    unit = hypot(*(float(u/scale) for u in v))
    return float_or_none(scale*Fraction(unit))


def distance_bound(residual):
    squared = dot(residual, residual)
    d = euclidean(residual)
    if d is None:
        largest = float_info.max
        if Fraction(largest)**2 < squared:
            return None, [largest, None]
        d = largest
    lower = upper = d
    while Fraction(lower)**2 > squared:
        lower = nextafter(lower, 0.)
    while Fraction(upper)**2 < squared:
        upper = nextafter(upper, inf)
        if not isfinite(upper):
            return d, [lower, None]
    return d, [lower, upper]


def spectrum(a):
    scale = max(abs(v) for row in a for v in row)
    determinant = det(*a)
    rank = int(bool(scale))+int(bool(determinant))
    if not rank:
        return [0., 0.], None, 0, 0
    (b, c), (d, e) = [[float(v/scale) for v in row] for row in a]
    relative = .5*(hypot(b+e, d-c)+hypot(b-e, c+d))
    lead = scale*Fraction(relative)
    tail = abs(determinant)/lead
    condition = float_or_none(lead/tail) if tail else None
    measured = sum(v > Fraction(TOLERANCE) for v in (lead, tail))
    return floats((lead, tail)), condition, measured, rank


def inverse(a, g):
    ((p, q), (r, s)) = a
    delta = p*s-q*r
    return (s*g[0]-q*g[1])/delta, (p*g[1]-r*g[0])/delta


def edges(a, g):
    candidates = []
    cols = tuple(zip(*a, strict=True))
    for j, face in product((0, 1), UNIT):
        direction = cols[1-j]
        residual = difference(g, tuple(face*v for v in cols[j]))
        length = dot(direction, direction)
        other = clip(dot(direction, residual)/length) if length else ZERO
        candidates.append((face, other) if j == 0 else (other, face))
    def ordering(z):
        residual = difference(g, image(a, z))
        return dot(residual, residual), dot(z, z), z
    return min(candidates, key=ordering)


def closest(a, g, rank):
    if not rank:
        return ZERO, ZERO
    if rank == 2:
        z = inverse(a, g)
        if box(z):
            return z
    z = edges(a, g)
    if rank == 1:
        attained = image(a, z)
        i = 0 if any(a[0]) else 1
        row = a[i]
        smallest = tuple(v*attained[i]/dot(row, row) for v in row)
        if box(smallest):
            return smallest
    return z


def ray(a, g, rank):
    if not any(g):
        return None, None
    if not rank:
        return ZERO, (ZERO, ZERO)
    if rank == 2:
        z = inverse(a, g)
        maximum = max(map(abs, z))
        return ONE/maximum, tuple(v/maximum for v in z)
    col = next(v for v in zip(*a, strict=True) if any(v))
    if det(col, g):
        return ZERO, (ZERO, ZERO)
    j = 0 if g[0] else 1
    maximum = sum(map(abs, a[j]))/abs(g[j])
    control = tuple(ONE if v*g[j] > 0 else -ONE if v*g[j] < 0 else ZERO for v in a[j])
    return maximum, control


def separation(jac, radii, target, reached, residual):
    # The reverse check uses the support function of the original physical box.
    scale = max(map(abs, residual))
    normal = tuple(r/scale for r in residual)
    coefficients = tuple(dot(normal, col) for col in zip(*jac, strict=True))
    support = sum(b*abs(c) for b, c in zip(radii, coefficients, strict=True))
    exposed = tuple(b if c > 0 else -b if c < 0 else ZERO
                    for b, c in zip(radii, coefficients, strict=True))
    lhs = dot(normal, target)
    margin = lhs-support
    require(margin > 0 and dot(normal, image(jac, exposed)) == support == dot(normal, reached)
            and margin*scale == dot(residual, residual), 'Reverse support and separation certificate')
    return dict(normal=floats(normal), support_control=floats(exposed), target_value=float_or_none(lhs),
                support_value=float_or_none(support), margin=float_or_none(margin),
                normal_exact=[pair(v) for v in normal], margin_exact=pair(margin), verified=True)


def inspect(J, gap, bounds):
    """Inspect a two-dimensional tangent box; all calculations use the given controls only."""
    jac = tuple(map(vector, J))
    target = vector(gap)
    radii = vector(bounds)
    require(len(jac) == 2 and all(v > 0 for v in radii), 'Two rows and two positive control radii')
    a = tuple(tuple(v*b for v, b in zip(row, radii, strict=True)) for row in jac)
    singular, condition, rank, exact_rank = spectrum(a)
    point = closest(a, target, exact_rank)
    displacement = tuple(v*b for v, b in zip(point, radii, strict=True))
    reached = image(jac, displacement)
    residual = difference(target, reached)
    exact = not any(residual)
    d, enclosure = distance_bound(residual)
    acceptable = dot(residual, residual) <= Fraction(TOLERANCE)**2
    status = 'reachable' if exact else 'gray' if acceptable else 'separated'
    factor, unit = ray(a, target, exact_rank)
    if factor is None:
        along = dict(status='unbounded', max_scale=None, scale_exact=None, control=None)
    else:
        at = tuple(v*factor for v in target)
        control = tuple(v*b for v, b in zip(unit, radii, strict=True))
        require(box(unit) and at == image(jac, control) and exact == (factor >= ONE),
                'Reverse ray witness in the original box')
        along = dict(status='bounded', max_scale=float_or_none(factor), scale_exact=pair(factor),
                     control=floats(control))
    limits = [sum(map(abs, row)) for row in a]
    return dict(
        id=557, tolerance=TOLERANCE, rank=rank, exact_rank=exact_rank, condition_number=condition,
        singular_values=singular, unit_jacobian=[floats(row) for row in a],
        exact_box=exact, within_tolerance=acceptable, status=status, ray=along,
        intervals=[floats((-v, v)) for v in limits],
        nearest=dict(distance=d, distance_bounds=enclosure, residual=floats(residual), achieved=floats(reached),
                     control=floats(displacement), unit_control=floats(point)),
        separation=None if exact else separation(jac, radii, target, reached, residual),
    )
