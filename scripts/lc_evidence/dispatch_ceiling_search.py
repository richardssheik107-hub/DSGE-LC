"""#697. Floating candidate for a worst-vertex monthly ceiling."""
from fractions import Fraction
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

from .record import require


FILES = [Path(__file__).resolve()]


def _mean(values):
    return sum(values)/len(values)


def _value(points, c, z):
    """Compare returned floats against the starting point in original units."""
    center = Fraction(c)
    return sum(max((s-center)**2-2*v*d+v*v for s, d in row)
               for row, v in zip(points, map(Fraction, z), strict=True))


def _controls(values):
    values = np.array(list(map(float, values)))
    require(np.isfinite(values).all(), 'Finite native control coordinates')
    # Absorb the remaining centering roundoff in the smallest coordinate.
    i = int(np.argmin(np.abs(values)))
    values[i] = float(-sum(Fraction(v) for j, v in enumerate(values) if j != i))
    return values


def _fit(s, d, initial):
    n, k = s.shape
    i = np.arange(n)
    columns = np.repeat(i, k)
    entries = np.arange(n*k)
    s2 = s*s
    offset = s2.ravel()
    jac = np.zeros((n*k, 2*n+1))
    jac[:, 0] = 2.*s.ravel()
    jac[entries, columns+1] = 2.*d.ravel()
    jac[entries, columns+n+1] = 1.
    equality = np.r_[0., np.full(n, 1./n), np.zeros(n)]
    start = np.r_[0., initial, np.max(s2-2.*initial[:, None]*d, axis=1)]

    def objective(x):
        c, z, ceiling = x[0], x[1:n+1], x[n+1:]
        return c*c+np.mean(z*z+ceiling), np.r_[2.*c, (2./n)*z, np.full(n, 1./n)]

    def epigraph(x):
        return (x[n+1:, None]+2.*x[0]*s+2.*x[1:n+1, None]*d).ravel()-offset

    constraints = [
        dict(type='eq', fun=lambda x: x[1:n+1].mean(), jac=lambda x: equality),
        dict(type='ineq', fun=epigraph, jac=lambda x: jac),
    ]
    result = minimize(objective, start, jac=True, constraints=constraints, method='SLSQP',
                      options=dict(ftol=1.e-12, maxiter=200))
    return result.x[:n+1]


def search(vertices):
    """Return a finite center and approximately zero-mean control candidate.

    Compare in original units after mapping the normalized candidate back.
    The optimization step supplies a proposal; the vertex objective selects
    between that proposal and the centered monthly-midpoint starting point.
    """
    a = np.asarray(vertices)
    require(a.ndim == 3 and len(a) > 0 and a.shape[1:] in ((4, 2), (16, 2))
            and a.dtype.kind in 'fiu' and np.isfinite(a).all(),
            'Expected a nonempty finite real panel of four or sixteen vertices')
    a = a.astype(float, copy=False)
    require(np.isfinite(a).all(), 'Vertices must be representable in float units')
    points = [tuple((g+b, g-b) for g, b in (map(Fraction, v) for v in row)) for row in a]
    mids = [tuple((min(col)+max(col))/2 for col in zip(*row, strict=True)) for row in points]
    origin_s, origin_d = map(_mean, zip(*mids, strict=True))
    deviations = [d-origin_d for _, d in mids]
    c0, z0 = float(origin_s), _controls(deviations)

    centered = [tuple((s-origin_s, d-origin_d) for s, d in row) for row in points]
    scale = max(abs(t) for row in centered for pair in row for t in pair)
    if not scale or len(a) == 1:
        return c0, z0
    scaled = np.array([[(float(s/scale), float(d/scale)) for s, d in row] for row in centered])
    initial = np.array([float(z/scale) for z in deviations])
    try:
        candidate = _fit(scaled[:, :, 0], scaled[:, :, 1], initial)
        if np.isfinite(candidate).all():
            c = float(origin_s+scale*Fraction(candidate[0]))
            z = [Fraction(v) for v in candidate[1:]]
            mean = _mean(z)
            control = _controls(scale*(v-mean) for v in z)
            if _value(points, c, control) < _value(points, c0, z0):
                return c, control
    except (ArithmeticError, ValueError):
        # A numerical solver failure leaves the midpoint candidate available.
        pass
    return c0, z0
