"""#676. Independent closed-face LP verification of one carry observation."""
from pathlib import Path

import numpy as np
from scipy.optimize import linprog

from .record import require


FILES = [Path(__file__).resolve()]
TOL = 1.e-10
FIELDS = ('qlo', 'qhi', 'slo', 'shi', 'plo', 'phi', 'floor', 'cap', 'offset',
          'slope', 'rush', 'shift', 'gtol', 'itol')


def _face(r, limits, active, small):
    # Columns q, s, p, i, h, g. Keep inventory, the positive part h and
    # the carry gap as separate variables, with no analytic elimination.
    eq = [[0., -1., 0., 1., 0., 0.],
          [0., 0., -1., -r['slope'], r['rush'], 1.]]
    rhs = [-r['floor'], r['offset']]
    if active:
        eq.append([-1., 1., 0., 0., 1., 0.])
        rhs.append(r['shift'])
    # h >= q - s + shift. With h = 0 this selects the inactive face.
    le = [[-1., 1., 0., 0., 0., 0.], [1., -1., 0., 0., -1., 0.]]
    upper = [r['cap'], -r['shift']]
    bounds = [*limits, (0., r['itol'] if small else None), (0., None if active else 0.),
              (-r['gtol'], None if small else r['gtol'])]
    result = linprog(np.zeros(6), A_eq=eq, b_eq=rhs, A_ub=le, b_ub=upper, bounds=bounds,
                     method='highs', options={'primal_feasibility_tolerance': TOL,
                                              'dual_feasibility_tolerance': TOL})
    if result.status == 2:
        return False
    require(result.status == 0 and result.x is not None and np.isfinite(result.x).all(),
            'Each LP must finish with a witness or a finding of infeasibility')

    # Recheck the original nonlinear expression and the selected side of
    # both disjunctions. An invalid witness is a numerical error.
    q, s, p, i, h, g = result.x
    free = s-r['floor']
    signed = q-s+r['shift']
    positive = max(signed, 0.)
    gap = p+r['offset']+r['slope']*free-r['rush']*positive
    errors = [abs(i-free), abs(h-positive), abs(g-gap), -free, s-q-r['cap'],
              -signed if active else signed, -r['gtol']-gap,
              free-r['itol'] if small else gap-r['gtol']]
    for value, (lo, hi) in zip(result.x, bounds, strict=True):
        errors.append(lo-value)
        if hi is not None:
            errors.append(value-hi)
    require(np.isfinite(errors).all() and max(errors) <= TOL,
            'Carry LP witness violates a submitted bound or face')
    return True


def verify(row):
    """Return feasibility of the union of four closed faces for one real row.

    Each input interval must be ordered even if its inversion is smaller
    than solver tolerance. Endpoints may coincide. Only a verified feasible
    witness or four infeasible faces give a numerical verdict.
    """
    require(isinstance(row, dict) and set(FIELDS) <= row.keys(), 'Complete carry observation')
    r = {}
    for k in FIELDS:
        a = np.asarray(row[k])
        require(a.ndim == 0 and a.dtype.kind in 'fiu' and np.isfinite(float(a)),
                'One finite real scalar per carry field')
        r[k] = float(a)
    require(min(r['gtol'], r['itol']) >= 0., 'Nonnegative gap and inventory tolerances')
    limits = [(r[k+'lo'], r[k+'hi']) for k in ('q', 's', 'p')]
    if any(lo > hi for lo, hi in limits) or r['floor'] > r['shi']:
        return False
    outcomes = [_face(r, limits, active, small)
                for active in (False, True) for small in (False, True)]
    return any(outcomes)
