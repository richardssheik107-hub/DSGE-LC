"""#679. Least additional reserve across four closed inventory and rush faces."""
from pathlib import Path

import numpy as np
from scipy.optimize import linprog

from . import dispatch_carry_lp as carry
from .record import require


FILES = [*carry.FILES, Path(__file__).resolve()]
FIELDS = (*carry.FIELDS, 'batch', 'ceiling', 'maximum')
TOL = 1.e-10


def _face(r, limits, active, small):
    # Variables x, q, s, p, i, g. Extra manufacture changes the reserve
    # and free stock. The rush expression uses total output and plant stock.
    rate = r['rush'] if active else 0.
    equal = [[1., 0., -1., 0., 1., 0.],
             [0., rate, -rate, -1., -r['slope'], 1.]]
    rhs = [-r['floor'], r['offset']-rate*r['shift']]
    direction = -1. if active else 1.
    le = [[1., -1., 0., 0., 0., 0.],
          [0., -1., 1., 0., 0., 0.],
          [0., direction, -direction, 0., 0., 0.]]
    upper = [-r['batch'], r['cap'], -direction*r['shift']]
    if r['ceiling'] is not None:
        le.append([-.5, 1., 0., 0., 0., 0.])
        upper.append(r['ceiling'])
    bounds = [(0., r['maximum']), *limits, (0., r['itol'] if small else None),
              (-r['gtol'], None if small else r['gtol'])]
    result = linprog([1., 0., 0., 0., 0., 0.], A_eq=equal, b_eq=rhs,
                     A_ub=le, b_ub=upper, bounds=bounds, method='highs',
                     options={'primal_feasibility_tolerance': TOL,
                              'dual_feasibility_tolerance': TOL})
    if result.status == 2:
        return None
    require(result.status == 0 and result.x is not None and np.isfinite(result.x).all(),
            'Reserve LP requires a finite optimum or an infeasible face')

    # Validate the witness in original units, including the positive part
    # and the disjunction. Check the reported objective at the box endpoint
    # even if the solver returned a small numerical overshoot.
    value, q, s, p, i, g = result.x
    x = float(np.clip(value, 0., r['maximum']))
    free = s-r['floor']-x
    signed = q-s+r['shift']
    gap = p+r['offset']+r['slope']*free-r['rush']*max(signed, 0.)
    errors = [abs(result.fun-x), abs(value-x), abs(free-i), abs(gap-g), -free,
              r['batch']+x-q, s-q-r['cap'], -signed if active else signed,
              -r['gtol']-gap, free-r['itol'] if small else gap-r['gtol']]
    if r['ceiling'] is not None:
        errors.append(q-(r['ceiling']+.5*x))
    for v, (low, high) in zip(result.x, bounds, strict=True):
        errors.append(low-v)
        if high is not None:
            errors.append(v-high)
    require(np.isfinite(errors).all() and max(errors) <= TOL,
            'Reserve optimum violates the original quantity, gap or face conditions')
    return x


def minimum(row):
    """Return the minimum extra quantity, including zero, or None if infeasible.

    The ceiling limits output before the extra half-share of toll production.
    A missing upper restriction is represented by an explicit None. A negative
    maximum makes the admissible interval empty, regardless of solver tolerance.
    """
    require(isinstance(row, dict) and set(FIELDS) <= row.keys(), 'Complete reserve observation')
    r = {}
    for k in FIELDS:
        if k == 'ceiling' and row[k] is None:
            r[k] = None
            continue
        a = np.asarray(row[k])
        require(a.ndim == 0 and a.dtype.kind in 'fiu' and np.isfinite(float(a)),
                'One finite real scalar per reserve field')
        r[k] = float(a)
    require(min(r['gtol'], r['itol']) >= 0., 'Nonnegative gap and inventory tolerances')
    limits = [(r[k+'lo'], r[k+'hi']) for k in ('q', 's', 'p')]
    if (r['maximum'] < 0. or any(lo > hi for lo, hi in limits)
            or r['floor'] > r['shi'] or r['batch'] > r['qhi']
            or (r['ceiling'] is not None and r['ceiling'] < r['batch'])):
        return None
    values = [_face(r, limits, active, small)
              for active in (False, True) for small in (False, True)]
    return min((v for v in values if v is not None), default=None)
