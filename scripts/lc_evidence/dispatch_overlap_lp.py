"""#702. Independent two-mineral LP with one common first conversion."""
from pathlib import Path

import numpy as np
from scipy.optimize import linprog

from .record import require


FILES = [Path(__file__).resolve()]
TOL = 1.e-10


def _real(value, shape):
    v = np.asarray(value)
    require(v.shape == shape and v.dtype.kind in 'fiu', 'Complete real mineral and order inputs')
    v = v.astype(float, copy=False)
    require(np.isfinite(v).all() and (v >= 0.).all(), 'Finite nonnegative physical quantities')
    return v


def solve(a, b, u, c, y, d, w, h):
    """Return the closed LP maximum, not a guarantee of strict feasibility.

    a and y are first and cumulative receipts. b and d are original first
    balances and subsequent minima through the leaf. u, w are mineral caps,
    c, h shared order caps. Only the second conversion can vary by child.
    """
    a, b, u = (_real(v, (2,)) for v in (a, b, u))
    c = float(_real(c, ()))
    y, d, w = (_real(v, (8, 2)) for v in (y, d, w))
    h = _real(h, (8,))
    # Keep the common order units across both minerals, even for small flows.
    unit = max(float(a.max()), float(y.max())) or 1.
    # Columns: f, x0[2], x1[8,2]. Rows: 18 mineral balances, 9 order caps.
    A = np.zeros((27, 19))
    A[:18, 0] = np.r_[a, y.ravel()]/unit
    A[:18, 1:3] = -np.tile(np.eye(2), (9, 1))
    A[2:18, 3:] = -np.eye(16)
    A[18:, 1:] = np.repeat(np.eye(9), 2, axis=1)
    rhs = np.r_[b, d.ravel(), c, h]/unit
    upper = np.r_[1., u/unit, w.ravel()/unit]
    obj = np.zeros(19)
    obj[0] = -1.
    result = linprog(obj, A_ub=A, b_ub=rhs, bounds=np.column_stack((np.zeros(19), upper)),
                     method='highs', options={'primal_feasibility_tolerance': TOL,
                                             'dual_feasibility_tolerance': TOL})
    require(result.status == 0 and result.x is not None and result.x.shape == (19,)
            and np.isfinite(result.x).all() and np.isfinite(result.fun),
            'A finite HiGHS optimum is required')
    v = result.x
    f = float(np.clip(v[0], 0., 1.))
    x0, x1 = unit*v[1:3], unit*v[3:].reshape(8, 2)
    # Check every child's physical constraints directly, without A or rhs.
    violation = np.r_[-x0, x0-u, x0.sum()-c, (-x1).ravel(), (x1-w).ravel(),
                      x1.sum(axis=1)-h, f*a-b-x0, (f*y-d-x0-x1).ravel()]
    require(np.isfinite(violation).all() and violation.max() <= TOL*unit
            and abs(f-v[0]) <= TOL and abs(f+result.fun) <= TOL,
            'Original mineral balances, order caps and objective must hold')

    # HiGHS reports sensitivities of the minimized objective -f. With the
    # signs reversed, both inequality prices and upper prices are positive.
    prices = -result.ineqlin.marginals
    lower, high = result.lower.marginals, -result.upper.marginals
    stationarity = obj+A.T@prices-lower+high
    require(np.isfinite(np.r_[prices, lower, high]).all()
            and min(prices.min(), lower.min(), high.min()) >= -TOL
            and abs(stationarity).max() <= TOL and abs(rhs@prices+upper@high-f) <= TOL,
            'Dual signs, stationarity and objective must certify the optimum')

    # Independent weak-duality check. For any nonnegative balance and order
    # prices, maximize the remaining linear terms over each variable's box.
    mineral = np.maximum(prices[:18], 0.).reshape(9, 2)/unit
    order = np.maximum(prices[18:], 0.)/unit
    bound = (mineral[0]@b + (mineral[1:]*d).sum() + order[0]*c + order[1:]@h
             + max(0., 1.-mineral[0]@a-(mineral[1:]*y).sum())
             + np.maximum(mineral.sum(axis=0)-order[0], 0.)@u
             + (np.maximum(mineral[1:]-order[1:, None], 0.)*w).sum())
    require(np.isfinite(bound) and abs(bound-f) <= TOL, 'Physical upper bound must match the witness')
    return f
