"""#671. Independent linear program for the dated shipment ledger."""

from pathlib import Path

import numpy as np
from scipy.optimize import linprog

# Start with the shared model factory before following the audit import chain.
from . import live_tree as _factory
from . import dispatch_gate_cohort as cohort
from .dispatch_capacity_joint import _log_band
from .record import require


FILES = list(dict.fromkeys([*cohort.FILES, Path(_factory.__file__).resolve(), Path(__file__).resolve()]))
SOLVER_TOL = 1.e-10
STRICT_TOL = 5.e-10
ENDPOINT_TOL = 5.e-10
A, E, L, R = .99, .25, .25, .09375
Q, STOCK, GATE, PICK, FLEX, FRESH, RESERVE, FREE, UNASSIGNED, ORDER, DEFER = range(11)
WIDTH = 11


def _eq(entries):
    row = np.zeros(WIDTH)
    for k, v in entries:
        row[k] = v
    return row


def _ledger(z, truth, arm, mode):
    require(arm in ('D', 'S', 'A', 'A0') and mode in ('rights', 'exercise', 'booked'),
            'Original arm and contract mode')
    b, gate, picked, flex, q0, stock0, loss = z[8:]
    old_paid = z[0] - z[1]
    old_reserve = z[1] - z[3]
    current_paid = z[4] - z[5]
    current_reserve = z[5] - z[7]
    c2 = old_paid / R
    due = A * old_reserve / E
    c1 = (due - L * c2) / (1 - L)
    order = (A * current_reserve / E - L * c1) / (1 - L)
    dispatch_before_delay = A * (old_reserve + old_paid) + (1 - E) * due - current_paid
    delay = dispatch_before_delay - picked
    right = (1 - E) * (1 - L) * c1 if arm in ('S', 'A') else 0.
    residual = [b - z[0], stock0 - z[4], loss - (1 - A) * b, gate - picked - flex,
                stock0 + gate - q0 - A * b, current_paid - R * c1,
                z[2] - z[3] - .5 * old_reserve, z[6] - z[7] - .5 * current_reserve]
    require(max(abs(v) for v in residual) <= SOLVER_TOL and min(b, gate, q0, stock0, picked, flex, c1, c2, order) > 0.
            and min(z[3], z[7]) >= -1.e-8 and -1.e-8 <= delay <= right + 1.e-8,
            'Same signed orders, titles and warehouse ledger')
    delay = float(np.clip(delay, 0., right))
    require(q0 > (1 - E) * due - delay + current_reserve, 'Original unassigned output is positive')

    # Each ledger identity is imposed separately. No precomputed aggregate
    # production, stock or shipment floors enter this system.
    eqs = [
        ([(STOCK, 1), (GATE, 1), (Q, -1)], A * b),
        ([(GATE, 1), (PICK, -1), (FLEX, -1)], 0.),
        ([(FRESH, 1), (DEFER, 1)], (1 - E) * due),
        ([(PICK, 1), (FRESH, -1)], A * (old_reserve + old_paid) - current_paid),
        ([(RESERVE, 1), (ORDER, -E * (1 - L) / A)], E * L * c1 / A),
        ([(STOCK, 1), (RESERVE, -1), (FREE, -1)], current_paid),
        ([(Q, 1), (FRESH, -1), (RESERVE, -1), (UNASSIGNED, -1)], 0.),
    ]
    mat, rhs = map(np.asarray, zip(*[(_eq(row), value) for row, value in eqs], strict=True))
    low, high, lc, uc = _log_band(truth[1:3])
    with np.errstate(over='ignore', under='ignore'):
        low, high = np.exp(low) * [1., b], np.exp(high) * [1., b]
    require((low > 0.).all() and (low <= high).all() and np.isfinite(high).all(),
            'Finite quantity bands in preceding-output units')
    bounds = [(0., None)] * WIDTH
    strict = [(FLEX, -1., 0.), (UNASSIGNED, -1., 0.)]
    for k, lo, hi, left, right_closed in zip((Q, STOCK), low, high, lc, uc, strict=True):
        bounds[k] = (lo, hi)
        if not left:
            strict.append((k, -1., -lo))
        if not right_closed:
            strict.append((k, 1., hi))
    bounds[DEFER] = (0., right) if mode == 'rights' else (delay, delay)
    if mode == 'booked':
        bounds[ORDER] = (order, order)
    else:
        strict.append((ORDER, -1., 0.))
    return mat, rhs, bounds, strict


def _run(cost, mat, rhs, bounds, le=None, upper=None):
    result = linprog(cost, A_eq=mat, b_eq=rhs, A_ub=le, b_ub=upper, bounds=bounds, method='highs',
                     options={'primal_feasibility_tolerance': SOLVER_TOL,
                              'dual_feasibility_tolerance': SOLVER_TOL})
    if result.status == 2:
        return None
    require(result.status == 0 and result.x is not None and np.isfinite(result.x).all(), 'LP must finish with a finite optimum')
    x = result.x
    require(np.max(abs(mat @ x - rhs)) <= ENDPOINT_TOL and
            all((lo is None or lo - ENDPOINT_TOL <= v) and (hi is None or v <= hi + ENDPOINT_TOL)
                for v, (lo, hi) in zip(x, bounds, strict=True)) and
            (le is None or (le @ x - upper <= ENDPOINT_TOL).all()), 'LP optimum must satisfy the submitted ledger')
    return x


def _margin(mat, rhs, bounds, strict, gate=None):
    # A shared nonnegative margin enters each strict inequality. A positive
    # optimum witnesses strict feasibility; a closed feasible boundary alone
    # has zero margin. The cutoff is in parent-production units.
    le = np.zeros((len(strict), WIDTH + 1))
    le[:, -1] = 1.
    for i, (k, sign, _) in enumerate(strict):
        le[i, k] = sign
    upper = np.asarray([r for _, _, r in strict])
    padded = np.pad(mat, ((0, 0), (0, 1)))
    cost = np.zeros(WIDTH + 1)
    cost[-1] = -1.
    limits = [*bounds, (0., None)]
    if gate is not None:
        limits[GATE] = (gate, gate)
    optimum = _run(cost, padded, rhs, limits, le, upper)
    return None if optimum is None else float(optimum[-1])


def solve(z, truth, arm, mode):
    """Compute shipment bounds for one normalized #668 branch.

    A common strict slack must exceed ``STRICT_TOL`` to certify feasibility.
    HiGHS solves the closed LP for each endpoint. A separate slack LP at that
    endpoint establishes attainability. The endpoint fields are None if no
    strict interior is numerically certified. No branch archive is opened.
    """
    row, y = np.asarray(z), np.asarray(truth)
    require(row.shape in ((15,), (1, 15)) and y.shape == (4,) and row.dtype.kind in 'fiu' and
            y.dtype.kind in 'fiu' and np.isfinite(row).all() and np.isfinite(y).all(), 'One finite #668 branch and target')
    row = row.reshape(15).astype(float, copy=False)
    mat, rhs, bounds, strict = _ledger(row, y.astype(float, copy=False), arm, mode)
    margin = _margin(mat, rhs, bounds, strict)
    out = dict(feasible=margin is not None and margin > STRICT_TOL, fixed=False,
               lo=None, hi=None, lower_closed=False, upper_closed=False,
               margins=dict(feasible=margin, fixed=None, lower=None, upper=None))
    if not out['feasible']:
        return out

    cost = _eq([(GATE, 1.)])
    extrema = [_run(sign * cost, mat, rhs, bounds) for sign in (1., -1.)]
    require(all(x is not None for x in extrema), 'Both closure extrema must exist after strict feasibility')
    lower, upper = (x[GATE] for x in extrema)
    for tag, value in (('fixed', row[9]), ('lower', lower), ('upper', upper)):
        out['margins'][tag] = _margin(mat, rhs, bounds, strict, gate=value)
    out['lo'], out['hi'] = float(lower - row[9]), float(upper - row[9])
    for tag, field in (('fixed', 'fixed'), ('lower', 'lower_closed'), ('upper', 'upper_closed')):
        margin = out['margins'][tag]
        out[field] = margin is not None and margin > STRICT_TOL
    return out


def verify(z, truth, arm, mode):
    """Compare a sampled branch against the analytic #671 result."""
    result = solve(z, truth, arm, mode)
    analytic = cohort.bounds(np.asarray(z).reshape(1, 15), np.asarray(truth), arm, mode)
    for key in ('feasible', 'fixed'):
        require(result[key] == analytic[key][0], f'LP disagrees with analytic {key} at strict cutoff {STRICT_TOL:g}')
    if result['feasible']:
        for key in ('lower_closed', 'upper_closed'):
            require(result[key] == analytic[key][0], f'LP disagrees with analytic {key} at strict cutoff {STRICT_TOL:g}')
        result['error'] = max(abs(float(analytic[k][0]) - result[k]) for k in ('lo', 'hi'))
        require(result['error'] <= ENDPOINT_TOL, 'LP and analytic endpoints must agree')
    else:
        result['error'] = None
    return result
