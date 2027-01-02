"""One issue of the second futures maturity, closed at the next decision.

This module only operates on transition arrays and conditional valuations.
It never treats a zero-far-position allocation as signed for two contracts.
"""

import numpy as np


def add_exit(before, deferred, initial_quote, next_near):
    """Map one payment to two existing net-wealth coordinates, without editing face values.

    All functions here keep the worker outside futures. The third trader is
    the residual account. A complex perturbation is retained for derivatives.
    Credit bounds must still be checked on the original debt amounts.
    """
    x, g, value, exit_price = map(
        np.asarray, (before, deferred, initial_quote, next_near)
    )
    if (
        x.ndim != 3
        or x.shape[2] != 27
        or not x.size
        or g.shape != (len(x), 3)
        or value.shape != (len(x),)
        or exit_price.shape != x.shape[:2]
    ):
        raise ValueError("incompatible settlement arrays")
    if any(not np.isfinite(v).all() for v in (x, g, value, exit_price)):
        raise ValueError("non-finite settlement")
    if (
        abs(g.sum(1)).max() > 1e-11
        or np.min(value.real) <= 0
        or np.min(exit_price.real) <= 0
    ):
        raise ValueError("inconsistent holdings or quote")
    flow = (exit_price - value[:, None])[:, :, None] * g[:, None, :]
    after = x.astype(np.result_type(x, flow, float), copy=True)
    after[:, :, 12:14] += flow[:, :, :2]
    if np.max(abs(flow.sum(2))) > 1e-10:
        raise ValueError("nonzero transfer balance")
    return after, flow


def verify_trade(hold, quotes, exits, consumption, gamma, probability, limit):
    """Price takers face a combined absolute position limit across both maturities.

    Inputs are unweighted physical exits and consumption AFTER settlement.
    The probability vector may be folded or expanded, but each branch
    contributes exactly once. The unit test and cash test are separate.
    """
    h, q, y, c, a, p, L = (
        np.asarray(k, dtype=float)
        for k in (hold, quotes, exits, consumption, gamma, probability, limit)
    )
    if (
        h.ndim != 3
        or h.shape[1:] != (3, 2)
        or not h.size
        or q.shape != (len(h), 2)
        or p.ndim != 1
        or not p.size
        or y.shape != (len(h), len(p), 2)
        or c.shape != (len(h), len(p), 3)
        or a.shape != (3,)
        or L.ndim
    ):
        raise ValueError("expected three owners and two contracts")
    if (
        not all(np.isfinite(u).all() for u in (h, q, y, c, a, p, L))
        or min(q.min(), y.min(), c.min(), a.min(), p.min(), L) <= 0
        or abs(p.sum() - 1) > 1e-13
    ):
        raise ValueError("nonpositive value or invalid kernel")
    # Work in log space to avoid underflow when the marginal utility is extreme.
    logw = np.log(p)[None, :, None] - a * np.log(c)
    w = np.exp(logw - logw.max(axis=1, keepdims=True))
    w /= w.sum(axis=1, keepdims=True)
    diff = y - q[:, None, :]
    marginal = np.einsum("nki,nkj->nij", w, diff)
    quantity = abs(h).sum(2)
    gain = np.max(abs(marginal), axis=2) - (marginal * h).sum(2) / L
    vertices = L * np.vstack((np.eye(2), -np.eye(2)))
    direction = vertices[None, None, :, :] - h[:, :, None, :]
    cash = np.einsum("nki,nkj,nivj->niv", w, diff, direction).max(2)
    if not np.isfinite(cash).all() or abs(cash - L * gain).max() > 1e-10:
        raise ArithmeticError("inconsistent vertex gains")
    return {
        "unit": gain,
        "cash": cash,
        "marginal": marginal,
        "net": h.sum(1),
        "headroom": L - quantity,
    }


def issue_direction(
    controls,
    deferred,
    quote,
    near_next,
    next_controls,
    affine,
    response,
    propagate,
    next_allocation,
    conditions,
):
    """Schur step on one chosen face. Not a nonlinear convergence test.

    The 32 current controls, two free deferred positions, quote and eight
    endogenous exit prices form 43 unknowns. Each downstream continuation
    supplies its own affine correction and control derivative w.r.t. state.
    Callbacks must support complex perturbations, with all active sets fixed.

    propagate(v) returns the ordinary transition BEFORE exit cash.
    next_allocation(states, controls) returns a dict including 'forward'.
    conditions(v, g, H, future) returns 29 original and six trading rows.
    """
    v, g, near, future, offset, k = [
        np.asarray(u, dtype=float)
        for u in (controls, deferred, near_next, next_controls, affine, response)
    ]
    if (
        v.shape != (32,)
        or g.shape != (3,)
        or near.shape != (8,)
        or future.shape != (8, 32)
        or offset.shape != future.shape
        or k.shape != (8, 32, 27)
        or np.ndim(quote) != 0
    ):
        raise ValueError("unexpected one-date dimensions")
    if abs(g.sum()) > 1.0e-11 or not all(
        np.all(np.isfinite(u)) for u in (v, g, near, future, offset, k, quote)
    ):
        raise ValueError("nonfinite or imbalanced controls")
    initial = np.r_[v, g[:2], quote, near]
    size = initial.size
    # Last column in the differential system is the child affine shift.
    scale = 1.0e-25
    probe = initial + 1j * scale * np.eye(size + 1, size)
    trial = probe[:, :32]
    held = np.column_stack([probe[:, 32:34], -probe[:, 32:34].sum(1)])
    inherited, _ = add_exit(
        np.asarray(propagate(trial)).reshape(size + 1, 8, 27),
        held,
        probe[:, 34],
        probe[:, 35:],
    )
    change = np.einsum("uas,bus->bua", k, inherited.imag)
    change[-1] += offset * scale
    nxt = next_allocation(
        inherited.reshape(-1, 27), (future + 1j * change).reshape(-1, 32)
    )
    rows = np.asarray(conditions(trial, held, probe[:, 34], nxt))
    if rows.shape != (size + 1, 35):
        raise ValueError("invalid number of root conditions")
    exit_rows = np.asarray(nxt["forward"]).reshape(size + 1, 8) - probe[:, 35:]
    target = np.column_stack([rows, exit_rows])
    if not np.isfinite(target).all():
        raise ArithmeticError("nonfinite issuance rows")
    jac = target[:-1].imag.T / scale
    rhs = target[-1].real + target[-1].imag / scale
    step = np.linalg.solve(jac, -rhs)
    if not np.isfinite(step).all() or abs(jac @ step + rhs).max() > 1.0e-10:
        raise ArithmeticError("unreliable issuance direction")
    return step, jac, rhs
