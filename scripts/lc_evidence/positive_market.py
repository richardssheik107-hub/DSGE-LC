"""Finite competitive planner, exponential marginal benefit and variable cost.
No output floors. With a valid continuation, Q>0 follows from P>0. Entries k range from
0 to n-1 in breadth-first order. Flat continuation uses unit expectations.
Linear continuation is only a diagnostic: inspect its extrapolations.
"""

import math

import numpy as np

from scripts.lc_evidence.continuation_grid import evaluate, interpolate

try:
    from numba import njit, prange
except (
    ImportError
):  # Optional accelerator. Synthetic fixtures also work in NumPy alone.

    def njit(**kwargs):
        return lambda f: f

    prange = range

FLAT = np.zeros((2, 4))


def continuation(s):
    """First-order conditional means, evaluated at the zero-innovation steady state."""
    from scripts.lc_evidence.compact_market import Policy

    policy = Policy(s)
    # State order: prior Q, S, preannounced H, z, c, n, u.
    # H at the child equals the conditional average of child Q.
    cols = [0, 1, 3, 4]
    r = policy.U[0, cols] / (1.0 - policy.U[0, 2])
    p = policy.U[2, cols] + policy.U[2, 2] * r
    return np.stack((r, p))


@njit(cache=True)
def init_exog(x, prm, shocks, n):
    rho, cost_rho, _, _, _, _, _, _, _ = prm
    z = np.empty((n, 4))
    z[0, :] = x[3:]
    for j in range(1, n):
        par = (j - 1) // 16
        b = (j - 1) % 16
        z[j, 0] = rho * z[par, 0] + z[par, 2] + shocks[b, 0]
        z[j, 1] = cost_rho * z[par, 1] + shocks[b, 1]
        z[j, 2] = shocks[b, 2]
        z[j, 3] = shocks[b, 3]
    return z


@njit(cache=True)
def _solve(x, prm, shocks, depth, tail, grid=None):
    _, _, a, beta, al, k, carry, target, _ = prm
    n = (16 ** (depth + 1) - 1) // 15
    cut = (n - 1) // 16
    z = init_exog(x, prm, shocks, n)
    post = np.empty((n - cut, 2))
    for i in range(cut, n):
        for j in range(2):
            post[i - cut, j] = (
                1.0
                - tail[j, 0]
                - target * tail[j, 1]
                + tail[j, 2] * (prm[0] * z[i, 0] + z[i, 2])
                + tail[j, 3] * prm[1] * z[i, 1]
            )
    y = np.zeros((n, 5))
    if grid is not None:
        y[:, 0] = 1.0
        y[:, 1] = target
        center = prm[0] * z[:, 0] + z[:, 2]
        cost = prm[1] * z[:, 1]
    h = np.zeros((n, 9))  # affine response in (al*Qold+k*H, a*Iold) for q, S, price
    flags = np.zeros(n, np.int8)
    w = np.empty(n)
    curv = np.empty(n)
    gap = 1.0 - beta * a
    U0 = 1.0 - (1.0 - a) * target
    for i in range(n):
        w[i] = math.exp(z[i, 0] + z[i, 3] + U0)
        curv[i] = math.exp(z[i, 1]) + al + k + beta * al
        y[i, 2] = max(0.0, U0 + 0.55 * (z[i, 0] + z[i, 3]) - 0.35 * z[i, 1])
    peak = np.inf
    for it in range(32):
        for i in range(n - 1, -1, -1):
            if i >= cut:
                if grid is None:
                    e0, p0 = post[i - cut, 0], post[i - cut, 1]
                    eq, es, pq, ps = tail[0, 0], tail[0, 1], tail[1, 0], tail[1, 1]
                else:
                    q, s = y[i, 0], y[i, 1]
                    e0, p0, eq, es, pq, ps = interpolate(
                        grid[0], grid[1], q, s, center[i], cost[i], grid[2]
                    )
                    e0 -= eq * q + es * s
                    p0 -= pq * q + ps * s
            else:
                aq, bq, cq, ap, bp, cp = 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
                for j in range(i * 16 + 1, i * 16 + 17):
                    aq += h[j, 0]
                    bq += h[j, 1]
                    cq += h[j, 2]
                    ap += h[j, 6]
                    bp += h[j, 7]
                    cp += h[j, 8]
                den = 16.0 - k * bq
                e0, eq, es = aq / den, al * bq / den, a * cq / den
                p0, pq, ps = (
                    (ap + bp * k * e0) / 16.0,
                    bp * (al + k * eq) / 16.0,
                    (a * cp + bp * k * es) / 16.0,
                )
            A, B, C = curv[i] - beta * al * eq, -beta * al * es, -beta * al * e0
            sa = flags[i]
            if sa == 2:  # U=0
                a1, b1, m1, v1, r1 = 1.0, -1.0, 0.0, 0.0, -1.0
            else:
                l = y[i, 2]
                slope = w[i] * math.exp(-l)
                a1, b1, m1, v1, r1 = (
                    A + slope,
                    B - slope,
                    slope * (1.0 + l) - C,
                    1.0,
                    -slope,
                )
            if sa == 1:  # S=0
                a2, b2, m2, v2 = 0.0, 1.0, 0.0, 0.0
            else:
                a2 = A - beta * a * pq
                b2 = B + carry - beta * a * ps
                m2 = carry * target + gap + beta * a * p0 - C
                v2 = 1.0
            D = a1 * b2 - b1 * a2
            h[i, 0] = (m1 * b2 - b1 * m2) / D
            h[i, 1] = (v1 * b2 - b1 * v2) / D
            h[i, 2] = r1 * b2 / D
            h[i, 3] = (a1 * m2 - a2 * m1) / D
            h[i, 4] = (a1 * v2 - a2 * v1) / D
            h[i, 5] = -a2 * r1 / D
            h[i, 6] = A * h[i, 0] + B * h[i, 3] + C
            h[i, 7] = A * h[i, 1] + B * h[i, 4] - 1.0
            h[i, 8] = A * h[i, 2] + B * h[i, 5]
            y[i, 4] = e0 + eq * h[i, 0] + es * h[i, 3]
            z[i, 1] = eq * h[i, 1] + es * h[i, 4]
            z[i, 2] = eq * h[i, 2] + es * h[i, 5]
        for i in range(n):
            if i == 0:
                v, r = al * x[0] + k * x[2], a * x[1]
            else:
                j = (i - 1) // 16
                v, r = al * y[j, 0] + k * y[j, 4], a * y[j, 1]
            q = h[i, 0] + h[i, 1] * v + h[i, 2] * r
            s = h[i, 3] + h[i, 4] * v + h[i, 5] * r
            price = h[i, 6] + h[i, 7] * v + h[i, 8] * r
            y[i, 0] = q
            y[i, 1] = s
            y[i, 2] = q + r - s
            y[i, 3] = price
            y[i, 4] += z[i, 1] * v + z[i, 2] * r
        peak = 0.0
        for i in range(n):
            q, s, u, p, hnext = y[i, 0], y[i, 1], y[i, 2], y[i, 3], y[i, 4]
            if i >= cut:
                if grid is None:
                    eq = post[i - cut, 0] + tail[0, 0] * q + tail[0, 1] * s
                    ep = post[i - cut, 1] + tail[1, 0] * q + tail[1, 1] * s
                else:
                    eq, ep, _, _, _, _ = interpolate(
                        grid[0], grid[1], q, s, center[i], cost[i], grid[2]
                    )
            else:
                eq, ep = 0.0, 0.0
                for j in range(i * 16 + 1, i * 16 + 17):
                    eq += y[j, 0]
                    ep += y[j, 3]
                eq *= 0.0625
                ep *= 0.0625
            ds = p + carry * (s - target) - gap - beta * a * ep
            du = p - w[i] * math.exp(-u)
            prev = (
                (al * x[0] + k * x[2])
                if i == 0
                else (al * y[(i - 1) // 16, 0] + k * y[(i - 1) // 16, 4])
            )
            dq = curv[i] * q - prev - beta * al * eq - p
            peak = max(
                peak, abs(min(ds, s)), abs(min(du, u)), abs(dq), abs(hnext - eq), -q, -p
            )
            if not math.isfinite(q + s + u + p + peak):
                return y, np.inf, it + 1
            flags[i] = 1 if s < ds else (2 if u < du else 0)
        if peak < 2e-11:
            break
    return y, peak, it + 1


@njit(cache=True)
def quotes(y, prm):
    n = len(y)
    t = (n - 1) // 16
    marks = np.full((n, 3), np.nan)
    least = 1.0
    ep0 = 0.0
    b = prm[-1]
    for i in range(t - 1, -1, -1):
        j = 16 * i + 1
        mean = 0.0
        for l in range(j, j + 16):
            mean += y[l, 3] / 16
        if i == 0:
            ep0 = mean
        f = 0.0
        g = 0.0
        h = 0.0
        for l in range(j, j + 16):
            w = 1.0 - b * y[i, 1] * (y[l, 3] - mean)
            least = min(least, w)
            f += w * y[l, 3] / 16
            g += w * marks[l, 0] / 16
            h += w * marks[l, 1] / 16
        marks[i, 0] = f
        if j + 15 < t:
            marks[i, 1] = g
        if (j + 15) * 16 + 16 < t:
            marks[i, 2] = h
    return marks, least, ep0


def one(x, prm, shocks, depth=3, tail=None, *, grid=None):
    """Q, end stocks, use, spot, next plan, followed by residual and iterations."""
    if not isinstance(depth, int) or not 1 <= depth <= 5:
        raise ValueError("supported depths 1 through 5")
    tail = FLAT if tail is None else np.asarray(tail, dtype=float)
    x, prm, shocks = [np.asarray(v, dtype=float) for v in (x, prm, shocks)]
    if any(
        v.shape != d or not np.isfinite(v).all()
        for v, d in zip((x, prm, shocks, tail), [(7,), (9,), (16, 4), (2, 4)])
    ):
        raise ValueError("invalid state, coefficients, shocks or continuation")
    if (
        (x[:3] < 0).any()
        or min(prm[4:]) < 0
        or not (0 < prm[2] <= 1 and 0 < prm[3] < 1 and prm[6] > 0)
    ):
        raise ValueError("invalid physical inputs")
    if grid is not None:
        if tail.any():
            raise ValueError("select one continuation")
        evaluate(grid, np.array([[1.0, prm[7], 0.0, 0.0]]))
    result = _solve(x, prm, shocks, depth, tail, grid)
    y, error, _ = result
    if (
        not np.isfinite(y).all()
        or error > 1e-8
        or min(y[:, 0].min(), y[:, 3].min()) <= 0
    ):
        raise ArithmeticError("invalid finite tree")
    if grid is not None:
        info = audit(x, prm, shocks, depth, y, grid=grid)
        if not np.isfinite(info["peak"]) or info["peak"] > 1e-8:
            raise ArithmeticError("failed grid replay")
    return result


def audit(x, prm, shocks, depth, y, tail=None, *, grid=None):
    """Replay every node from its parent's controls, including zero-use inequalities.

    Report the minimum continuation and minimum state-price density separately.
    Passing residuals alone does not validate either domain.
    """
    if y.shape != ((16 ** (depth + 1) - 1) // 15, 5) or not np.isfinite(y).all():
        raise ValueError("missing nodes or nonfinite controls")
    tail = FLAT if tail is None else np.asarray(tail, float)
    rho, eta, a, beta, al, k, carry, target, risk = prm
    q, s, u, p, h = y.T
    cut = (len(q) - 1) // 16
    prev = np.vstack((np.array([x[:3]]), np.repeat(y[:cut, [0, 1, 4]], 16, axis=0)))
    states = [np.array(x[3:], float)[None, :]]
    for _ in range(depth):
        b = states[-1]
        expectation = np.column_stack(
            (rho * b[:, 0] + b[:, 2], eta * b[:, 1], np.zeros((len(b), 2)))
        )
        states.append((expectation[:, None, :] + shocks[None, :, :]).reshape(-1, 4))
    z, c, n, temp = np.vstack(states).T
    post = np.column_stack((q - 1, s - target, rho * z + n, eta * c))[cut:]
    child = y[1:].reshape(cut, 16, 5)
    if grid is None:
        future = 1.0 + post @ tail.T
    else:
        if tail.any():
            raise ValueError("select one continuation")
        post[:, :2] = y[cut:, :2]
        future = evaluate(grid, post)
    eq, ep = np.vstack((child.mean(1)[:, [0, 3]], future)).T
    dq = (
        np.exp(c) * q
        + al * (q - prev[:, 0])
        + k * (q - prev[:, 2])
        + beta * al * (q - eq)
        - p
    )
    ds = p + carry * (s - target) - (1.0 - beta * a) - beta * a * ep
    du = p - np.exp(z + temp + 1 - (1 - a) * target - u)
    ledger = q + a * prev[:, 1] - u - s
    residuals = np.column_stack(
        (
            ledger,
            h - eq,
            np.minimum(dq, q),
            np.minimum(ds, s),
            np.minimum(du, u),
            dq * q,
            ds * s,
            du * u,
        )
    )
    kernel = 1.0 - risk * s[:cut, None] * (child[:, :, 3] - ep[:cut, None])
    return {
        "peak": float(abs(residuals).max()),
        "min_price": float(p.min()),
        "min_output": float(q.min()),
        "min_stock": float(s.min()),
        "min_use": float(u.min()),
        "future_min": float(min(eq[cut:].min(), ep[cut:].min())),
        "density_min": float(kernel.min()),
        "normalization": float(abs(kernel.mean(1) - 1).max()),
    }


def settings(s, sd):
    from scripts.lc_evidence.compact_market import SIGNS

    if s.curvature != 1 or s.slope != 1 or s.release != 1:
        raise ValueError("benchmark specification")
    prm = np.array(
        [
            s.rho,
            s.cost_rho,
            s.survive,
            s.beta,
            s.adjust,
            s.k,
            s.carry,
            s.target,
            s.risk * s.hedge,
        ]
    )
    sd = np.asarray(sd, dtype=float)
    if sd.shape != (4,) or not np.isfinite(sd).all() or np.min(sd) < 0:
        raise ValueError("four nonnegative shock scales required")
    return prm, SIGNS * sd


@njit(cache=True)
def roll(x, root, shock, prm):
    return np.array(
        [
            root[0],
            root[1],
            root[4],
            prm[0] * x[3] + x[5] + shock[0],
            prm[1] * x[4] + shock[1],
            shock[2],
            shock[3],
        ]
    )


@njit(cache=True, parallel=True)
def _simulate(prm, shocks, tape, depth, first):
    """Native quantities, shocks consumed once, full tree even near corners."""
    n, t = tape.shape
    levels = np.full((n, t - first, 14), np.nan)
    inputs = np.full((n, t - first, 7), np.nan)
    status = np.zeros((n, 8))
    for i in prange(n):
        v = np.zeros(7)
        v[0] = 1.0
        v[1] = prm[7]
        v[2] = 1.0
        root = np.ones(5)
        root[1] = prm[7]
        peak = 0.0
        it = 0
        minp = 1.0
        minq = 1.0
        least = 1.0
        for j in range(t):
            v = roll(v, root, shocks[tape[i, j]], prm)
            y, r, l = _solve(v, prm, shocks, depth, FLAT)
            peak = max(r, peak)
            it = max(it, l)
            root = y[0, :]
            minp = min(minp, y[:, 3].min())
            minq = min(minq, y[:, 0].min())
            if peak > 1.0e-8 or not math.isfinite(peak) or minp <= 0 or minq <= 0:
                status[i, 5] = j + 1
                break
            if j >= first:
                f, w, e = quotes(y, prm)
                least = min(least, w)
                levels[i, j - first, :] = np.array(
                    [
                        root[3],
                        root[0],
                        root[1],
                        root[4],
                        root[2],
                        f[0, 0],
                        f[0, 1],
                        f[0, 2],
                        e,
                        e - f[0, 0],
                        w,
                        r,
                        l * 1.0,
                        y[:, 1].min(),
                    ]
                )
                inputs[i, j - first, :] = v
            status[i, 6] += l
            status[i, 7] += 1
        status[i, 0] = peak
        status[i, 1] = it
        status[i, 2] = minp
        status[i, 3] = minq
        status[i, 4] = least
    return levels, inputs, status


def simulate(prm, shocks, tape, depth, first):
    """Run full equal-depth restarts and return statuses. No path deletion.

    Status columns: residual peak, max iterations, smallest price and output,
    minimum scored density, first failed step (1-based, 0=none), sum of
    Newton iterations, and number of processed dates. Use only supported
    tenors. The restarted law is not an infinite-horizon solution.
    """
    if (
        not isinstance(depth, int)
        or not 3 <= depth <= 5
        or tape.ndim != 2
        or not tape.size
    ):
        raise ValueError("broadcast shape or horizon")
    if (
        tape.dtype.kind not in "iu"
        or tape.min() < 0
        or tape.max() > 15
        or not 0 <= first < tape.shape[1]
    ):
        raise ValueError("invalid innovations or burn-in")
    if (
        prm.shape != (9,)
        or shocks.shape != (16, 4)
        or not (np.isfinite(prm).all() and np.isfinite(shocks).all())
    ):
        raise ValueError("invalid coefficients or shocks")
    return _simulate(prm, shocks, tape, depth, first)
