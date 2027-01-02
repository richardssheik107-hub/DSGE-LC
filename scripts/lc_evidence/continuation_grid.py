"""Conditional next production and spot, with the plan shared by all children.

The grid is ordered as (demand centre, cost centre, output, stocks, moment).
All routines are data-free. Fixed point checks apply to this projection only.
"""

import math

import numpy as np

try:
    from numba import njit, prange
except ImportError:  # optional for small fixtures

    def njit(**kwargs):
        return lambda f: f

    prange = range


@njit(cache=True, inline="always")
def stencil(x, n):
    i = max(0, min(int(x) - 1, n - 4))
    v = x - i
    w0 = -(v - 1) * (v - 2) * (v - 3) / 6
    w1 = v * (v - 2) * (v - 3) * 0.5
    w2 = -v * (v - 1) * (v - 3) * 0.5
    w3 = v * (v - 1) * (v - 2) / 6
    d0 = -(3 * v * v - 12 * v + 11) / 6
    d1 = (3 * v * v - 10 * v + 6) * 0.5
    d2 = -(3 * v * v - 8 * v + 3) * 0.5
    d3 = (3 * v * v - 6 * v + 2) / 6
    return i, (w0, w1, w2, w3), (d0, d1, d2, d3)


@njit(cache=True)
def cubic(A, scale, q, s, z, c):
    nz, nc, nq, ns, _ = A.shape
    i, u, du = stencil(q * scale[0], nq)
    j, v, dv = stencil(s * scale[1], ns)
    k, w, _ = stencil(z * scale[2] + (nz - 1) * 0.5, nz)
    l, r, _ = stencil(c * scale[3] + (nc - 1) * 0.5, nc)
    y0 = 0.0
    y1 = 0.0
    y2 = 0.0
    p0 = 0.0
    p1 = 0.0
    p2 = 0.0
    for a in range(4):
        for b in range(4):
            fac = w[a] * r[b]
            aq = 0.0
            ap = 0.0
            bq = 0.0
            bp = 0.0
            cq = 0.0
            cp = 0.0
            for h in range(4):
                sq = 0.0
                sp = 0.0
                tq = 0.0
                tp = 0.0
                for t in range(4):
                    Q = A[k + a, l + b, i + h, j + t, 0]
                    P = A[k + a, l + b, i + h, j + t, 1]
                    sq += v[t] * Q
                    sp += v[t] * P
                    tq += dv[t] * Q
                    tp += dv[t] * P
                aq += u[h] * sq
                ap += u[h] * sp
                bq += du[h] * sq
                bp += du[h] * sp
                cq += u[h] * tq
                cp += u[h] * tp
            y0 += fac * aq
            p0 += fac * ap
            y1 += fac * bq
            p1 += fac * bp
            y2 += fac * cq
            p2 += fac * cp
    return y0, p0, y1 * scale[0], y2 * scale[1], p1 * scale[0], p2 * scale[1]


@njit(cache=True)
def interpolate(A, scale, q, s, z, c, degree):
    if degree == 1:
        return linear(A, scale, q, s, z, c)
    if degree == 3:
        return cubic(A, scale, q, s, z, c)
    raise ValueError("degree must be one or three")


@njit(cache=True, inline="always")
def split(x, n):
    # Extend the OUTERMOST line for Newton trial values only; signed distances are separately tested at convergence.
    k = min(n - 2, max(0, int(x)))
    return k, x - k


@njit(cache=True)
def linear(A, scale, q, s, z, c):
    nz, nc, nq, ns, _ = A.shape
    i, w = split(q * scale[0], nq)
    j, v = split(s * scale[1], ns)
    k, h = split(z * scale[2] + (nz - 1) * 0.5, nz)
    l, r = split(c * scale[3] + (nc - 1) * 0.5, nc)
    u0 = 0.0
    u1 = 0.0
    u2 = 0.0
    v0 = 0.0
    v1 = 0.0
    v2 = 0.0
    for a in range(2):
        for b in range(2):
            wt = (h if a else 1.0 - h) * (r if b else 1.0 - r)
            for f in range(2):
                base = A[k + a, l + b, i, j, f]
                x = A[k + a, l + b, i + 1, j, f] - base
                y = A[k + a, l + b, i, j + 1, f] - base
                cross = A[k + a, l + b, i + 1, j + 1, f] - base - x - y
                level = wt * (base + x * w + (y + cross * w) * v)
                derq = wt * scale[0] * (x + cross * v)
                ders = wt * scale[1] * (y + cross * w)
                if f == 0:
                    u0 += level
                    u1 += derq
                    u2 += ders
                else:
                    v0 += level
                    v1 += derq
                    v2 += ders
    return u0, v0, u1, u2, v1, v2


@njit(cache=True)
def node(pr, A, scale, degree, q, s, z, c, alprev, kplan, initial_stock, benefit, curv):
    # Substitution Jacobian against the ONLY common precommitted H.
    _rho, _rc, a, beta, al, _k, g, target, _risk = pr
    eq, ep, eqx, eqy, epx, epy = interpolate(A, scale, q, s, z, c, degree)
    u = q + initial_stock - s
    p = curv * q - alprev - kplan - beta * al * eq
    pq = curv - beta * al * eqx
    ps = -beta * al * eqy
    mu = benefit * math.exp(-u)
    ds = p + g * (s - target) - (1 - beta * a) - beta * a * ep
    du = p - mu
    peak = max(abs(min(ds, s)), abs(min(du, u)), max(-q, -p))
    if u < du:
        a1, b1, d1, t1 = 1.0, -1.0, -u, 0.0
    else:
        a1, b1, d1, t1 = pq + mu, ps - mu, -du, 1.0
    if s < ds:
        a2, b2, d2, t2 = 0.0, 1.0, -s, 0.0
    else:
        a2, b2, d2, t2 = pq - beta * a * epx, ps + g - beta * a * epy, -ds, 1.0
    det = a1 * b2 - a2 * b1
    return (
        (d1 * b2 - d2 * b1) / det,
        (d2 * a1 - d1 * a2) / det,
        (t1 * b2 - t2 * b1) / det,
        (t2 * a1 - t1 * a2) / det,
        p,
        peak,
    )


@njit(cache=True, parallel=True)
def update(pr, e, A, scale, prev, degree):
    rho, rc, a, beta, al, k, _g, target, _risk = pr
    nz, nc, nq, ns, _ = A.shape
    out = np.empty_like(A)
    work = np.empty((nz * nc * nq * ns, 16, 2))
    status = np.empty((len(work), 9))
    u0 = 1 - (1 - a) * target
    for idx in prange(len(work)):
        i = idx // (nc * nq * ns)
        j = (idx // (nq * ns)) % nc
        b = (idx // ns) % nq
        d = idx % ns
        z = (i - (nz - 1) * 0.5) / scale[2]
        c = (j - (nc - 1) * 0.5) / scale[3]
        q = b / scale[0]
        s = d / scale[1]
        aux = np.empty((16, 10))
        H = 0.0
        for f in range(16):
            r = prev[idx, f, 0]
            v = prev[idx, f, 1]
            H += r / 16.0
            zh = z + e[f, 0]
            ch = c + e[f, 1]
            aux[f, 0] = rho * zh + e[f, 2]
            aux[f, 1] = rc * ch
            aux[f, 2] = math.exp(zh + e[f, 3] + u0)
            aux[f, 3] = math.exp(ch) + (1 + beta) * al + k
            aux[f, 4] = r
            aux[f, 5] = v
        final = 1e20
        for it in range(25):
            y = 0.0
            z0 = 0.0
            w = 0.0
            val = 0.0
            peak = 0.0
            qlo = 1e6
            qhi = -1e6
            slo = 1e6
            shi = -1e6
            plo = 1e6
            ulo = 1e6
            for f in range(16):
                r = aux[f, 4]
                v = aux[f, 5]
                u0d, v0d, u1, v1, p, err = node(
                    pr,
                    A,
                    scale,
                    degree,
                    r,
                    v,
                    aux[f, 0],
                    aux[f, 1],
                    al * q,
                    k * H,
                    a * s,
                    aux[f, 2],
                    aux[f, 3],
                )
                aux[f, 6] = u0d
                aux[f, 7] = v0d
                aux[f, 8] = u1
                aux[f, 9] = v1
                y += r / 16
                val += p / 16
                z0 += u0d / 16
                w += k * u1 / 16
                peak = max(peak, err)
                qlo = min(qlo, r)
                qhi = max(qhi, r)
                slo = min(slo, v)
                shi = max(shi, v)
                plo = min(plo, p)
                ulo = min(ulo, r + a * s - v)
            final = max(abs(H - y), peak)
            if final < 1e-11 or it == 24:
                break
            h = (y - H + z0) / (1 - w)
            H += h
            for f in range(16):
                aux[f, 4] += aux[f, 6] + k * aux[f, 8] * h
                aux[f, 5] += aux[f, 7] + k * aux[f, 9] * h
        out[i, j, b, d, 0] = y
        out[i, j, b, d, 1] = val
        for f in range(16):
            work[idx, f, 0] = aux[f, 4]
            work[idx, f, 1] = aux[f, 5]
        status[idx, 0] = final
        status[idx, 1] = it + 1
        status[idx, 2] = qlo
        status[idx, 3] = qhi
        status[idx, 4] = slo
        status[idx, 5] = shi
        status[idx, 6] = plo
        status[idx, 7] = ulo
        status[idx, 8] = w
    return out, work, status


def make_grid(prm, shocks, degree=1, refinement=1, iterations=60):
    """Time iteration on an invariant exogenous rectangle and a tested physical box.

    Return the table, grid scales, degree, and the diagnostics. The caller
    must check the last update and domain before using any returned table.
    Status columns are peak residual, iterations, Q min/max, S min/max,
    minimum price, minimum use and plan feedback. No paths are removed.
    """
    p, e = np.asarray(prm, float), np.asarray(shocks, float)
    if (
        p.shape != (9,)
        or e.shape != (16, 4)
        or not np.isfinite(p).all()
        or not np.isfinite(e).all()
        or degree not in (1, 3)
        or refinement not in (1, 2)
        or iterations < 1
        or not (0 < p[0] < 1 and 0 < p[1] < 1 and 0 < p[2] <= 1 and 0 < p[3] < 1)
        or p[4:7].min() <= 0
        or p[7:].min() < 0
    ):
        raise ValueError("invalid grid parameters")
    scale = refinement
    nz, nc, nq, ns = 1 + 12 * scale, 1 + 4 * scale, 1 + 8 * scale, 1 + 6 * scale
    d, c, n, _ = np.max(abs(e), axis=0)
    center = (p[0] * d + n) / (1 - p[0])
    cost = p[1] * c / (1 - p[1])
    if min(center, cost) <= 0:
        raise ValueError("a degenerate axis requires dimension reduction")
    sc = np.array(
        [(nq - 1) / 4, (ns - 1) / 2, (nz - 1) * 0.5 / center, (nc - 1) * 0.5 / cost]
    )
    A = np.ones((nz, nc, nq, ns, 2))
    prev = np.ones((A.size // 2, 16, 2))
    prev[:, :, 1] = p[7]
    steps = []
    for _ in range(iterations):
        B, prev, status = update(p, e, A, sc, prev, degree)
        err = np.max(abs(B - A))
        steps.append(err)
        if (
            not np.isfinite(status).all()
            or not np.isfinite(B).all()
            or np.max(status[:, 0]) > 1e-8
        ):
            raise ArithmeticError("grid node failure")
        A = B
        if err <= 1e-11:
            break
    B, controls, status = update(p, e, A, sc, prev, degree)
    err = np.max(abs(B - A))
    ok = (
        np.isfinite(status).all()
        and np.isfinite(B).all()
        and max(err, status[:, 0].max()) <= 1e-8
        and status[:, [2, 6]].min() > 0
        and status[:, 4].min() >= -1e-10
        and status[:, 7].min() >= -1e-10
        and status[:, 3].max() <= 4
        and status[:, 5].max() <= 2
    )
    return (A, sc, degree), {
        "ok": bool(ok),
        "error": err,
        "steps": steps,
        "controls": controls,
        "status": status,
    }


def evaluate(grid, post):
    """Post rows hold actual Q,S, demand and cost centres. Never clip an extrapolation."""
    table, sc, degree = grid
    post = np.asarray(post, float)
    if (
        degree not in (1, 3)
        or post.ndim != 2
        or post.shape[1] != 4
        or not post.size
        or sc.shape != (4,)
        or table.ndim != 5
        or table.shape[-1] != 2
        or min(table.shape[:4]) < 4
        or not np.isfinite(post).all()
        or not np.isfinite(table).all()
        or not np.isfinite(sc).all()
        or sc.min() <= 0
    ):
        raise ValueError("invalid projection or states")
    pos = post * sc
    extent = np.array(table.shape)[[2, 3, 0, 1]] - 1
    pos[:, 2:] += extent[2:] * 0.5
    if np.min(pos) < -1e-10 or np.max(pos - extent) > 1e-10:
        raise ValueError("outside the continuation grid")
    means = np.array(
        [interpolate(table, sc, q, s, z, c, degree)[:2] for q, s, z, c in post]
    )
    if not np.isfinite(means).all() or means.min() <= 0:
        raise ArithmeticError("projection violates positivity")
    return means
