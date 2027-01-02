"""Sharp contemporaneous delivery bounds, with an unchanged delivery book.

All quantities have a common unit. Input growth intervals are multipliers.
Requires that the entire box respects both fixed obligations and nonnegativity.
No data, calibration or selection of observation days is embedded.
"""

from itertools import product

import numpy as np
from scipy.spatial import ConvexHull


def vertices(bounds):
    """The extreme level vectors from all low/high growth sequences."""
    b = np.asarray(bounds, float)
    if b.ndim != 2 or b.shape[1] != 2 or len(b) not in (2, 3):
        raise ValueError("expected 2 or 3 pairs")
    if not np.isfinite(b).all() or (b[:, 0] <= 0).any() or (b[:, 0] > b[:, 1]).any():
        raise ValueError("invalid multipliers")
    return np.cumprod(list(product(*b)), axis=1)


def envelope(q_band, s_band, start_stock, ship, booked, locked, toll, survive=0.99):
    """Report exact infima under closed bands. Q0=1. No optimality conditions.

    For fixed opening stock r, projection onto shipments is Q + r B.
    Its support planes have normals independent of r>0. The joint radius
    is distance in infinity norm, with a dual certificate and a primal
    witness in shipment space. Retiming imposes zero total change, 2D only.
    """
    q, s = vertices(q_band), vertices(s_band)
    r = np.asarray(start_stock, float)
    if (
        r.ndim != 1
        or not np.isfinite(r).all()
        or (r <= 0).any()
        or not 0 < survive <= 1
    ):
        raise ValueError("invalid opening stock or survival")
    d = q.shape[1]
    if s.shape[1] != d:
        raise ValueError("period mismatch")
    a, x, o, t = (np.asarray(v, float) for v in (ship, booked, locked, toll))
    for v in (a, x, o, t):
        if v.shape != (len(r), d) or not np.isfinite(v).all() or (v < 0).any():
            raise ValueError("check address dimensions and nonnegativity")
    if (a < x).any():
        raise ValueError("booked shipments exceed reference flow")
    b = survive * np.c_[np.ones(len(s)), s[:, :-1]] - s
    gl = q.min(0) + r[:, None] * b.min(0)
    gh = q.max(0) + r[:, None] * b.max(0)
    fl, il, ql = gl - x, r[:, None] * s.min(0) - o, q.min(0) - t
    if min(fl.min(), il.min(), ql.min()) < 0:
        raise ValueError("fixed claims may bind, use the full constrained LP")
    cloud = (q[:, None, :] + b[None, :, :]).reshape(-1, d)
    if np.linalg.matrix_rank(cloud - cloud[0]) < d:
        raise ValueError("lower-dimensional support, use the full LP")
    normals = ConvexHull(cloud).equations[:, :d]
    # Include box normals and (in 3D) normals of edge + box-edge facets.
    axes = np.eye(d)
    if d == 3:
        edges = cloud[ConvexHull(cloud).simplices]
        edges = (edges - np.roll(edges, 1, axis=1)).reshape(-1, 3)
        extra = np.cross(edges[:, None, :], axes[None, :, :]).reshape(-1, 3)
        extra = extra[abs(extra).max(1) > 1e-12]
        normals = np.vstack((normals, extra, -extra))
    normals = np.vstack((normals, axes, -axes))
    normals /= abs(normals).sum(1)[:, None]
    # n.(g-a) <= slack. Distances use ||n||_1=1.
    slack = (normals @ q.T).max(1) + r[:, None] * (normals @ b.T).max(1) - a @ normals.T
    radius = np.maximum(0, -slack.min(1))
    dual = normals[slack.argmin(1)]
    low = q.sum(1).min() + r * b.sum(1).min() - a.sum(1)
    high = q.sum(1).max() + r * b.sum(1).max() - a.sum(1)
    out = {
        "f_min": fl,
        "free_min": il,
        "own_min": ql,
        "lower": gl - a,
        "upper": gh - a,
        "total_low": low,
        "total_high": high,
        "peak": radius,
        "normal": dual,
    }
    if d == 2:
        n, m = normals.T
        # Half-plane intersection with the nearest closed L-infinity square.
        edge = np.sign(dual)
        edge[abs(dual) < 1e-10] = 0
        fixed = -radius[:, None] * edge
        for k in range(2):
            free = edge[:, k] == 0
            if free.any():
                residual = slack[free] - fixed[free] @ normals.T
                w = normals[:, k]
                lower = (residual[:, w < -1e-10] / w[w < -1e-10]).max(1)
                upper = (residual[:, w > 1e-10] / w[w > 1e-10]).min(1)
                fixed[free, k] = np.clip(0.0, lower, upper)
        if (fixed @ normals.T - slack).max() > 1e-10 or abs(
            abs(fixed).max(1) - radius
        ).max() > 1e-10:
            raise ArithmeticError("projection witness failed")
        out["move"] = fixed
        w = n - m
        tlo = (slack[:, w < -1e-10] / w[w < -1e-10]).max(1)
        thi = (slack[:, w > 1e-10] / w[w > 1e-10]).min(1)
        ok = (low <= 0) & (high >= 0)
        if np.any(tlo[ok] > thi[ok] + 1e-10):
            raise ArithmeticError("cannot reconstruct retiming")
        out["retime"] = np.where(ok, np.clip(0.0, tlo, thi), np.nan)
    return out
