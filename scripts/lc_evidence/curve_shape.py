"""Pricing restrictions when two exit quotes share the same multiplier on each branch."""

import numpy as np


def slope_interval(prices, selected):
    """Closed lower/upper bounds for the difference of the two revaluations."""
    x = np.asarray(prices, float)
    if (
        x.ndim != 2
        or x.shape[1] != 2
        or len(x) < 2
        or not np.isfinite(x).all()
        or x.min() <= 0
        or not isinstance(selected, (int, np.integer))
        or not 0 <= selected < len(x)
    ):
        raise ValueError("invalid paired exit prices")
    slope = np.log(x[:, 1]) - np.log(x[:, 0])
    return np.array([slope[selected] - slope.max(), slope[selected] - slope.min()])


def parallel_witness(spot, exits, selected, near, realized, returns):
    """Construct one possible price system with a common scale per exit state.

    'near' is today's first delivery. The two revaluations concern today's
    second and third deliveries. The first delivery prices tomorrow's spot.
    A construction requires strict interior support outside the chosen branch.
    Failure is inconclusive. There is no optimality claim for the weights.
    """
    slope_interval(exits, selected)
    x, p, r = (np.asarray(u, float) for u in (exits, spot, returns))
    if (
        not np.isfinite([near, realized]).all()
        or min(near, realized) <= 0
        or p.shape != (len(x),)
        or r.shape != (2,)
        or not np.isfinite(p).all()
        or not np.isfinite(r).all()
        or p.min() <= 0
    ):
        raise ValueError("invalid observation")
    chosen = realized * x[selected] / x[selected, 0]
    initial = chosen * np.exp(-r)
    ratio = x[:, 1] / x[:, 0]
    if not np.isfinite(initial).all() or initial.min() <= 0:
        raise ArithmeticError("invalid initial quotes")
    other = np.flatnonzero(np.arange(len(x)) != selected)

    def mix(z, mean):
        # A strictly positive distribution by mixing uniform and extreme values.
        a, b = int(z.argmin()), int(z.argmax())
        if not z[a] < mean < z[b]:
            return None
        s = 0.5 * min(mean - z[a], z[b] - mean) / (z[b] - z[a])
        w = np.full(len(z), s / len(z))
        w[b] += (mean - s * z.mean() - (1 - s) * z[a]) / (z[b] - z[a])
        w[a] += 1 - w.sum()
        return w if np.all(w > 0) else None

    for j in range(3, 42):
        mass = 2.0 ** (-j)
        rest = initial - mass * chosen
        if rest.min() <= 0:
            continue
        other_w = mix(p[other], (near - mass * p[selected]) / (1 - mass))
        tilt = mix(ratio[other], rest[1] / rest[0])
        if other_w is None or tilt is None:
            continue
        w = np.zeros(len(x))
        w[selected] = mass
        w[other] = other_w * (1 - mass)
        scale = np.zeros(len(x))
        scale[selected] = realized / x[selected, 0]
        scale[other] = tilt * rest[0] / (w[other] * x[other, 0])
        trial = x * scale[:, None]
        if (
            not np.isfinite(trial).all()
            or trial.min() <= 0
            or abs(w.sum() - 1) > 1.0e-12
            or abs(w @ p - near) > 1.0e-10
            or abs(np.log((w @ trial) / initial)).max() > 1.0e-10
        ):
            raise ArithmeticError("inaccurate pricing witness")
        return w, trial

    return None


def ray_segment(points, lower, upper, ratio):
    """Intersect a price ray with the convex hull of next spot and near bounds.

    With two normalized moments, any endpoint is either one vertex on
    the ray or an intersection of a line segment with that ray.
    """
    p, l, u = (np.asarray(v, dtype=float) for v in (points, lower, upper))
    if (
        p.ndim != 1
        or p.shape != l.shape
        or l.shape != u.shape
        or not p.size
        or (l > u).any()
        or not np.isfinite(ratio)
        or not all(np.isfinite(v).all() for v in (p, l, u))
        or min(p.min(), l.min(), ratio) <= 0
    ):
        raise ValueError("invalid price bounds")
    x = np.tile(p, 2)
    d = np.r_[l, u] - ratio * x
    z = x[abs(d) <= 1.0e-13]
    a, b = np.flatnonzero(d > 0), np.flatnonzero(d < 0)
    if len(a) and len(b):
        y = (d[a, None] * x[b] - d[b] * x[a, None]) / (d[a, None] - d[b])
        z = np.r_[z, y.ravel()]
    if not z.size:
        return None
    return z.min(), z.max()


def anchored_rows(spot, ratio, range_pair, chosen, revision, mark):
    """Outer linear inequalities for one level, with a shared two-month quote.

    Returns M,b for Mx<=b. Coordinates are child weights, weighted first
    quotes, realized first quote, parent first quote, parent second quote.
    All coordinates are nonnegative. Caller supplies any inter-date links.
    """
    p, r, y, move = (np.asarray(v, float) for v in (spot, ratio, range_pair, revision))
    n = len(p)
    if (
        p.shape != r.shape
        or p.ndim != 1
        or n < 2
        or not 0 <= chosen < n
        or y.shape != (n, 2)
        or move.shape != (2,)
        or not all(np.isfinite(v).all() for v in (p, r, y, move, mark))
        or min(p.min(), r.min(), y.min()) <= 0
        or np.any(y[:, 0] > y[:, 1])
    ):
        raise ValueError("invalid price level")
    B = np.eye(2 * n + 3)
    w, f = B[:n], B[n : 2 * n]
    x, F, H = B[-3:]
    C = []
    b = []

    def between(vector, l, u):
        C.extend([vector, -vector])
        b.extend([u, -l])

    def point(vector):
        between(vector, 0.0, 0.0)

    between(w.sum(axis=0), 1.0, 1.0)
    point(F - p @ w)
    point(H - f.sum(axis=0))
    for j in range(n):
        l, u = y[j]
        C.extend([f[j] - u * w[j], l * w[j] - f[j]])
        b.extend([0.0, 0.0])
    lo, hi = y[chosen]
    between(x, lo, hi)
    # Convex outer bounds of f_i = w_i x, over [0,1] times [lo,hi].
    C.extend([x + hi * w[chosen] - f[chosen], f[chosen] - x - lo * w[chosen]])
    b.extend([hi, -lo])
    a, c = mark - 0.01, mark + 0.01
    if mark >= 0:
        a = max(0.0, a)
    if mark <= 0:
        c = min(0.0, c)
    between(x, p[chosen] * np.exp(a), p[chosen] * np.exp(c))
    for value, opening, d in [(x, H, move[0]), (r[chosen] * x, r @ f, move[1])]:
        C.extend(
            [value - np.exp(d + 0.01) * opening, np.exp(d - 0.01) * opening - value]
        )
        b.extend([0.0, 0.0])
    return np.asarray(C), np.asarray(b)


def tilted_min(values, cap):
    """Minimize a conditional expectation under max(w)/min(w) <= cap.

    Probability sums to one along the last axis. Each extreme tilts a
    lowest-value prefix by the common ratio; the untilted case is included.
    """
    x = np.asarray(values, float)
    if (
        not x.ndim
        or not x.shape[-1]
        or not np.isfinite(x).all()
        or np.ndim(cap) != 0
        or not np.isfinite(cap)
        or cap < 1
    ):
        raise ValueError("invalid cap or values")
    n = x.shape[-1]
    cum = np.cumsum(np.sort(x, axis=-1), axis=-1)
    # Positive prices are small here; avoid loss of precision for large caps.
    return np.min(
        (cum[..., -1:] / cap + (1 - 1 / cap) * cum)
        / (n / cap + (1 - 1 / cap) * np.arange(1, n + 1)),
        axis=-1,
    )


def linked_revision(lo, hi, taken, cap):
    """One contract under a common occurrence of its realized exit."""
    a, b = (np.asarray(v, dtype=float) for v in (lo, hi))
    if (
        a.ndim != 1
        or a.shape != b.shape
        or not 0 <= taken < len(a)
        or np.any(a > b)
        or a.min() <= 0
    ):
        raise ValueError("invalid realized interval")
    high = a.copy()
    high[taken] = b[taken]
    low = b.copy()
    low[taken] = a[taken]
    return np.array(
        [
            np.log(a[taken] / -tilted_min(-low, cap)),
            np.log(b[taken] / tilted_min(high, cap)),
        ]
    )
