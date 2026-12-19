"""Exact interval and monthly checks for pre-feeding with no reuse of a batch."""

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy.optimize import linprog

from .feed_window_sources import PLAN
from .record import close, require

TOL = PLAN["tolerance_scaled"]


@dataclass(frozen=True)
class Ledger:
    output: np.ndarray
    load: np.ndarray
    net: np.ndarray
    fixed: np.ndarray
    optional: np.ndarray
    survival: float

    def __post_init__(self):
        n = len(self.load)
        require(n >= 2 and self.output.shape == self.load.shape == self.net.shape == (n,),
                "Aligned months")
        require(self.fixed.shape == (n + 1,) and self.optional.ndim == 2
                and self.optional.shape[0] == n + 1, "Opening and closing stocks")
        for v in (self.output, self.load, self.net, self.fixed, self.optional):
            require(np.isfinite(v).all() and np.all(v >= 0), "Physical support")
        require(min(self.net) > 0 and min(self.load) > 0 and 0 < self.survival <= 1,
                "Positive net profile and product load")

    def resource(self, x):
        return self.survival * x[:-1] - x[1:]


@lru_cache(maxsize=4)
def intervals(n):
    start, end = np.triu_indices(n)
    mask = (np.arange(n) >= start[:, None]) & (np.arange(n) <= end[:, None])
    return start, end, mask.astype(float)


def _lp(cost, A, rhs):
    # All coordinates are nonnegative and all but the last lie in [0,1].
    options = {"primal_feasibility_tolerance": PLAN["solver_feasibility"],
               "dual_feasibility_tolerance": PLAN["solver_feasibility"]}
    result = linprog(cost, A_ub=A, b_ub=rhs, bounds=[(0., 1.)] * (len(cost) - 1) + [(0., None)],
                         method="highs", options=options)
    require(result.success, "Allocation optimization: " + result.message)
    x = result.x
    mult = result.ineqlin.marginals
    lower, upper = result.lower.marginals, result.upper.marginals
    err = max(np.max(A @ x - rhs), np.max(-x), np.max(x[:-1] - 1, initial=0.),
              np.max(mult), np.max(-lower), np.max(upper), abs(upper[-1]),
              np.max(abs(cost - A.T @ mult - lower - upper)),
              abs(cost @ x - rhs @ mult - upper[:-1].sum()))
    require(err < TOL, "Primal and dual feasibility or gap")
    return x, float(err), mult


def _eligible(load, one, two):
    require(load.shape == one.shape == two.shape and np.all((0 <= two) & (two <= one) & (one <= load)),
            "Nested early-input eligibility")


def allocate(supply, load, one, two, initial):
    """Independent earliest-deadline reconstruction, splitting only divisible tonnes.

    The three disjoint classes can be fed at most zero, one and two months
    before completion. Period -1 pools all eligible pre-sample work.
    """
    _eligible(load, one, two)
    n = len(load)
    scale = float(max(load))
    require(len(supply) == n and np.isfinite(supply).all() and np.isfinite(initial)
            and min(min(supply), initial) >= -TOL * scale, "Negative resources")
    remaining = np.column_stack((load - one, one - two, two)).astype(float)
    allocation = np.zeros((n + 1, n))
    for slot, quantity in enumerate(np.r_[initial, supply]):
        t = slot - 1
        for job in range(max(0, t), min(t + 3, n)):
            for group in range(job - t, 3):
                use = min(max(0., quantity), remaining[job, group])
                allocation[slot, job] += use
                remaining[job, group] -= use
                quantity -= use
    daily = allocation[1:].sum(axis=1)
    advance = np.triu(allocation, 0).sum(axis=0)
    second = np.triu(allocation, 1).sum(axis=0)
    # Opening slot serves both July and August. It is one month before
    # July and two before August. No job after August may use this slot.
    rem = np.max(remaining)
    err = max(rem, np.max(abs(allocation.sum(axis=0) - load)), np.max(daily - supply),
              allocation[0].sum() - initial, np.max(advance - one), np.max(second - two),
              np.max(np.triu(allocation, 2)), np.max(np.tril(allocation, -2))) / scale
    require(err < TOL, "Independent schedule failed")
    return allocation, float(err)


def direct(m, one, two, objective):
    """Independent LP in shares of each cohort pre-fed and monthly flows."""
    n = len(m.load)
    p = m.optional.shape[1]
    t = np.arange(n)
    y, z = p + t, p + n + t
    A = np.zeros((3 * n + 1, p + 2 * n + 1))
    rhs = np.zeros(len(A))
    scale = float(max(m.load))
    A[:n, :p] = -m.resource(m.optional) / scale
    A[t, y] = A[t, z] = -m.load / scale
    A[t[:-1], y[1:]] = m.load[1:] / scale
    A[t[:-2], z[2:]] = m.load[2:] / scale
    rhs[:n] = (m.output + m.resource(m.fixed) - m.load) / scale
    A[n + t, y] = A[n + t, z] = A[2 * n + t, z] = 1.
    rhs[n:2*n], rhs[2*n:3*n] = one / m.load, two / m.load
    if objective == "trade":
        A[:n, -1] = -m.net / scale
    elif objective == "second":
        A[2*n:3*n, -1] = -1.
        rhs[2*n:3*n] = 0.
    elif objective == "opening":
        A[-1, y[0]] = A[-1, z[0]] = m.load[0] / scale
        A[-1, z[1]] = m.load[1] / scale
        A[-1, -1] = -sum(m.load[:2]) / scale
    else:
        raise ValueError("Unknown restriction")
    cost = np.zeros(A.shape[1])
    cost[-1] = 1.
    x, err, _ = _lp(cost, A, rhs)
    return float(x[-1]), err


def solve(m, one, two, objective="trade", diagnose=False):
    """Eliminate dated allocations using all contiguous calendar intervals.

    A completion at i can draw up to one[i] from before i. A completion
    at i+1 can draw up to two[i+1] from before i. No later completion can.
    For the opening test add every prefix constraint with one common cap.
    """
    n = len(m.load)
    _eligible(m.load, one, two)
    if objective != "trade":
        require(np.array_equal(one, m.load) and np.array_equal(two, m.load),
                "Minima defined only within the complete two-month window")
    i, j, mask = intervals(n)
    scale = float(max(m.load))
    supply = m.output + m.resource(m.fixed)
    features = m.resource(m.optional)
    offset = mask @ (supply - m.load)
    rhs = offset + one[i]
    following = np.r_[two[1:], 0.][i] * (j > i)
    if objective != "second":
        rhs = rhs + following
    if objective == "trade":
        factor = mask @ m.net
    elif objective == "second":
        factor = following
    elif objective == "opening":
        rhs = np.r_[rhs, offset[i == 0]]
        mask = np.vstack((mask, mask[i == 0]))
        factor = np.r_[np.zeros(len(i)), np.full(n, sum(m.load[:2]))]
    else:
        raise ValueError("Unknown restriction")
    A = -np.column_stack((mask @ features, factor)) / scale
    rhs = rhs / scale
    cost = np.zeros(A.shape[1])
    cost[-1] = 1.
    x, err, mult = _lp(cost, A, rhs)
    value = float(x[-1])
    if objective != "trade":
        require(value <= 1. + TOL, "Cannot meet all loads with no net supply")
    stock = m.fixed + m.optional @ x[:-1]
    supply = m.output + m.resource(stock) + (m.net * value if objective == "trade" else 0.)
    limit = sum(m.load[:2]) * (value if objective == "opening" else 1.)
    cap2 = (two * min(1., value)) if objective == "second" else two
    schedule, flow_err = allocate(supply, m.load, one, cap2, limit)
    verify, gap = direct(m, one, two, objective)
    close(value, verify, TOL)
    info = dict(value=value, error=max(err, flow_err, gap, abs(value - verify)),
                stock=stock, weights=x[:-1], available=supply, schedule=schedule)
    if objective == "second":
        info["support"] = [(int(i[v]), int(j[v])) for v in np.flatnonzero(mult < -TOL)]
    if objective == "trade" and diagnose:
        # A single interval can contradict all choices of time-invariant
        # stock shares. Other failures need mutually incompatible intervals.
        best = rhs - np.minimum(A[:, :-1], 0.).sum(axis=1)
        worst = int(np.argmin(best))
        lone = np.flatnonzero(best < -TOL)
        if len(lone):
            earliest = min(lone, key=lambda v: (j[v], -i[v]))
            info["first_interval"] = (int(i[earliest]), int(j[earliest]))
            info["worst_interval"] = (int(i[worst]), int(j[worst]))
            info["deficit"] = float(-best[worst] * scale)
        if value > TOL:
            lo, hi = -1, n - 1
            while hi - lo > 1:
                k = (lo + hi) // 2
                subset = j <= k
                z, _, _ = _lp(cost, A[subset], rhs[subset])
                if z[-1] > TOL:
                    hi = k
                else:
                    lo = k
            info["first_bad"] = hi
            require(not len(lone) or hi <= j[earliest], "Prefix before isolated failure")
        info["support"] = [(int(i[v]), int(j[v])) for v in np.flatnonzero(mult < -TOL)]
    return info

def free_addition(m, one):
    """Smallest aggregate nonnegative deliveries without a prescribed net profile.

    For the one-month maximum lead the cumulative deficit of each interval
    can be offset by any deliveries in that interval. A same-month purchase
    of every load with zero optional stock costs at most sum(load), as the
    fixed-stock baseline is nonnegative. Thus bounding each separate extra
    flow by this amount never rules out a minimum.
    """
    _eligible(m.load, one, np.zeros_like(one))
    scale = float(sum(m.load))
    base = m.output + m.resource(m.fixed)
    require(min(base) >= 0, "Feasible upper bound on relief")
    i, j, mask = intervals(len(one))
    A = -np.column_stack((mask @ m.resource(m.optional) / scale, mask))
    rhs = (mask @ (base - m.load) + one[i]) / scale
    cost = np.r_[np.zeros(m.optional.shape[1]), np.ones(len(one))]
    x, err, dual = _lp(cost, A, rhs)
    choices = x[:m.optional.shape[1]]
    inv = m.fixed + m.optional @ choices
    domestic = m.output + m.resource(inv)
    # For fixed stocks, buy no earlier than unavoidable. Earlier purchases
    # only pre-feed later output and can instead be made upon completion.
    carry = float(one[0])
    purchases = []
    for t, load in enumerate(m.load):
        net = carry + domestic[t] - load
        purchases.append(max(0., -net))
        cap = one[t+1] if t + 1 < len(one) else 0.
        carry = min(cap, max(0., net))
    extra = np.array(purchases)
    gap = abs(sum(extra) / scale - cost @ x)
    require(gap < TOL, "Direct deficit replay")
    supply = domestic + extra
    schedule, residual = allocate(supply, m.load, one, np.zeros_like(one), one[0])
    return dict(stock=inv, available=supply, schedule=schedule, additions=extra,
                value=float(sum(extra)), weights=choices, error=max(err, float(gap), residual),
                support=[(int(i[v]), int(j[v])) for v in np.flatnonzero(dual < -TOL)])

def min_spread(m, one):
    """Smallest all-month range of an otherwise flexible survey share."""
    n = len(m.load)
    require(m.optional.shape == (n+1, n+1) and np.array_equal(m.optional, np.diag(m.optional.diagonal()))
            and not np.any(m.fixed), "Independent monthly survey shares")
    i, _, mask = intervals(n)
    scale = float(max(m.load))
    A = np.zeros((len(i) + 2 * (n + 1), n+3))
    A[:len(i), :n+1] = -mask @ m.resource(m.optional) / scale
    t = np.arange(n+1)
    A[len(i)+t, t] = -1.
    A[len(i)+t, -2] = 1.
    A[len(i)+n+1+t, t] = 1.
    A[len(i)+n+1+t, -2:] = -1.
    rhs = np.r_[(mask @ (m.output - m.load) + one[i]) / scale, np.zeros(2*n+2)]
    x, err, _ = _lp(np.r_[np.zeros(n+2), 1.], A, rhs)
    shares = x[:n+1]
    close(np.ptp(shares), x[-1], TOL)
    stock = m.optional @ shares
    available = m.output + m.resource(stock)
    work, gap = allocate(available, m.load, one, np.zeros_like(one), one[0])
    return dict(stock=stock, available=available, schedule=work, error=max(err, gap),
                value=float(x[-1]), weights=shares)
