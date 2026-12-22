"""Finite-calendar moment calculations and checkable envelopes for section 138."""

import numpy as np
from scipy.optimize import linprog

from . import availability_mix as mix
from . import availability_mix_geometry as geom
from .record import close, require

PP, QQ, RR, PQ, PB = range(5)
KEYS = [mix.P, mix.Q, mix.R, mix.PQ, mix.PB]
TOL, GUARD = geom.TOL, geom.GUARD


def masks(n):
    """Index changes by original dates. Interior level i hits changes i-1 and i."""
    require(n >= 4, "Not enough months")
    return [()] + [(i,) for i in range(n)] + [(i-1, i) for i in range(1, n)]


def kept(n, omit):
    require(tuple(omit) in masks(n), "Invalid omission")
    return [i for i in range(n) if i not in omit]


def responses(raw):
    """Rows retain their original innovation month even when an observation is missing."""
    require(raw.shape == (69, 13, 52) and np.isfinite(raw).all() and
            abs(raw[:, :, 3]).max() < 1.e-12, "Unusable raw responses")
    g = np.concatenate([raw[:, :, :3], mix.PLAN["availability_scale"]*raw[:, :, 4:]], axis=2)
    require(mix.PLAN["calendar"] == {"short": [53, 64], "extended": [53, 68]}, "Timeline")
    ages = np.arange(53, 68)[:, None] - np.arange(69)

    def at(i, offset=0):
        k = ages + offset
        return np.where((k >= 0)[:, :, None], g[k, i], 0.)

    def change(i):
        return at(i)-at(i, -1)

    return np.stack([change(0), change(1), change(11)-change(10), at(4)-at(0)])


def moments(x, n, omit):
    z = x[:, kept(n, omit)]
    z = z - z.mean(axis=1, keepdims=True)
    pairs = [(0, 0), (1, 1), (2, 2), (0, 1), (0, 3)]
    g = np.stack([np.einsum("tak,tak->k", z[i], z[j]) for i, j in pairs], axis=1)
    g /= z.shape[1]-1
    require(np.isfinite(g).all() and (g[:, :3] > 0).all(), "Degenerate moments")
    return g


def solve(c, **kwargs):
    # Honor the scheduler already initialized by other users of HiGHS in this process.
    return linprog(c, method="highs-ds", options=geom.OPT, **kwargs)


def thresholds(h):
    """Quantity scale above which pq>=0 fails, below which pb>=0 fails."""
    out = {}
    for key, col, sign in [("cap", PQ, 1.), ("floor", PB, -1.)]:
        obj = sign*h[:, QQ]
        a = h[:, col]
        v = solve(-obj, A_eq=np.ones((1, len(a))), b_eq=[1.], A_ub=-a[None], b_ub=[0.])
        require(v.success, "Threshold solve")
        cert = dict(w=geom.simplex(v.x), e=[], h=np.maximum(-v.ineqlin.marginals, 0.).tolist())
        cert["upper"] = geom.support_check(obj, [], [a], cert)
        out[key] = cert
    return out


def verify(h, target, cert, rho=None):
    """Each failed scale must have a separating linear combination. The joint sign
    score is max_w min(pq/Hq,pb), at both observed scales. Only its sign matters.
    pq and pb here are covariances divided by the model price variance.
    """
    q2, r2, denom = target
    eq = [h[:, QQ]-q2, h[:, RR]-r2]
    c = h[:, PQ]/denom
    b = h[:, PB]
    out = dict(q=None, qr=None, joint=None)
    if rho is not None:
        out["matched"] = None
    for i, key in enumerate(["q", "qr"], 1):
        out[key] = conditional_check(c, eq[:i], cert[key])
        if out[key] is None:
            require(list(cert) == ["q", "qr"][:i], "Unexpected witness")
            return out
    require(out["qr"] <= out["q"] + TOL and list(cert) == list(out), "Nested conditions")
    score = cert["joint"]
    x, z = geom.weights(score["w"], len(c)), geom.weights(score["z"], 2)
    require(abs(np.array(eq)@x).max() < TOL, "Joint scale witness")
    m = np.stack([c, b])
    lower = min(m@x)-GUARD
    upper = max(z@m + np.array(score["e"])@np.array(eq))+GUARD
    require(0. <= upper-lower < TOL and upper <= out["qr"]+TOL, "Joint sign gap")
    out["joint"] = float(upper)
    if rho is not None:
        out["matched"] = conditional_check(b, [*eq, c-rho], cert["matched"])
        if out["matched"] is not None:
            require(rho <= out["qr"]+TOL and min(rho, out["matched"]) <= upper+TOL,
                    "Conditional support")
    return out


def conditional_check(obj, eq, cert):
    if "separator" in cert:
        a = np.r_[np.array(eq), -np.array(eq)]
        y = geom.weights(cert["separator"], len(a))
        require(max(y@a) + GUARD < 0., "False infeasibility")
        return None
    return geom.support_check(obj, eq, [], cert)


def conditional(obj, eq):
    e = np.vstack([np.ones(len(obj)), *eq])
    v = solve(-obj, A_eq=e, b_eq=np.r_[1., np.zeros(len(eq))])
    if v.success:
        return dict(w=geom.simplex(v.x), e=v.eqlin.marginals[1:].tolist(), h=[])
    require(v.status == 2, "Unexpected solver failure")
    # Find y>=0, sum y = 1, max_j (y'A)_j < 0. Check this separately.
    a = np.r_[np.array(eq), -np.array(eq)]
    k = len(a)
    w = solve(np.r_[np.zeros(k), 1.], A_ub=np.c_[a.T, -np.ones(len(obj))],
              b_ub=np.zeros(len(obj)), A_eq=np.r_[np.ones(k), 0.][None], b_eq=[1.],
              bounds=[(0., None)]*k+[(None, None)])
    require(w.success, "Missing separator")
    return {"separator": geom.simplex(w.x[:-1])}


def supports(h, target, rho=None):
    q2, r2, denom = target
    require(denom > 0. and r2 > 0., "Undefined target denominator")
    eq = np.stack([h[:, QQ]-q2, h[:, RR]-r2])
    c, b = h[:, PQ]/denom, h[:, PB]
    e, rhs = np.vstack([np.ones(len(h)), eq]), np.array([1., 0., 0.])
    cert = {}
    for i, key in enumerate(["q", "qr"], 1):
        cert[key] = conditional(c, eq[:i])
        if "separator" in cert[key]:
            return cert, verify(h, target, cert, rho)
    z = solve(np.r_[np.zeros(len(h)), -1.], A_ub=np.c_[-np.stack([c, b]), np.ones(2)],
              b_ub=[0., 0.], A_eq=np.c_[e, np.zeros(3)], b_eq=rhs,
              bounds=[(0., None)]*len(h)+[(None, None)])
    require(z.success, "Joint sign solve")
    cert["joint"] = dict(w=geom.simplex(z.x[:-1]), e=z.eqlin.marginals[1:].tolist(),
                         z=geom.simplex(-z.ineqlin.marginals))
    if rho is not None:
        cert["matched"] = conditional(b, [*eq, c-rho])
    return cert, verify(h, target, cert, rho)


def cross(short, long):
    """Same primitive variances across windows. The optimizers can vary by diagnostic."""
    out, cert = {}, {}
    for key, i in [("p", PP), ("q", QQ), ("r", RR)]:
        sd = np.sqrt(short[:, i]/long[:, i])
        out[key] = [float(min(sd)-GUARD), float(max(sd)+GUARD)]
    for key, i in [("Hq", QQ), ("Hr", RR)]:
        a, b = short[:, PP], short[:, i]
        c, d = long[:, PP], long[:, i]
        f, g = geom.time_bound(a, b, c, d), geom.time_bound(c, d, a, b)
        cert[key] = dict(high=f, inverse=g)
        out[key] = [1./g["upper"], f["upper"]]
    return out, cert


def check_full(mat, thresholds_by_case, raw, original):
    """All seven cases at the original, untrimmed measurement."""
    ref = mix.bounds(original)
    x = np.asarray(original["moments"])[:, KEYS]
    close(float(np.max(abs(mat/x-1.))), 0., 1.e-8)
    for k, parent in [("cap", "break_same_direction_any"),
                      ("floor", "break_positive_spread_any")]:
        close(thresholds_by_case[k], ref[parent], 1.e-9)
    for k, parent in [("q", "total_pq_high"), ("qr", "total_relative_pq_high")]:
        close(raw[k], ref[parent], 1.e-8)
