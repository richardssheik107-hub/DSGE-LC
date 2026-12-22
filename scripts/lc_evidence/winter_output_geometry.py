"""Section 142. Match residualization in the data and all original response columns."""
from itertools import product

import numpy as np

from . import month_sensitivity as ms
from . import winter_output_sources as src
from .record import close, read, require

mix = ms.mix
N = 11
TOL = 1.e-7
GUARD = 1.e-9
WINDOW = np.eye(N)[:, src.JFM]
DIFF = np.diff(np.eye(N+1), axis=0)
LEVEL = DIFF[:, src.JFM+1]
DESIGNS = dict(whole=WINDOW[:, :0], jan_feb_levels=LEVEL[:, :2],
               q1_changes=WINDOW, q1_levels=LEVEL)


def projection(design):
    """Annihilate a common intercept plus the designated calendar contrasts."""
    b = DESIGNS[design]
    a = np.column_stack([np.ones(N), b])
    z = np.eye(N)-a@np.linalg.solve(a.T@a, a.T)
    require(max(abs(z-z.T).max(), abs(z@z-z).max(), abs(z@a).max()) < 1.e-12, "Calendar projection")
    return z


def subtract(x, design):
    """Independent check with explicit block means. Leading dimension is month."""
    z = x.copy()
    if design == "q1_changes":
        z[src.JFM] = np.delete(x, src.JFM, axis=0).mean(axis=0)
    elif design != "whole":
        require(design in ("jan_feb_levels", "q1_levels"), "Unknown calendar")
        idx = src.JFM if design == "jan_feb_levels" else np.r_[src.JFM, src.JFM[-1]+1]
        z[idx] = x[idx].mean(axis=0)
    return z-z.mean(axis=0)


def historical():
    """Reference ratios of second moments for each unchanged model and innovation."""
    a = read(mix.OUT)["cases"]
    blocks = []
    for name in mix.CASES:
        f = np.array(a[name]["periods"]["short"]["moments"])[:, [mix.P, mix.Q, mix.PQ]]
        require(f.shape == (51, 3) and (f[:, 0] > 0.).all(), "Reference orientation")
        blocks.append(f[:, 1:]/f[:, :1])
    return np.vstack(blocks)


def columns(folder):
    """Use every message origin, including months suppressed in the observations."""
    require(src.LEVELS == ms.LEVELS[:N+1] and src.JFM.tolist() == [7, 8, 9], "March endpoint")
    raw = mix.archived(folder)
    blocks = {k: [] for k in DESIGNS}
    for name in mix.CASES:
        z = ms.geo.responses(raw[name])[:3, :N]
        for key in DESIGNS:
            v = np.einsum("ij,hjak->hiak", projection(key), z)
            close(abs(v-np.stack([subtract(a, key) for a in z])).max(), 0., 1.e-12)
            pp, qq, pq, rr = [np.einsum("tak,tak->k", v[i], v[j])
                              for i, j in [(0, 0), (1, 1), (0, 1), (2, 2)]]
            require(min(pp) > 0, "Strictly positive price variance")
            blocks[key].append(np.column_stack([qq/pp, pq/pp, rr/pp]))
    arrays = {k: np.vstack(u) for k, u in blocks.items()}
    close(abs(arrays["whole"][:, :2]-historical()).max(), 0., 1.e-10)
    return arrays


def support(mat):
    """The zero-covariance boundary in the pooled outer relaxation, with a dual check."""
    a, b = np.asarray(mat, float).T
    require(np.isfinite(mat).all() and min(a-b*b) > -1e-9 and min(b) < 0 < max(b),
            "Positive semidefinite blocks and both signs")
    i = np.flatnonzero(b > 0)[:, None]
    j = np.flatnonzero(b < 0)[None, :]
    # Maximize the quantity/price variance ratio on the covariance-zero line.
    intercept = (b[i]*a[j]-b[j]*a[i])/(b[i]-b[j])
    s, t = np.unravel_index(intercept.argmax(), intercept.shape)
    u, v = int(i[s, 0]), int(j[0, t])
    weight = float(-b[v]/(b[u]-b[v]))
    slope = float((a[v]-a[u])/(b[u]-b[v]))
    upper = float(max(a+slope*b)+GUARD)
    require(0. < weight < 1. and slope > 0., "Must support the nonnegative-covariance side")
    close(weight*b[u]+(1-weight)*b[v], 0., 1.e-12)
    close(weight*a[u]+(1-weight)*a[v], upper-GUARD, 1.e-11)
    return dict(slope=slope, cap=upper, rows=[u, v], weight=weight)


def certificate(mat):
    require(mat.shape == (len(mix.CASES)*len(mix.SHOCKS), 2), "Full response inventory")
    s = support(mat)
    gap = (s["cap"]-mat[:, 0]-s["slope"]*mat[:, 1]).reshape(len(mix.CASES), -1)
    require(gap.min() >= GUARD*.99, "Separating inequality")
    return dict(**s, min_slack=gap.min(axis=1).tolist())


def score(p, q, cert):
    """Inputs are already projected and centered."""
    pp, qq, pq = p@p, q@q, p@q
    require(pp > 0. and qq > 0. and max(abs(p.sum()), abs(q.sum())) < 1.e-10, "Centered comparison")
    return dict(Hq=float(np.sqrt(qq/pp)), rho=float(pq/np.sqrt(pp*qq)),
                gap=float((qq+cert["slope"]*pq)/pp-cert["cap"]))


def margin(z, p, cert, low, high):
    """Supporting plane to the convex discrepancy, including all level errors."""
    g = 2*z+cert["slope"]*p
    grad = DIFF.T@g/(p@p)
    # low/high are permissible log-level increments relative to this point.
    require(grad.shape == low.shape == high.shape and np.all(low <= high), "Level box")
    return float(np.minimum(grad*low, grad*high).sum())


def box_solution(b, target, upper):
    """Minimize ||target + b u||^2 over [0,upper]. All faces in two dimensions."""
    require(b.shape == (len(target), 2) and np.linalg.matrix_rank(b) == 2 and
            upper.shape == (2,) and np.all(upper > 0.), "Two independent level shifts")
    choices = []
    for state in product([-1, 0, 1], repeat=2):
        free = np.asarray(state) == 0
        u = upper*(np.asarray(state) == 1)
        if free.any():
            u[free] = np.linalg.lstsq(b[:, free], -target-b@u, rcond=None)[0]
        if (u >= 0.).all() and (u <= upper).all():
            choices.append(u)
    return min(choices, key=lambda u: np.linalg.norm(target+b@u))


def holiday(p, q, levels, cert):
    """Allow unequal line losses, up to each month's whole scheduled Spring closure.

    q is daily growth. A line can lose anywhere in [0,H] days independently.
    Total daily rate then lies between Q/D and Q/(D-H). Every interior point
    is attainable by selecting the same fractional loss on all three lines.
    """
    require(levels.shape == (N+1,) and np.all(levels > 3*src.HALF_T), "Positive printed totals")
    length = np.array([src.days(t) for t in src.WINTER[:2]])
    max_loss = np.array(src.holiday_counts("2025")[:2])
    upper = -np.log1p(-max_loss/length)
    allowed = np.zeros(N+1)
    allowed[src.JFM[:2]+1] = upper
    b = LEVEL[:, :2]
    u = box_solution(b, q+.5*cert["slope"]*p, upper)
    shift = np.zeros(N+1)
    shift[src.JFM[:2]+1] = u
    z = q+b@u
    point = score(p, z, cert)
    close(abs(z-q-DIFF@shift).max(), 0., 1.e-13)
    close(margin(z, p, cert, -shift, allowed-shift), 0., 1.e-10)
    # Coherent +/-5 tonnes for all three lines at all 12 dates. No independent
    # marginal-growth perturbations. The tangent bound need not be tight.
    eps = 3*src.HALF_T/levels
    adj = margin(z, p, cert, np.log1p(-eps)-shift, allowed+np.log1p(eps)-shift)
    require(adj <= TOL, "Rounding relaxation")
    return dict(**point, lower_rounded=point["gap"]+adj-GUARD,
                full_break=score(p, q+b@upper, cert), equivalent_days=(-length*np.expm1(-u)).tolist())


def exact(mat, target, record=None):
    """For inconclusive one-sided checks solve separately per design, with and without Hr."""
    require(mat.shape == (len(mix.CASES)*len(mix.SHOCKS), 3), "Case masks")
    result = {}
    for name, a in zip(mix.CASES, np.split(mat, len(mix.CASES))):
        result[name] = {}
        obj = np.zeros(len(a))
        for k, count in [("price_output", 2), ("plus_routes", 3)]:
            eq = (a-target).T[:count]
            proof = ms.geo.conditional(obj, eq) if record is None else record[name][k]
            check = ms.geo.conditional_check(obj, eq, proof)
            if check is not None:
                close(check, 0., TOL)
            result[name][k] = proof
        if "w" in result[name]["price_output"]:
            eq = (a-target).T[:2]
            limit = None if record is None else record[name]["upper_relative"]
            proof = ms.geo.conditional(a[:, 2], eq) if limit is None else limit["certificate"]
            upper = ms.geo.conditional_check(a[:, 2], eq, proof)
            require(upper is not None and upper > 0., "Relative quantity conditional support")
            if limit is not None:
                close(limit["squared"], upper, 1.e-10)
            result[name]["upper_relative"] = dict(squared=upper, certificate=proof)
        if "separator" in result[name]["price_output"]:
            require("separator" in result[name]["plus_routes"], "Constraint nesting")
    return result


def study(parent, data, levels, mats):
    results, detail = {}, []
    p0 = data["p"][:N]
    for k, mat in mats.items():
        s = certificate(mat[:, :2])
        entry = dict(certificate=s, price_clocks=[])
        for i in range(10):
            p = projection(k)@p0[:, i]
            close(abs(p-subtract(p0[:, i], k)).max(), 0., 1.e-12)
            rel = projection(k)@data["r"][:N]
            item = dict(session=i+1, Hr=float(np.linalg.norm(rel)/np.linalg.norm(p)))
            for flow in ("monthly", "intensity"):
                q0 = data["q"][:N]-(data["d"][:N] if flow == "intensity" else 0.)
                q = projection(k)@q0
                close(abs(q-subtract(q0, k)).max(), 0., 1.e-12)
                row = score(p, q, s)
                if k == "whole":
                    reference = parent["windows"]["short"][flow]["whole"][i]
                    close(row["Hq"], reference["Hq"], 1.e-11)
                    close(row["rho"], reference["pq"], 1.e-11)
                    if flow == "intensity":
                        item["holiday"] = holiday(p, q, levels, s)
                if row["gap"] <= TOL:
                    row["proof"] = exact(mat, [row["Hq"]**2, row["rho"]*row["Hq"], item["Hr"]**2])
                item[flow] = row
            entry["price_clocks"].append(item)
        results[k] = entry
        for i, (a, b, c) in enumerate(mat):
            j, r = divmod(i, len(mix.SHOCKS))
            detail.append(dict(contrast=k, design=mix.CASES[j], message=mix.SHOCKS[r], ratio=a, beta=b, relative_squared=c,
                               slack=s["cap"]-a-s["slope"]*b))
    return results, detail
