"""Month-aligned changes. Separate common prices, relative prices, volume and calendar effects."""

import math
from collections import defaultdict

import numpy as np
from scipy.stats import rankdata

from .emp216_grade_panel import DATES, PLAN
from .record import close, months, require

W = PLAN["windows"]
EXPONENTS = {
    "grade": {"battery": 1, "industry": -1},
    "sc_contrast": {"sc": 1, "mica": -.5, "salt": -.5},
    "util_sc": {"u_sc": 1, "u_mica": -.5, "u_salt": -.5},
    "mica_salt": {"mica": 1, "salt": -1},
    "util_mica_salt": {"u_mica": 1, "u_salt": -1},
    "smelt_vs_sc": {"smelt": 1, "sc": -1},
}
SHARES = ("battery_share", "sc_share")
SOLO = ("battery", "industry", "sc", "mica", "salt", "u_sc", "u_mica", "u_salt",
        "smelt", "caustic", "hydro_balance")
OUTCOMES = {
    "grade": ["grade", "battery_share", "battery", "industry"],
    "matched": ["sc_contrast", "util_sc", "mica_salt", "util_mica_salt", "sc_share",
                "sc", "mica", "salt", "u_sc", "u_mica", "u_salt"],
    "hydro": ["smelt_vs_sc", "smelt", "caustic"],
    "balance": ["smelt_vs_sc", "hydro_balance"],
}
OUTCOMES["wind"] = OUTCOMES["matched"]


def shift(t, k):
    i = DATES.index(t) - k
    require(0 <= i < len(DATES), "Calendar boundary")
    return DATES[i]


def logged(r, k):
    return math.log(float(r[k]))


def response_level(row, outcome):
    if outcome == "battery_share":
        v = float(row["battery"]) / (float(row["battery"])+float(row["industry"]))
        return v, None, None
    if outcome == "sc_share":
        return float(row["sc"])/float(row["primary"]), None, None
    if outcome in SOLO:
        y = logged(row, outcome)
        if not outcome.startswith("u_"):
            y -= logged(row, "days")
        return y, None, None
    center, low, high = 0., 0., 0.
    for field, w in EXPONENTS[outcome].items():
        val = float(row[field])
        if field == "smelt":
            left, right = row["smelt_low"], row["smelt_high"]
        else:
            half = .5 if field.startswith("u_") else 5.
            left, right = val-half, val+half
        require(0. < left <= val <= right, "Output uncertainty")
        center += w*math.log(val)
        a, b = w*math.log(left), w*math.log(right)
        low, high = low + min(a, b), high + max(a, b)
    return center, low, high


def aligned(prices, output, period, pair, outcome, lag, method="main"):
    dates = months(*W[period])
    if method == "tail":
        require(lag == 1, "Tail lag")
        dates.append(shift(dates[-1], -1))
    scale = "grade_n" if period == "grade" else "primary"
    basis = ("battery", "industry") if period == "grade" else ("sc", "mica", "salt")
    use_total = outcome not in SOLO and method != "no_total"
    data, target, price, touching = [], [], [], []
    exposure, response = {}, {}
    for t in dates:
        if method == "mines" and t == "2023-10":
            continue
        prev = shift(t, 1)
        u = shift(t, lag)
        first = shift(u, 1)
        before, now = output[prev], output[t]
        l, r = prices[pair, first], prices[pair, u]
        minimum = 1 if pair.count("_") >= 2 else (5 if pair.startswith("atk_") else 10)
        require(min(l["n"], r["n"]) >= minimum, "Insufficient pair count")
        require(r["last"][:7] == u and (lag <= 0 or r["last"][:7] < t), "Price look-ahead")
        target.append(t)
        price.append(u)
        touching.append({prev, t, u, first})
        dd = logged(now, "days") - logged(before, "days")
        volume = logged(now, scale) - logged(before, scale) - dd
        if method == "geom":
            volume = sum(logged(now, k)-logged(before, k) for k in basis)/len(basis) - dd
        z = [r["common"] - l["common"], dd]
        if use_total:
            z.append(volume)
        if method == "count":
            z.append(logged(r, "n") - logged(l, "n"))
        if method == "mines":
            z.append(sum(w*(logged(now, k)-logged(before, k)) for w, k in ((1, "mine"), (-1, "mine_mica"))))
        if method in ("grade_axis", "hydroxide_axis"):
            other = "hydroxide_axis" if method == "grade_axis" else "grade_axis"
            z[0] = r["axis_common"]-l["axis_common"]
            z.append(r[other]-l[other])
        key = method if method in ("ratio_of_means", "close_spread", "real_gap",
                                    "grade_axis", "hydroxide_axis") else "spread"
        x = r[key] if method == "level" else r[key] - l[key]
        response[prev] = response_level(before, outcome)
        response[t] = response_level(now, outcome)
        y = response[t][0] - response[prev][0]
        for a, b in ((u, r), (first, l)):
            exposure[a] = (b["spread"], b["low"], b["high"])
        data.append([y, x, *z])
    return dict(a=np.asarray(data), target=target, price=price, touch=touching, x=exposure, y=response)


def projection(a):
    v = a[:, :2]
    z = np.column_stack((np.ones(len(a)), a[:, 2:]))
    params, _, rank, _ = np.linalg.lstsq(z, v, rcond=None)
    require(rank == z.shape[1] and len(a) > rank+2, "Insufficient rank")
    e = v - z @ params
    norms = np.linalg.norm(e, axis=0)
    require(np.min(norms) > 1.e-10, "Constant change")
    return float(e[:, 0] @ e[:, 1] / np.prod(norms)), e, norms


def basic(a):
    rho, e, norms = projection(a)
    variances = np.var(a, axis=0)
    base = 1.-norms[0]**2/(len(a)*variances[0])
    raw = projection(a[:, :2])[0]
    common = projection(a[:, [0, 2, *range(3, a.shape[1])]])[0]
    return dict(n=len(a), raw=raw, rank=projection(rankdata(a[:, :2], axis=0))[0],
                common_given_scale=common, partial=rho,
                base_r2=float(base), extra_r2=float((1-base)*rho**2),
                spread_variation=float(variances[1]/(variances[1]+4*variances[2])))


def influence(time, latent, other_residual, norm):
    """Endpoint bounds on the numerator, expressed in fixed observed norm units."""
    if any(v[1] is None for v in latent.values()):
        return None
    w = defaultdict(float)
    for t, b in zip(time, other_residual, strict=True):
        w[t] += b/norm
        w[shift(t, 1)] -= b/norm
    lo = hi = center = 0.
    for t, weight in w.items():
        a, b, c = latent[t]
        center += weight*a
        lo += min(weight*b, weight*c)
        hi += max(weight*b, weight*c)
    require(lo-1.e-9 <= center <= hi+1.e-9, "Endpoint order")
    return float(center), float(lo), float(hi)


def bounds(record):
    rho, e, norms = projection(record["a"])
    z = dict(x_lo=None, x_hi=None, x_zero=None, y_lo=None, y_hi=None)
    a = influence(record["price"], record["x"], e[:, 0], np.prod(norms))
    b = influence(record["target"], record["y"], e[:, 1], np.prod(norms))
    if a:
        close(rho, a[0])
        z.update(x_lo=a[1], x_hi=a[2])
        if a[1] <= 0 <= a[2]:
            z["x_zero"] = rho/(rho-(a[1] if rho > 0 else a[2])) if rho else 0.
    if b:
        close(rho, b[0])
        z.update(y_lo=b[1], y_hi=b[2])
    return z


def drops(record, key):
    results, details = {}, []
    affected = set.union(*record["touch"])
    seq = months(min(affected), max(affected))
    for width in (1, 3):
        values = []
        for i in range(len(seq)-width+1):
            block = set(seq[i:i+width])
            selected = [j for j, s in enumerate(record["touch"]) if not block.intersection(s)]
            if len(selected) == len(record["target"]):
                continue
            p = projection(record["a"][selected])[0]
            values.append(p)
            details.append(dict(**key, width=width, first=seq[i], n=len(selected), partial=p))
        results[f"drop{width}_lo"] = min(values)
        results[f"drop{width}_hi"] = max(values)
    return results, details


def split(record, period):
    if period in ("balance", "hydro"):
        return dict(before=None, after=None)
    split = "2022-10" if period == "grade" else "2024-04"
    mask = np.array([m <= split for m in record["target"]])
    return dict(before=projection(record["a"][mask])[0], after=projection(record["a"][~mask])[0])
