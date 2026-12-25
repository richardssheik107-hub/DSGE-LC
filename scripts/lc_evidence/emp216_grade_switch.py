"""Post-selection vulnerability checks. National product contrasts do not identify line switching."""

import calendar
import math
from collections import defaultdict
from fractions import Fraction
from pathlib import Path

import numpy as np

from . import emp216_grade_panel as panel
from .emp216_grade_analysis import logged, projection
from .record import ROOT, VERIFY, close, months, mapped, read, require, rows

DESIGN = ROOT / "references/lc_evidence_emp216_grade_switch_20261225.json"
LATE = VERIFY / "lc_evidence_emp_late_20261225.json"
WINDOWS = read(DESIGN)["periods"]
FILES = [DESIGN, LATE, Path(__file__)]


def july(root, p, q):
    """Only this check uses the July outcome. Do not use any July prices."""
    table = root / "工艺延后A"
    cert = read(LATE)["local_sha256"]
    th, hc = [mapped(rows(table / k, cert[k]), "month") for k in ("th_targets.csv", "hc_secondary.csv")]
    t = "2026-07"
    b = next(x for x in panel.source(root.parent / "供给扩张_20261225/转产A/核验", "sc_switch", "bars.csv")
             if x["month"] == t and x["issue"] == "EA20261221")
    require(th[t]["status"] == "paired" and th[t]["issued"][:7] > t, "TH closed month")
    obs = dict(month=t, days=calendar.monthrange(2026, 7)[1], sc=th[t]["sc"], mica=th[t]["mica"],
               salt=th[t]["salt"], smelt=b["smelt"], caustic=b["caustic"], chart_total=b["total"])
    obs["primary"] = sum(float(obs[k]) for k in ("sc", "mica", "salt"))
    u = "2026-06"
    close(float(hc[u]["sc_t"]), float(q[u]["sc"]))
    x = p["wind_HB", u]["spread"] - p["wind_HB", "2026-05"]["spread"]
    y = logged(obs, "smelt") - logged(q[u], "smelt")
    verdict = {}
    for name, delta in (("th", logged(obs, "sc") - logged(q[u], "sc")),
                        ("hc", logged(hc[t], "sc_t") - logged(hc[u], "sc_t"))):
        verdict[name] = int(np.sign(x*(y-delta)))
    return obs, verdict


def frame(p, q, scope, pair):
    calendar0 = months("2023-12", "2026-07")
    for t in months(*WINDOWS[scope]):
        i = calendar0.index(t)
        t0, t1 = calendar0[i-2:i]
        l, r = p[pair, t0], p[pair, t1]
        require(min(l["n"], r["n"]) >= 10 and r["last"][:7] == t1 < t, "Prior pair only")
        b, a = q[t1], q[t]
        d = {k: logged(a, k)-logged(b, k)
             for k in ("days", "primary", "smelt", "sc", "mica", "salt", "caustic", "chart_total")}
        for k in d.keys()-{"days"}:
            d[k] -= d["days"]
        if scope == "compatible":
            require(int(a["rate_compatible"]) == int(b["rate_compatible"]) == 1, "Rate window")
        d["rest"] = (d["mica"]+d["salt"])/2
        d["target"] = d["smelt"] - d["sc"]
        d["mix"] = (d["smelt"]+d["sc"])/2
        d["caustic_sc"] = d["caustic"] - d["sc"]
        d["smelt_caustic"] = d["smelt"] - d["caustic"]
        d["smelt_rest"] = d["smelt"] - d["rest"]
        d["all_sc"] = d["chart_total"] - d["sc"]
        d["domestic"] = None if t == "2026-07" else (
            logged(a, "mine")-logged(b, "mine")-logged(a, "mine_mica")+logged(b, "mine_mica"))
        yield dict(month=t, prior=t1, base=t0, spread=r["spread"]-l["spread"],
                   common=r["common"]-l["common"], **d)


def contrast(table, use_scale):
    """Normalized cross-products use the same residualized relative output norm throughout."""
    def a(k):
        return np.array([r[k] for r in table])

    x = a("spread")
    base = [a("days"), *([a("primary")] if use_scale else [])]
    def fit(y):
        return projection(np.column_stack([y, x, a("common"), *base]))

    rho, e, norms = fit(a("target"))
    out = dict(n=len(table), partial=rho)
    for key in ("smelt", "sc", "caustic", "rest", "mix", "caustic_sc", "smelt_caustic",
                "smelt_rest", "all_sc", "chart_total"):
        out[key] = fit(a(key))[0]
    out["from_smelt"] = float(a("smelt") @ e[:, 1]/np.prod(norms))
    out["minus_sc"] = -float(a("sc") @ e[:, 1]/np.prod(norms))
    # With common controlled the two price contributions would be identical by construction.
    uncond, resid, raw_norm = projection(np.column_stack([a("target"), x, *base]))
    out["prior_to_common"] = uncond
    for key, sign in (("from_d", 1.), ("minus_b", -1.)):
        out[key] = float((x/2+sign*a("common")) @ resid[:, 0]/np.prod(raw_norm))
    close(out["from_smelt"]+out["minus_sc"], rho)
    close(out["from_d"]+out["minus_b"], uncond)
    return out


def timing(table, scope):
    def a(k):
        return np.array([r[k] for r in table])

    dates = np.array([int(r["month"][-2:]) for r in table])
    phase = 2*np.pi*dates/12
    n = len(table)
    y, x, common, days, total = [a(k) for k in ("target", "spread", "common", "days", "primary")]
    base = np.column_stack([y, x, common, days, total])
    cases = {"trend": np.column_stack((base, np.arange(n))),
             "season": np.column_stack((base, np.sin(phase), np.cos(phase))),
             "warm": base[dates > 3],
             "prior_growth": np.column_stack((base[1:], y[:-1]))}
    if scope in ("hydro", "June"):
        cases["month"] = np.column_stack((base, np.eye(12)[dates-1, 1:]))
    if scope != "July":
        cases["mine"] = np.column_stack((base, a("domestic")))
    adjustments = {k: dict(n=len(v), partial=projection(v)[0]) for k, v in cases.items()}
    rotations = [projection(np.column_stack((y, np.roll(x, j), np.roll(common, j), days, total)))[0]
                 for j in range(n)]
    return dict(controls=adjustments, rotations=dict(n=n, own=rotations[0], min_other=min(rotations[1:]),
                max_other=max(rotations[1:]), absolute_as_large=sum(abs(r) >= abs(rotations[0]) for r in rotations)))


def percentile_prices(daily, dates):
    """Identical percentile rules on paired observations only. Widths reproduce equal daily weights."""
    sizes = [len(daily[t]) for t in dates]
    require(min(sizes) >= 10, "Sparse daily menu")
    ends = sorted({Fraction(i, n) for n in set(sizes) for i in range(n+1)})
    weights = np.diff([float(z) for z in ends])
    levels = np.asarray([[daily[t][int(z*n)] for z in ends[:-1]] for n, t in zip(sizes, dates, strict=True)])
    return weights, np.diff(levels, axis=0)


def cubic(y, x, c):
    """For simplex weights, bound partial covariance times the varying common price sum of squares."""
    tensor = ((y @ x)[:, None, None]*(c.T @ c)[None, :, :]
              - (y @ c)[:, None, None]*(c.T @ x)[None, :, :])
    perm = tensor + tensor.transpose(1, 2, 0) + tensor.transpose(2, 0, 1)
    return (perm + perm.swapaxes(0, 1))/6


def by_calendar(table, daily):
    dates = [table[0]["base"], *[r["prior"] for r in table]]
    weights, changes = percentile_prices(daily, dates)
    v = np.asarray([[r[k] for k in ("target", "spread", "common", "days", "primary")] for r in table])
    require(np.max(np.abs(np.einsum("ikj,k->ij", changes, weights)-v[:, 1:3])) < 1.e-10, "Calendar mismatch")
    rho, _, norms = projection(v)
    z = np.column_stack((np.ones(len(v)), v[:, 3:]))
    ortho, _ = np.linalg.qr(z)
    def remove(k):
        return k - ortho @ (ortho.T @ k)
    y, x, c = remove(v[:, 0]), remove(changes[:, :, 0]), remove(changes[:, :, 1])
    denom = float(np.prod(norms)*np.linalg.norm(c @ weights)**2)
    coef = cubic(y, x, c)/denom
    close(float(np.einsum("ijk,i,j,k", coef, weights, weights, weights)), rho)
    rhos = [projection(np.column_stack((v[:, 0], changes[:, i, :], v[:, 3:])))[0]
            for i in range(len(weights))]
    return dict(n_percentiles=len(weights), full=rho, first=rhos[0], last=rhos[-1],
                min=min(rhos), max=max(rhos), nonpositive=sum(v0 <= 0 for v0 in rhos),
                bound_lo=float(coef.min()), bound_hi=float(coef.max()))


def quotes(root, q):
    bank = panel.source(root / "216A", "emp216", "matrix.csv")
    daily = defaultdict(list)
    for r in sorted(bank, key=lambda col: col["day"]):
        t = r["day"][:7]
        if "2023-12" <= t <= "2026-06" and r["D"] and r["B"]:
            d, b = logged(r, "D"), logged(r, "B")
            daily[t].append((d-b, (d+b)/2-logged(q[t], "cpi")))
    return daily


def sensitivity(root, p, q):
    extra, direction = july(root, p, q)
    q = {**q, extra["month"]: extra}
    daily = quotes(root, q)
    summary, trace = {}, []
    for scope in WINDOWS:
        table = list(frame(p, q, scope, "wind_HB"))
        if scope == "July":
            trace = table
        summary[scope] = dict(primary=contrast(table, True), no_total=contrast(table, False),
                              by_date=by_calendar(table, daily), timing=timing(table, scope))
        for pair in ("wind_HB_dw", "dw_HB_wind"):
            common = list(frame(p, q, scope, pair))
            summary[scope][pair] = contrast(common, True)["partial"]
    return dict(post_hoc=summary, extra_direction=direction), trace
