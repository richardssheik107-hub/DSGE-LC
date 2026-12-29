"""#892. Conditional recovery bounds after a strictly measured proxy drop."""

from argparse import ArgumentParser
from calendar import monthrange
from itertools import product
from math import ceil, floor, isfinite
from pathlib import Path
import re
import subprocess
from warnings import catch_warnings, filterwarnings

import numpy as np
from scipy.optimize import OptimizeWarning, linprog

from . import dispatch_industry_direct as direct, dispatch_industry_routes as routes
from .dispatch_industry_basis import seal
from .record import ROOT, VERIFY, digest, fingerprints, months, read, require

REG = ROOT / "references/lc_evidence_dispatch_hours_recovery_20261230.json"
PUBLIC = VERIFY / REG.name
TEST = ROOT / "tests/test_lc_dispatch_hours_recovery.py"
SCALE_PUBLIC = VERIFY / routes.REG.name
FILES = list(dict.fromkeys([*direct.FILES, *routes.FILES, SCALE_PUBLIC, REG, TEST, Path(__file__).resolve()]))
FRACTION_ERROR = 5e-7
AMOUNT_ERROR = 1e-3
LEVEL_TOL = 2e-10
ROUTES = ("sc", "mica", "salt")
PARTS = ("train", "holdout", "continuous")
PANELS = {
    "single29": ("2024-03", "2026-07", "2025-09", ROUTES),
    "chart16": ("2024-03", "2025-06", "2024-12", ROUTES[:2]),
    "matching16": ("2024-03", "2025-06", "2024-12", ROUTES[:2]),
}
CASES = {
    f"{panel}:{mode}:{half:g}": (panel, mode, half)
    for panel, mode, half in product(PANELS, ("month", "day30"), (.5, 5.))
    if (panel, half) != ("chart16", 5.)
}


def dated_numbers(text):
    table = {}
    for line in text.splitlines():
        match = re.search(r"(20\d{2})/(\d{1,2})/(\d{1,2})\s+(.+)", line)
        if not match:
            continue
        year, month, day = map(int, match.groups()[:3])
        key = f"{year:04}-{month:02}"
        if not "2024-03" <= key <= "2026-07":
            continue
        require(day == monthrange(year, month)[1] and key not in table, "Dated source row")
        table[key] = match.group(4).split()
    return table


def original_report(lab, cert):
    raw = lab / "长期补采_20261229/产能开工/raw/th0828.raw.pdf"
    meta = read(raw.with_name("th0828.json"))
    require(digest(raw) == cert["pdf_sha256"]["th0828"] == meta["sha256"],
            "Signed same-print source PDF")
    text = subprocess.check_output(
        ["pdftotext", "-f", "13", "-l", "14", "-layout", "-enc", "UTF-8", str(raw), "-"],
        stderr=subprocess.DEVNULL,
    ).decode("utf-8")
    qtxt, utxt = text.strip("\f").split("\f")
    require("锂辉石锂云母盐湖回收" in "".join(qtxt.split())
            and "碳酸锂氢氧化锂锂辉石锂云母盐湖" in "".join(utxt.split()), "Original route headings")
    qrows, urows = dated_numbers(qtxt), dated_numbers(utxt)
    months = tuple(sorted(qrows))
    require(set(months) == set(urows) and len(months) == 29
            and all(len(qrows[m]) == 7 and len(urows[m]) == 5 for m in months), "All original rows")
    q = np.asarray([qrows[m][-4:-1] for m in months], dtype=float)
    u = np.asarray([urows[m][-3:] for m in months], dtype=float)
    days = [monthrange(*map(int, m.split("-")))[1] for m in months]
    return dict(month=months, q=q, rate=u, days=np.asarray(days))


def drop_mask(lo, hi):
    """The classification is determined before seeing the third level."""
    require(lo.shape == hi.shape and lo.ndim == 2 and len(lo) >= 3
            and (lo > 0).all() and (hi >= lo).all() and np.isfinite(hi).all(), "Positive ordered levels")
    mask = np.zeros(lo.shape, dtype=bool)
    mask[2:] = hi[1:-1] < lo[:-2]
    return mask


def envelope(lo, hi, mask, fraction, extra=0.0):
    """Coordinate-wise maximal path since both lag coefficients are nonnegative."""
    require(0 <= fraction <= 1 and extra >= 0, "Recovery and extra bounds")
    peak = hi.copy()
    for t in range(2, len(peak)):
        idx = mask[t]
        previous = (1 - fraction) * peak[t-1, idx] + fraction * peak[t-2, idx]
        peak[t, idx] = np.minimum(peak[t, idx], previous + extra)
    return peak


def lp(lo, hi, mask, fraction, extra=0.0, minimize=False):
    """Independent constraint construction in sparse active rows and original state order."""
    n, n_route = lo.shape
    level_count = n * n_route
    size = level_count + int(minimize)
    pairs = np.argwhere(mask)
    m = np.zeros((len(pairs), size))
    for k, (t, route) in enumerate(pairs):
        m[k, (t-2)*n_route+route] = -fraction
        m[k, (t-1)*n_route+route] = fraction - 1
        m[k, t*n_route+route] = 1
    c = np.zeros(size)
    bounds = list(zip(lo.flat, hi.flat, strict=True))
    if minimize:
        m[:, -1] = -1
        c[-1] = 1
        bounds.append((0, None))
    with catch_warnings():
        filterwarnings("ignore", message="Unrecognized options detected.*threads.*", category=OptimizeWarning)
        result = linprog(c, A_ub=m, b_ub=np.full(len(m), extra), bounds=bounds,
                         method="highs-ds", options=dict(threads=1,
                             primal_feasibility_tolerance=1e-10, dual_feasibility_tolerance=1e-10))
    if result.status == 2:
        require(not minimize, "Unlimited addition admits a witness")
        return False, None
    if not result.success:
        raise RuntimeError(result.message)
    x = result.x[:level_count].reshape(lo.shape)
    eta = float(result.x[-1]) if minimize else extra
    verify_primal(lo, hi, mask, fraction, x, eta, tol=1e-9)
    if minimize:
        dual = result.ineqlin.marginals
        lower, upper = result.lower.marginals, result.upper.marginals
        value = float(dual @ np.full(len(m), extra) + lower[:level_count] @ lo.ravel()
                      + upper[:level_count] @ hi.ravel())
        dual_error = max(float(np.max(np.abs(m.T @ dual + lower + upper - c))),
                         float(np.max(upper)), float(np.max(-lower)), 0.)
        if len(dual):
            dual_error = max(dual_error, float(np.max(dual)))
        require(dual_error <= 1e-9 and abs(value - eta) <= 1e-9, "Certified addition")
        return eta, x
    return True, x


def verify_primal(lo, hi, mask, fraction, path, extra, tol=LEVEL_TOL):
    require(np.all(path >= lo-tol) and np.all(path <= hi+tol), "Path inside boxes")
    tested = path[2:] - ((1-fraction)*path[1:-1] + fraction*path[:-2]) - extra
    require(np.all(tested[mask[2:]] <= tol), "Joint path respects recovery")


def oracle(lo, hi, mask, fraction, extra, edition):
    if edition == "A":
        path = envelope(lo, hi, mask, fraction, extra)
        return bool(np.all(path >= lo-LEVEL_TOL)), path
    return lp(lo, hi, mask, fraction, extra)


def bracket_setting(lo, hi, mask, edition):
    """Return an endpoint bracket and required addition bracket if the set is empty."""
    scale = hi.max()
    ln, hn = lo/scale, hi/scale

    def test(fraction, extra=0.):
        return oracle(ln, hn, mask, fraction, extra, edition)

    good, path = test(1.)
    if not good:
        if edition == "A":
            lower, upper = 0., 1.
            require(test(1., upper)[0], "Starting scale bounds extra")
            for _ in range(33):
                middle = (lower + upper)/2
                if test(1., middle)[0]:
                    upper = middle
                else:
                    lower = middle
            gap, path = upper, test(1., upper)[1]
            if lower <= 1e-9:
                raise ValueError("Unresolved positive addition")
            bounds = [(lower-LEVEL_TOL)*scale, (upper+LEVEL_TOL)*scale]
        else:
            gap, path = lp(ln, hn, mask, 1., minimize=True)
            if gap <= 1e-9:
                raise ValueError("Unresolved positive addition")
            bounds = [(gap-LEVEL_TOL)*scale, (gap+LEVEL_TOL)*scale]
        verify_primal(ln, hn, mask, 1., path, gap, tol=1e-9)
        return dict(feasible=False, min_fraction=None, extra=bounds, path=(path*scale).tolist())

    good, path = test(0.)
    if good:
        return dict(feasible=True, min_fraction=[0.,0.], extra=[0.,0.], path=(path*scale).tolist())
    lower, upper = 0., 1.
    for _ in range(33):
        middle = (lower + upper)/2
        if test(middle)[0]:
            upper = middle
        else:
            lower = middle
    good, path = test(upper)
    require(good, "Upper recovery bracket has witness")
    verify_primal(ln, hn, mask, upper, path, 0., tol=1e-9)
    return dict(feasible=True, min_fraction=[lower,upper], extra=[0.,0.], path=(path*scale).tolist())


def isolated(lo, hi, mask, dates, labels):
    rows = []
    for t, i in np.argwhere(mask):
        corner = [lo[t-2:t+1, i], hi[t-2:t+1, i]]
        ratios = []
        for a, b, c in product(*zip(*corner, strict=True)):
            require(a > b, "Confirmed drop in original boxes")
            ratios.append(float((c-b)/(a-b)))
        rows.append(dict(route=labels[i], trough=dates[t-1], outcome=dates[t],
                         equal_ratio=[min(ratios), max(ratios)],
                         overload_at_one=float(max(0, lo[t, i]-hi[t-2, i])),
                         minimum_prior_loss=float(lo[t-2, i]-hi[t-1, i])))
    return rows


def split_challenge(lo, hi, dates, cutoff, labels, edition):
    mask = drop_mask(lo, hi)
    in_train = np.asarray(dates) <= cutoff
    selectors = {"train": in_train, "holdout": ~in_train, "continuous": np.ones(len(dates), dtype=bool)}
    records, counts = {}, {}
    local = isolated(lo, hi, mask, dates, labels)
    for k, keep in selectors.items():
        use = mask & keep[:, None]
        z = bracket_setting(lo, hi, use, edition)
        picks = [row for row in local if keep[dates.index(row["outcome"])]]
        require(len(picks) == int(use.sum()), "All triggered rows in scope")
        lo_eq = max([0.] + [r["equal_ratio"][0] for r in picks])
        hi_eq = min([1.] + [r["equal_ratio"][1] for r in picks])
        z["common_equal_outer"] = [lo_eq, hi_eq] if lo_eq <= hi_eq else None
        z["trigger_count"] = {v: int(use[:, i].sum()) for i,v in enumerate(labels)}
        z["isolated_full_recovery_rejects"] = sum(r["overload_at_one"] > 0 for r in picks)
        z["local"] = picks
        records[k] = z
        counts[k] = {a: v for a,v in z.items() if a not in ("path","local")}
    early, together = (records[j] for j in ("train","continuous"))
    invariant = None
    if early["feasible"]:
        # All admissible slopes are retained; the lower end is also frozen for transfer.
        trial = early["min_fraction"][1]
        scale = hi.max()
        invariant = dict(any_training_setting_survives=together["feasible"],
                         smallest_training_setting_survives=oracle(
                             lo/scale, hi/scale, mask, trial, 0., edition)[0])
    return records, dict(**counts, no_retune_transfer=invariant)




def registered():
    plan = read(REG)
    require(plan["id"] == 892, "Registered recovery check")
    for key in ("single29", "overlap16"):
        case = plan[key]
        expected = PANELS["single29" if key == "single29" else "matching16"]
        require((case["first"], case["last"], case["cutoff"], tuple(case["routes"])) == expected,
                "Frozen calibration and holdout dates")
    return plan


def load_inputs(lab, edition):
    require(edition in ("A", "B"), "Independent edition")
    source, proof = routes.load(lab)
    require(proof["pdf_sha256"]["th0828"] == read(SCALE_PUBLIC)["source"]["pdf_sha256"]["th0828"],
            "Use the previously signed survey original")
    panel = source["single29"]
    if edition == "B":
        independent = original_report(lab, proof)
        require(all(np.array_equal(independent[k], v) for k,v in panel.items()),
                "The independently read PDF and the signed survey agree")
        panel = independent
    chart, chart_proof = direct.load(lab.parents[1], edition)
    signed = dict(three_route_table=proof["registered_sha256"]["single_th0828.csv"],
                  three_route_pdf=proof["pdf_sha256"]["th0828"],
                  direct_stack=chart_proof["stack_sha256"], direct_pdf=chart_proof["source_sha256"])
    return panel, chart["main21"], signed


def compute(lab, edition):
    lab = Path(lab).resolve()
    require(not lab.is_relative_to(ROOT), "Licensed inputs must stay outside the repository")
    registered()
    panel, chart, source = load_inputs(lab, edition)
    private, summary = {}, {}
    for name,(label, mode, half) in CASES.items():
        first, last, cutoff, labels = PANELS[label]
        data = chart if label == "chart16" else panel
        idx = slice(data["month"].index(first), data["month"].index(last)+1)
        dates = data["month"][idx]
        require(dates == tuple(months(first,last)), "Natural-month adjacency")
        if label == "chart16":
            lo, hi = data["lo"][idx], data["hi"][idx]
        else:
            lower, upper = routes.limits(data, "month", half)
            lo, hi = lower[idx,:len(labels)], upper[idx,:len(labels)]
        if mode == "day30":
            adjustment = 30 / data["days"][idx,None]
            lo, hi = lo * adjustment, hi * adjustment
        private[name], summary[name] = split_challenge(lo,hi,dates,cutoff,labels,edition)
    return dict(edition=edition, source=source, detail=private, summary=summary)


def compare(a, b):
    require(a["edition"] == "A" and b["edition"] == "B" and a["source"] == b["source"],
            "Same signed originals and two replays")
    amount, fraction = 0., 0.
    for case in CASES:
        for part in PARTS:
            x, y = (z["detail"][case][part] for z in (a,b))
            same = ("feasible","local","trigger_count","common_equal_outer","isolated_full_recovery_rejects")
            require(all(x[k] == y[k] for k in same), "Identical classification at each triggered address")
            amount = max(amount,*[abs(t-s) for t,s in zip(x["extra"],y["extra"],strict=True)])
            if x["feasible"]:
                fraction = max(fraction,*[abs(t-s) for t,s in zip(x["min_fraction"],y["min_fraction"],strict=True)])
        require(a["summary"][case]["no_retune_transfer"] == b["summary"][case]["no_retune_transfer"],
                "Frozen lower endpoint and range give the same holdout decision")
    require(fraction <= FRACTION_ERROR and amount <= AMOUNT_ERROR, "Independent recovery replay")
    return dict(fits=len(CASES)*len(PARTS), max_fraction_diff=fraction, max_amount_diff=amount)


def aggregate(x):
    """Return no dates within a window, path elements, or commercial raw values."""
    reported = {}
    for case,z in x["summary"].items():
        windows = {}
        for part in PARTS:
            section = z[part]
            fraction = section["min_fraction"]
            if fraction is None or fraction == [0.,0.]:
                lower = fraction
            else:
                lower = [max(0.,floor((fraction[0]-FRACTION_ERROR)*1e6)/1e6),
                         min(1.,ceil((fraction[1]+FRACTION_ERROR)*1e6)/1e6)]
            min_extra = section["extra"]
            amount = [0.,0.] if section["feasible"] else [
                max(0.,floor((min_extra[0]-AMOUNT_ERROR)*100)/100),
                ceil((min_extra[1]+AMOUNT_ERROR)*100)/100,
            ]
            windows[part] = dict(triggers=section["trigger_count"],
                                 minimum_k_interval=lower, minimum_addition_interval=amount,
                                 exact_no_further_loss_excluded=section["common_equal_outer"] is None,
                                 even_full_recovery_rejects=section["isolated_full_recovery_rejects"])
        reported[case] = dict(windows=windows, transfer=z["no_retune_transfer"])
    return reported


def verify(result):
    plan = registered()
    require(set(result) == {"id","sha256_lf","prior_registration","source","verification","aggregate"}
            and result["id"] == 892 and result["sha256_lf"] == fingerprints(FILES)
            and result["prior_registration"] == plan["private_registration_sha256"], "Portable signature")
    source = result["source"]
    require(set(source) == {"three_route_table","three_route_pdf","direct_stack","direct_pdf"}
            and all(re.fullmatch("[0-9a-f]{64}",v) for v in source.values())
            and source["three_route_table"] == read(routes.REG)["sha256"]["single_th0828.csv"]
            and source["three_route_pdf"] == read(SCALE_PUBLIC)["source"]["pdf_sha256"]["th0828"]
            and source["direct_stack"] == read(direct.old.STACK)["local_sha256"]["stack.csv"]
            and source["direct_pdf"] == read(direct.SOURCE_REG)["public_files"]["ZC20250710"]["sha256"],
            "Portable provenance")
    stats = result["verification"]
    require(set(stats) == {"fits","max_fraction_diff","max_amount_diff"}
            and stats["fits"] == len(CASES)*len(PARTS)
            and 0 <= stats["max_fraction_diff"] <= FRACTION_ERROR
            and 0 <= stats["max_amount_diff"] <= AMOUNT_ERROR, "Double replay precision")
    reported = result["aggregate"]
    require(set(reported) == set(CASES), "All registered cases")
    fields = {"triggers","minimum_k_interval","minimum_addition_interval",
              "exact_no_further_loss_excluded","even_full_recovery_rejects"}
    for case,z in reported.items():
        panel = CASES[case][0]
        first,last,cutoff,labels = PANELS[panel]
        train_count = len(months(first,cutoff))-2
        limits = (train_count,len(months(cutoff,last))-1,len(months(first,last))-2)
        require(set(z) == {"windows","transfer"} and set(z["windows"]) == set(PARTS), "Time windows")
        windows = z["windows"]
        for part, limit in zip(PARTS,limits,strict=True):
            row = windows[part]
            counts = row["triggers"]
            ratio, extra = row["minimum_k_interval"], row["minimum_addition_interval"]
            excluded = row["exact_no_further_loss_excluded"]
            rejected = row["even_full_recovery_rejects"]
            require(set(row) == fields and set(counts) == set(labels)
                    and all(type(n) is int and 0 <= n <= limit for n in counts.values())
                    and type(rejected) is int and 0 <= rejected <= sum(counts.values())
                    and type(excluded) is bool
                    and len(extra) == 2 and 0 <= extra[0] <= extra[1] and isfinite(extra[1]),
                    "Bounds, counts and units")
            if ratio is None:
                require(extra[1] > 0 and excluded and sum(counts.values()) > 0, "An empty recovery set stays empty")
            else:
                require(len(ratio) == 2 and 0 <= ratio[0] <= ratio[1] <= 1 and extra == [0.,0.]
                        and rejected == 0, "One-sided identified set")
            if not sum(counts.values()):
                require(ratio == [0.,0.] and not excluded, "No trigger is uninformative")
        early, late, whole = (windows[k] for k in PARTS)
        require(all(early["triggers"][v]+late["triggers"][v] == whole["triggers"][v] for v in labels)
                and early["even_full_recovery_rejects"]+late["even_full_recovery_rejects"]
                == whole["even_full_recovery_rejects"], "No missing trigger at cutoff")
        fits = whole["minimum_k_interval"]
        if fits is not None:
            require(all(v["minimum_k_interval"] is not None and
                        fits[1] >= v["minimum_k_interval"][0] for v in (early,late)),
                    "Continuous set cannot widen")
        if early["minimum_k_interval"] is None:
            require(z["transfer"] is None and fits is None, "Unavailable training rule")
        else:
            t = z["transfer"]
            require(set(t) == {"any_training_setting_survives","smallest_training_setting_survives"}
                    and type(t["smallest_training_setting_survives"]) is bool
                    and t["any_training_setting_survives"] is (fits is not None)
                    and (fits is not None or not t["smallest_training_setting_survives"]),
                    "Holdout transfer")
    return dict(groups=len(reported), **stats)


def replay(lab):
    initial = fingerprints(FILES)
    a = compute(lab,"A")
    b = compute(lab,"B")
    require(initial == fingerprints(FILES), "Source files changed during replay")
    released = dict(id=892, sha256_lf=initial, prior_registration=registered()["private_registration_sha256"],
                    source=a["source"], verification=compare(a,b), aggregate=aggregate(a))
    verify(released)
    return released


def main():
    parser = ArgumentParser()
    parser.add_argument("--lab", type=lambda x: Path(x).resolve())
    parser.add_argument("--publish", action="store_true")
    args = parser.parse_args()
    require(args.lab is not None or not args.publish, "Publication requires double replay")
    result = replay(args.lab) if args.lab else read(PUBLIC)
    print(verify(result))
    if args.publish:
        seal(PUBLIC,result)


if __name__ == "__main__":
    main()
