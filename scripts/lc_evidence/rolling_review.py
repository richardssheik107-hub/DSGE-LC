"""Calendar and stock-balance proof for rolling deliveries. No optimizer or order data."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from .record import (VERIFY, close, check_hashes, fingerprints, finish, months,
                     private_directory, read, require, rows, write_json)

OUT = VERIFY/"lc_evidence_rolling_review_20261220.json"
BASE = VERIFY/"lc_evidence_rolling_shipments_20261220.json"
GRID = VERIFY/"lc_evidence_reserved_grid_20261220.json"
FILES = [BASE, GRID, Path(__file__).with_name("rolling_shipments.py"), Path(__file__).resolve()]
TOL = 1e-8
PANELS = dict(weekly_last=27, weekly_nearest=27, monthly=17, renamed=8)
PLAN = dict(survival=[.99, 1.], baseline=[1, 2, 3, 6], rolling=[1, 2, 3, 4, 6, None],
            release=[0., .25, .5, .75, 1.], old_ceiling=[1., .25], tolerance=TOL,
            note="Free stock may roll. A replacement at the due date can add H months once, "
                 "or indefinitely (null). Count physical releases from the reserved pool, "
                 "not performance by the original counterparty. No new observations.")


def source():
    z, case = read(BASE), read(GRID)["cases"][26]
    require(case["id"] == 26 and list(z["data"]) == list(PANELS), "Case identity")
    support = case["support"]
    close(z["cap"], support["upper"]["free"]/support["lower"]["q"])
    for key, sig in fingerprints(FILES[1:-1]).items():
        require(z["sha256_lf"][key] == sig, "Source fingerprint")
    return z


def panel_data(folder, z):
    require(read(folder/"audit.json") == z, "Source publication mismatch")
    table = rows(folder/"flows.csv", z["local_sha256"]["flows.csv"])
    panels, witnesses = defaultdict(dict), defaultdict(list)
    for r in table:
        name, t = r["panel"], r["month"]
        obs = (float(r["production"]), float(r["inventory"]))
        require(panels[name].setdefault(t, obs) == obs, "Noncommon sample")
        k = (name, float(r["survival"]), float(r["ceiling"]), int(r["horizon"]),
             r["goal"], float(r["preset"]))
        witnesses[k].append(r)
    require(set(panels) == set(PANELS), "Panels")
    for name, n in PANELS.items():
        dates = sorted(panels[name])
        require(len(dates) == n and dates == months(dates[0], dates[-1]), "Month alignment")
        q, s = np.array([panels[name][t] for t in dates]).T
        require(min(q) > 0 and min(s) > 0, "Positive quantities")
        yield name, dates, q/q.mean(), s/q.mean(), q.mean(), witnesses
    require(not witnesses, "Unused source witness")


def calendar(q, s, a, H):
    """(start, steps, discounted shipment capacity, terminal stock allowance)."""
    require(len(q) == len(s) and len(s) > 1 and 0 < a <= 1 and (H is None or H >= 1), "Scope")
    d = q[1:]+a*s[:-1]-s[1:]
    require(min(d) > 0, "Implied outflow")
    cuts = []
    for t in range(len(s)-1):
        amount = 0.
        for j in range(1, len(s)-t):
            amount += d[t+j-1]/a**j
            cuts.append((t, j, amount, 0. if j == H else s[t+j]/a**j))
            if j == H:
                break
    return d, cuts


def minimum_peak(q, s, cuts, f):
    candidates = [((s[t]-f*q[t]-end)/space, t, j) for t, j, space, end in cuts]
    value, t, j = max(candidates)
    return max(0., float(value)), t, j


def minimum_free(q, s, cuts, p, H, convert=False):
    # For H=1 every new reservation must consist of current production unless old free goods move in.
    need = max(0., (s[0]-q[0])/q[0], max((s[t]-end-p*space)/q[t] for t, _, space, end in cuts))
    if H == 1 and not convert:
        need = max(need, max(s/q)-1.)
    return float(need)


def turnover_deficit(d, s, a, H, cuts, p, k):
    # Free stock exits next month. Only the remaining capacity can serve assigned goods then.
    return max((s[t]-k*d[t]/a-p*(space-k*d[t]/a), t)
               for t, j, space, _ in cuts if j == H)


def inspect(q, s, a, H, k, d, flow, size, dates):
    """Replay the original dispatch list after unpacking the fixed due date of each cohort."""
    require([r["month"] for r in flow] == dates and not flow[0]["release"], "Outflow dates")
    due = np.zeros(len(q)+H)
    f, made = [], []
    before = 0.
    for t, r in enumerate(flow):
        shares = [r[f"forward_{h}"] for h in range(1, 7)]
        require(all(shares[:H]) and not any(shares[H:]), "Tenor")
        lots = np.array(list(map(float, shares[:H])))/size
        require(min(lots) >= -TOL and sum(lots) <= q[t]+TOL, "Physical supply")
        made.append(sum(lots))
        for m, tons in enumerate(lots, 1):
            due[t+m] += tons*a**m
        assigned = a*before + sum(lots) - due[t]
        fr = float(r["free"])/size
        require(min(fr, assigned) >= -TOL, "Nonnegative stock")
        close(s[t], fr+assigned)
        if t:
            close(float(r["release"])/size, due[t])
            ordinary = d[t-1]-due[t]
            close(q[t]-sum(lots)+a*f[-1]-fr, ordinary)
            require(ordinary >= -TOL and k*ordinary >= a*f[-1]-TOL, "Turnover")
        before = assigned
        f.append(fr)
    # Out-of-window dispatches are commitments only. Impose no observations beyond the panel.
    close(before, sum(due[len(q)+j]/a**(j+1) for j in range(H)))
    return dict(peak=max(due[1:len(q)]/d), free=max(f/q), manufactured=max(made/q))


def original(name, dates, q, s, size, flows, z):
    counts, err = Counter(), []
    rejected = []
    cases = z["data"][name]
    key = [(v["survival"], v["ceiling"], v["horizon"]) for v in cases]
    require(key == [(a, k, h) for a in PLAN["survival"] for k in PLAN["old_ceiling"]
                    for h in PLAN["baseline"]], "Original settings")
    for (a, k, H), v in zip(key, cases, strict=True):
        d, cuts = calendar(q, s, a, H)
        for goal, options in (("delivery", [0., z["cap"]]), ("free", PLAN["release"])):
            require([x["preset"] for x in v[goal]] == options, "Original presets")
            for item in v[goal]:
                preset = item["preset"]
                p = preset if goal == "free" else 1.
                deficit, t = turnover_deficit(d, s, a, H, cuts, p, k)
                key = (name, a, k, H, goal, preset)
                if deficit > TOL:
                    require(item["status"] == "infeasible" and item["value"] is None
                            and key not in flows, "Infeasibility")
                    rejected.append(dict(panel=name, a=a, ceiling=k, horizon=H, goal=goal, preset=preset,
                                         month=dates[t], excess_div_mean_output=float(deficit)))
                    counts["infeasible"] += 1
                    continue
                require(item["status"] == "optimal" and key in flows, "Witness missing")
                check = inspect(q, s, a, H, k, d, flows.pop(key), size, dates)
                for field, measured in check.items():
                    close(item[field], measured)
                if goal == "delivery":
                    require(check["free"] <= preset+TOL, "Free cap")
                    full = [r for r in cuts if r[1] == H]
                    calendar_only = minimum_peak(q, s, full, preset)[0]
                    close(item["bound"], calendar_only)
                    lower = minimum_peak(q, s, cuts, preset)[0]
                    upper = check["peak"]
                else:
                    require(check["peak"] <= p+TOL, "Delivery cap")
                    lower = minimum_free(q, s, cuts, p, H)
                    upper = check["free"]
                close(lower, upper)
                close(item["value"], upper)
                err.append(abs(upper-lower))
                counts["optimal"] += 1
    return dict(optimal=counts["optimal"], infeasible=counts["infeasible"],
                max_gap=float(max(err))), rejected


def construct(q, s, a, H, p, convert=False):
    """Try the stock ceilings and serve the oldest first. Verify, never assume, attainability."""
    require(0 <= p <= 1+TOL, "Peak share")
    d, cuts = calendar(q, s, a, H)
    e = s.copy().astype(float)
    e[0] = min(e[0], q[0])
    for t, _, space, end in cuts:
        e[t] = min(e[t], end+p*space)
    # Use available production before creating new reservations. At a truncated sample end
    # an unconstrained terminal stock ceiling can exceed what this month can supply.
    release = np.zeros_like(d, dtype=float)
    for i, outflow in enumerate(d):
        release[i] = min(a*e[i], p*outflow)
        if not convert:
            e[i+1] = min(e[i+1], q[i+1]+a*e[i]-release[i])
    placed = np.r_[e[0], e[1:]+release-a*e[:-1]]
    relabel = np.maximum(0., placed-q) if convert else np.zeros_like(q)
    fr = s-e
    require(min(placed) >= -TOL and max(placed-relabel-q) <= TOL and
            max(relabel[1:]-a*fr[:-1]) <= TOL and relabel[0] <= TOL, "Creation or transfer")
    lots = []
    for t in range(len(q)):
        if t:
            due = release[t-1]
            for pair in lots:
                pair[1] *= a
                take = min(due, pair[1])
                pair[1] -= take
                due -= take
            close(due, 0.)
            close(q[t]-placed[t]+a*fr[t-1]-fr[t], d[t-1]-release[t-1])
            require(d[t-1] >= release[t-1]-TOL and 0 <= release[t-1] <= p*d[t-1]+TOL,
                    "Shipments")
            if H is not None:
                require(sum(x for made, x in lots if t-made >= H) <= TOL, "Late dispatch")
        lots.append([t, max(0., placed[t])])
        close(sum(x for _, x in lots), e[t])
    fmin = minimum_free(q, s, cuts, p, H, convert)
    close(max(fr/q), fmin)
    return dict(free=fr, assigned=e, reserved_out=np.r_[0., release],
                placed=placed, from_old_free=relabel), fmin, float(max(release/d))


def rolling(name, dates, q, s, size, cap):
    results, witnesses = [], []
    for a in PLAN["survival"]:
        for H in PLAN["rolling"]:
            d, cuts = calendar(q, s, a, H)
            # Without a deadline, all intervals end with the most generous possible remaining stock.
            # For free=0 the sharp bound then equals the minimum physical old-goods share.
            physical = float(max(0., max(1.-q[1:]/d)))
            row = dict(a=a, horizon=H, old_physical=physical,
                       peak=[], min_free=[], convert_one_month_only=[])
            scenarios = []
            for f in (0., cap):
                p, t, j = minimum_peak(q, s, cuts, f)
                if H is None and f == 0.:
                    close(p, physical)
                if p > 1.+TOL:
                    row["peak"].append(dict(cap=f, minimum=None, necessary=p, start=dates[t], span=j))
                    continue
                item = dict(cap=f, minimum=p, start=dates[t], span=j)
                if H in (2, 3):
                    v, i, _ = minimum_peak(q, s, [c for c in cuts if c[1] == H], f)
                    item.update(escape_if_25pct=max(0., 1.-.25/v) if v > 0 else 0.,
                                escape_origin=dates[i])
                row["peak"].append(item)
                scenarios.append(("fixed_free", f, p, False))
            for p in PLAN["release"]:
                scenarios.append(("fixed_release", p, p, False))
                if H == 1:
                    scenarios.append(("transfer", p, p, True))
            for tag, option, p, conversion in scenarios:
                w, free, attained = construct(q, s, a, H, p, conversion)
                if tag == "fixed_free":
                    require(free <= option+TOL, "Carry stock cap")
                    close(attained, p)
                elif conversion:
                    row["convert_one_month_only"].append(free)
                else:
                    row["min_free"].append(free)
                for i, date in enumerate(dates):
                    entry = dict(panel=name, survival=a, horizon=H or "open", goal=tag,
                                 preset=option, month=date, q=q[i]*size, s=s[i]*size)
                    entry.update({k: float(v[i]*size) for k, v in w.items()})
                    if not i:
                        entry["reserved_out"] = None
                    witnesses.append(entry)
            results.append(row)
    return results, witnesses


def validate(report):
    check_hashes(report, FILES)
    z = source()
    require(report["plan"] == PLAN and report["cap"] == z["cap"] and
            list(report["data"]) == list(PANELS), "Design")
    count = Counter()
    for name, result in report["data"].items():
        stats = result["original"]
        base = z["data"][name]
        require(stats["max_gap"] < TOL, "Original bounds")
        expected = Counter(t["status"] for v in base for key in ("delivery", "free") for t in v[key])
        for key in ("optimal", "infeasible"):
            require(stats[key] == expected[key], "Baseline totals")
        count.update(expected)
        table = result["carry"]
        require([(r["a"],r["horizon"]) for r in table] ==
                [(a, h) for a in PLAN["survival"] for h in PLAN["rolling"]], "Stress grid")
        for r in table:
            a, h = r["a"], r["horizon"]
            need = r["min_free"]
            require(len(need) == len(PLAN["release"]) and min(need) >= 0. and
                    max(np.diff(need)) <= TOL and [t["cap"] for t in r["peak"]] == [0., z["cap"]],
                    "Nesting")
            if h == 1:
                require(len(r["convert_one_month_only"]) == len(need) and
                        max(np.subtract(r["convert_one_month_only"], need)) <= TOL, "Relabel")
            if h is None:
                close(r["old_physical"], r["peak"][0]["minimum"])
            if h in (2, 3, 6):
                for v in base:
                    if v["survival"] == a and v["horizon"] == h:
                        for i, value in enumerate(v["delivery"]):
                            close(value["value"], r["peak"][i]["minimum"])
                        for i, value in enumerate(v["free"]):
                            if value["status"] == "optimal":
                                close(value["value"], need[i])
            if h in (2, 3):
                for i, item in enumerate(r["peak"]):
                    close(item["escape_if_25pct"], max(0., 1.-.25/item["minimum"]))
                    reset = next(x for x in table if x["a"] == a and x["horizon"] == 2*h)
                    indefinite = next(x for x in table if x["a"] == a and x["horizon"] is None)
                    require(indefinite["peak"][i]["minimum"] <= reset["peak"][i]["minimum"]+TOL
                            <= item["minimum"]+2*TOL, "Deadline relaxation")
    require(dict(count) == report["status"], "Total")
    return report


def run(folder, out):
    z = source()
    result = {}
    failures, constructed = [], []
    count = Counter()
    for name, dates, q, s, size, flows in panel_data(folder, z):
        check, failed = original(name, dates, q, s, size, flows, z)
        carry, built = rolling(name, dates, q, s, size, z["cap"])
        count.update({k: check[k] for k in ("optimal","infeasible")})
        failures.extend(failed)
        constructed.extend(built)
        result[name] = dict(original=check, carry=carry)
    report = validate(dict(sha256_lf=fingerprints(FILES), plan=PLAN, status=dict(count),
                           cap=z["cap"], data=result))
    return finish(private_directory(out), report,
                  {"rejected.csv": failures, "construction.csv": constructed})


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--folder", type=Path)
    cli.add_argument("--out", type=Path)
    cli.add_argument("--publish", action="store_true")
    args = cli.parse_args()
    if args.folder:
        require(args.out is not None, "Use a new private output")
        report = run(args.folder, args.out)
        if args.publish:
            write_json(OUT, report)
    else:
        require(not (args.out or args.publish), "Specify --folder")
        report = validate(read(OUT))
    print(report["status"], "maximum gap", max(t["original"]["max_gap"] for t in report["data"].values()))
