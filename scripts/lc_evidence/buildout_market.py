"""Retrospective HS 283691 timing and origin-specific physical-use bounds.

Mirror tests and China-side accounting are deliberately independent. No
trade flow, survey or industry aggregate is an input to the frozen policy.
"""
from collections import Counter, defaultdict
from itertools import accumulate, product
from pathlib import Path

from .record import VERIFY, audit, close, digest, mapped, months, read, require, rows

P1 = VERIFY / "lc_evidence_phase1_20261217.json"
SUPP = VERIFY / "lc_evidence_supplement_20261217.json"
FILES = [Path(__file__), P1, SUPP, audit("material")]
PARTNER = "91a8857375b9df586a801f902bc0a6af6ff58932e7fad4cd34e53c82beaafb8a"
COUNTRIES = ("chile", "argentina")
WINDOWS = {"prior18": ("2023-07", "2024-12"), "main26": ("2023-07", "2025-08"),
           "rounded27": ("2023-07", "2025-09"), "new8": ("2025-01", "2025-08"),
           "rounded9": ("2025-01", "2025-09")}
LAGS = ((0, 0), (1, 1), (2, 2), (3, 3), (0, 1), (0, 2), (0, 3), (1, 2), (1, 3))
EPS = 1e-7


def _cumulative(arrivals, departures, low, high, half=0.):
    """FIFO: cumulative arrivals bounded by due and available departures.

    Initial cargo B can arrive only before month high (0-based). A single
    censored departure D has no upper bound. Track B and B+D separately,
    with B+D >= B. For half>0, independent cumulative bands give a necessary
    condition only. Never infer or export the missing declaration.
    """
    n = len(arrivals)
    require(0 <= low <= high < n and n == len(departures) and half >= 0, "Timing support")
    require(all(x >= half for x in arrivals) and all(x is None or x >= 0 for x in departures),
            "Negative tonnes")
    unknown = [i for i, x in enumerate(departures) if x is None]
    require(len(unknown) <= 1, "More than one censored departure")
    gap = unknown[0] if unknown else n
    # D is carried by the second intercept below, outside the known subtotal.
    known = list(accumulate(x if x is not None else 0. for x in departures))
    lower, upper = [0., 0.], [float("inf") if high else 0., float("inf")]
    for i, a in enumerate(accumulate(arrivals)):
        newest, due = i-low, i-high
        group = int(newest >= gap)
        lower[group] = max(lower[group], a-half*(i+1)-(known[newest] if newest >= 0 else 0.))
        if due >= -1:
            group = int(due >= gap)
            upper[group] = min(upper[group], a+half*(i+1)-(known[due] if due >= 0 else 0.))
    lower[1] = max(lower)
    return all(x <= y+EPS for x, y in zip(lower, upper))


def _flows(arrivals, departures, low, high, half=0.):
    """Independent feasibility check, no FIFO assumption or fitted lag weights."""
    from scipy.optimize import linprog

    n = len(arrivals)
    # (depart, arrive), -1 for cargo from before the window, n for later arrivals.
    arcs = [(i, j) for i in range(n) for j in range(i+low, min(i+high+1, n))]
    arcs.extend((-1, j) for j in range(high))
    arcs.extend((i, n) for i in range(n-high, n))
    A, b, E, d = [], [], [], []
    for i, (a, x) in enumerate(zip(arrivals, departures, strict=True)):
        if x is not None:  # missing June remains unconstrained, not a zero
            E.append([int(u == i) for u, _ in arcs])
            d.append(x)
        for s in (-1, 1):
            A.append([s*int(v == i) for _, v in arcs])
            b.append(s*a+half)
    r = linprog([0.]*len(arcs), A_ub=A, b_ub=b, A_eq=E or None, b_eq=d or None, method="highs")
    require(r.status in (0, 2), "Timing solver did not certify feasibility/infeasibility")
    if r.success:
        require(min(r.slack) >= -EPS and min(r.x) >= -EPS and
                all(abs(e) <= EPS for e in r.con), "Timing witness")
    return bool(r.success)


def _timing(mirror):
    dates = months("2025-01", "2025-09")
    details, tests = [], []
    for c in COUNTRIES:
        by = mapped([r for r in mirror if r["exporter"] == c], "month")
        require(sorted(by) == dates, "Mirror calendar")
        for m in dates:
            r = by[m]
            flag = ("reported" if c == "chile" or m <= "2025-04"
                    else "no_row" if m == "2025-06" else "aggregate")
            require(r["status"] == flag and bool(r["mirror_departure_t"]) == (flag != "no_row"),
                    "Mirror flag")
            details.append(dict(country=c, month=m, status=flag, arrival_t=r["cn_arrival_t"],
                                departure_t=r["mirror_departure_t"], source_sha256=r["sha256"]))
        for end in ([8, 9] if c == "chile" else [4, 8, 9]):
            sample = [by[m] for m in dates[:end]]
            a = [float(r["cn_arrival_t"]) for r in sample]
            x = [float(r["mirror_departure_t"]) if r["mirror_departure_t"] else None for r in sample]
            counts = Counter(r["status"] for r in sample)
            point, band = [], []
            for low, high in LAGS:
                label = f"{low}-{high}"
                exact = _cumulative(a, x, low, high)
                loose = _cumulative(a, x, low, high, .5)
                require(exact == _flows(a, x, low, high), "Cumulative vs transport test")
                rounded = _flows(a, x, low, high, .5)
                require((not exact or rounded) and (not rounded or loose), "Rounding bounds")
                if exact:
                    point.append(label)
                if rounded:
                    band.append(label)
            tests.append(dict(country=c, end=dates[end-1], n=end, reported=counts["reported"],
                              aggregate=counts["aggregate"], no_row=counts["no_row"],
                              feasible=point, feasible_half_t=band))
    return tests, details


def _inputs(home):
    ex = home/"实证准备_20261216"
    phase = home/"第一阶段交付_20261217"
    new = home/"缺口补采_20261217"/"核验表"
    partner = ex/"分国别独立复算_20261217"
    require(digest(partner/"汇总.json") == PARTNER, "Partner receipt changed")
    ref = read(partner/"汇总.json")["files"]["来源构成.csv"]
    histories = rows(partner/"来源构成.csv", ref["sha256"])
    require(len(histories) == ref["rows"], "Partner inputs")
    country = {q: mapped([r for r in histories if r["quantity"] == q], "month")
               for q in ("netWgt", "altQty")}
    def verified(folder, receipt, name):
        return rows(folder/name, read(receipt)["local_sha256"][name])

    b = mapped(verified(phase, P1, "月度背景.csv"), "month")
    stocks = mapped(verified(ex/"24_物量清算与观测边界", audit("material"), "贸易与存量时点.csv"), "month")
    process = verified(new, SUPP, "工艺复核.csv")
    route = mapped([r for r in process if r["source"] == "20251027"], "month")
    arrivals = verified(new, SUPP, "分来源进口.csv")
    ports = mapped([r for r in arrivals if r["source"] == "20251027"], "month")
    require(sorted(ports) == months("2025-01", "2025-09"), "China arrivals")
    for r in arrivals:
        require(all(r[k] == ports[r["month"]][k] for k in
                    ("total_t", "argentina_t", "chile_t", "residual_t")), "Different report vintages")
    mirror = verified(new, SUPP, "对华出口镜像.csv")
    for r in mirror:
        require(r["exporter"] in COUNTRIES and
                r["cn_arrival_t"] == ports[r["month"]][r["exporter"]+"_t"], "Check partner and direction")

    ledger = {}
    for m in months("2023-06", "2025-09"):
        a, t, r = b[m], stocks[m], route[m]
        x, w = float(a["exports_t"]), float(a["imports_t"])
        close(w-x, float(t["net"]))
        close(float(a["book_t"]), float(t["book"]))
        close(float(a["stock_t"]), float(t["previous_stock_t"]))
        require(a["survey"] == t["previous"], "Inventory date mismatch")
        close(float(r["total_t"]), float(t["case"]))
        row = dict(month=m, book=float(t["book"]), report=float(r["total_t"]), M=w, X=x,
                   previous=float(t["previous_stock_t"]), closest=float(t["closest_stock_t"]),
                   previous_date=t["previous"], closest_date=t["closest"], source=a["trade_source"])
        if m == "2023-06":  # only the opening inventory is used
            ledger[m] = row
            continue
        if m in ports:
            require(abs(w-int(ports[m]["total_t"])) <= .5, "Reported world vs book")
        for measure, history in country.items():
            if m in ports:
                amounts = [float(ports[m][c+"_t"]) for c in COUNTRIES]
                world = float(ports[m]["total_t"])
            else:
                item = history[m]
                world = float(item["m_t"])
                amounts = [world*float(item[c]) for c in COUNTRIES]
                close(sum(amounts), world*float(item["core_share"]))
            require(min(amounts) > x >= 0 and sum(amounts) <= min(world, w), "Origin/total containment")
            row[measure+"_difference"] = world-w
            for name, amount in zip(COUNTRIES, amounts):
                row[measure+"_"+name] = amount
        ledger[m] = row
    return ledger, mirror

def _floor(opening, flows, k):
    """Sharp when the constructed monthly path attains the terminal bound.

    flows = (target imports, all exports, output + all net imports, survey).
    For each month with stock cap k*S_t, cumulative target disappearance
    >= cumulative target imports - all exports - k*S_t. At the last date
    minimising the corresponding fractional bound requires largest possible
    opening and closing stocks, since nationwide inflow exceeds target net.
    Verify explicitly, do not extrapolate this simplification to new data.
    """
    require(k >= 1 and opening > 0 and flows, "Inventory bounds")
    stock, target = k*opening, 0.
    cumulative, use, absorbed, peak = 0., 0., 0., 0.
    for m, x, net, survey in flows:
        require(survey > 0 and net >= m-x >= 0 and x >= 0, "Check flows")
        cumulative += m-x
        peak = max(peak, cumulative/survey)
        end = k*survey
        next_target = min(target+m-x, end)
        f = target+m-x-next_target
        total = stock+net-end
        require(total > 0 and -EPS <= f <= total+EPS, "Alternative monthly allocation required")
        close((stock-target)+(net-m+x)-(end-next_target), total-f)
        use += total
        absorbed += f
        target, stock = next_target, end
    close(use, sum(r[2] for r in flows)+k*(opening-flows[-1][3]))
    close(absorbed, max(0., cumulative-stock))
    return dict(use_t=use, floor_t=absorbed, min_share=absorbed/use,
                zero_cap=max(1., peak), net_after_all_exports_t=cumulative)


def _accounts(ledger):
    cases = []
    for label, (start, end) in WINDOWS.items():
        period = [ledger[m] for m in months(start, end)]
        before = ledger["2024-12" if start == "2025-01" else "2023-06"]
        measures = ("netWgt", "altQty") if start < "2025-01" else ("netWgt",)
        precisions = ("printed", "adverse") if end >= "2025-01" else ("printed",)
        for quantity, snapshot, q, precision, origin in product(
                measures, ("previous", "closest"), ("book", "report"), precisions, (*COUNTRIES, "both")):
            selected = COUNTRIES if origin == "both" else (origin,)
            flows = []
            for r in period:
                # Half-tonne stress on each NEW printed source; September total
                # and exports are also rounded. Other dates retain book values.
                half = .5 if precision == "adverse" and r["month"] >= "2025-01" else 0.
                world_band = half if r["month"] == "2025-09" else 0.
                m = sum(r[quantity+"_"+c]-half for c in selected)
                x = r["X"]+world_band
                net = r[q]+r["M"]+world_band-x
                flows.append((m, x, net, r[snapshot]))
            initial = before[snapshot]
            for cap in (1., 1.25, 2.):
                result = _floor(initial, flows, cap)
                if cap == 1:
                    close(_floor(initial, flows, result["zero_cap"])["floor_t"], 0., EPS)
                cases.append(dict(window=label, n=len(period), measure=quantity if start < "2025-01" else "CN",
                                  stock=snapshot, output=q, precision=precision, origin=origin,
                                  cap=cap, **result))
    return cases


def _group(cases):
    grouped = defaultdict(list)
    for r in cases:
        grouped[r["window"], r["origin"], r["cap"]].append(r)
    summary = []
    for (label, origin, cap), items in grouped.items():
        def extent(key):
            v = [row[key] for row in items]
            return [min(v), max(v)]

        summary.append(dict(window=label, origin=origin, cap=cap, scenarios=len(items),
                            floor_t=extent("floor_t"), min_share=extent("min_share"),
                            zero_cap=extent("zero_cap")))
    return summary


def build(home):
    ledger, mirror = _inputs(home)
    tests, raw = _timing(mirror)
    cases = _accounts(ledger)
    data = list(ledger.values())[1:]
    result = dict(
        design="Independent transport feasibility and China-side origin bounds; retrospective only.",
        partner_receipt_sha256=PARTNER, windows={k:list(v) for k,v in WINDOWS.items()}, lag_bands=[f"{i}-{j}" for i,j in LAGS],
        timing=tests, flow_checks=2*len(tests)*len(LAGS),
        origin_bounds=_group(cases), scenarios=len(cases),
        month_count=len(data), different_output_months=[r["month"] for r in data if r["report"] != r["book"]],
        china_total_max_abs_difference_t={
            k: max(abs(r[k+"_difference"]) for r in data if r["month"] < "2025-01")
            for k in ("netWgt", "altQty")},
        rounded_china_months=9,
        definition="Minimum share in national apparent disappearance. Origins tested separately, not additive.",
        scope="Reported country tonnes, never mirror departures. Vary China UN net or alternate weights "
              "through 2024, then TH 20251027. Total China imports and exports use the monthly book "
              "through August 2025, September separately rounded. Unallocated imports remain other. "
              "Stress lowers new arrivals 0.5 t per selected origin and raises rounded September "
              "world imports and exports by 0.5 t each. No other error bounded.",
        stock="S <= total <= cap*S at every endpoint. Free opening composition and export origin. "
              "No additional unobserved flows. No inference on survey coverage, use by a firm or shipping time.",
        mirror_in_inventory=False, model_changed=False, structural_estimation=False)
    timing_table = [{k: "|".join(v) if isinstance(v, list) else v for k,v in r.items()} for r in tests]
    return result, {"贸易在途原列.csv":raw, "贸易在途相容性.csv":timing_table,
                    "两国到货与库存日历.csv":data, "两国货源表观去向.csv":cases}
