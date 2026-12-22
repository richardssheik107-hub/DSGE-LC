"""Actual survey and delivery clocks. Label dates are not inferred release dates."""
from datetime import date
from pathlib import Path

import numpy as np

from . import custody_matching as cm, expiry_clock as ec, scale_cost as costs
from . import target_precision_math as math
from .record import close, doc, intake, mapped, measurement, months, read, require, rows

PLAN = math.PLAN
FILES = list(dict.fromkeys([*cm.FILES, *ec.FILES, *costs.FILES, ec.OUT, doc("measurement"),
                            doc("intake"), doc("gfex_extra"), Path(__file__).resolve()]))
QUOTES = months("2023-12", "2025-08")
END_PAIRS = dict(now=("p", "b"), future=("b", "y"), prior=("pre", "b"),
                 rest=("b", "post"), unshared=("pre", "err"), basis_error=("b", "err"),
                 flash_spot=("report", "p"), flash_basis=("report", "b"),
                 flash_next=("report", "y"), flash_error=("report", "err"))
SNAP_PAIRS = dict(pq=("p", "q"), ps=("p", "s"), qs=("q", "s"), now=("p", "b"),
                  future=("b", "y"), rel_p=("p", "rel"), rel_q=("q", "rel"))


def report_before(a, b, issue):
    require(a["published_at"][:10] < issue < b["published_at"][:10]
            and a["month"] < b["month"] == issue[:7], "Unknown or leaked release")
    return np.log1p(float(a["first_mom_pct"])/100.)


def read_inputs(base, e, d, ref):
    src = costs.panel(base)
    tab = mapped(src, "month")
    def get(v, field):
        return np.array([float(t[field]) for t in v])
    levels = rows(d/"价格共振/时点/正式/levels.csv", read(ec.OUT)["local_sha256"]["levels.csv"])
    groups = {s: [t for t in levels if t["clock"] == s] for s in ("minus", "tenth", "plus")}
    require(all([t["month"] for t in v] == QUOTES for v in groups.values()), "Delivery calendar")
    z = groups["tenth"]
    cr = ec.panel(z[1:], "real", "log", "close")
    g = np.diff(np.log(get(src, "monthly_spot") / get(src, "cpi")))
    p = dict(zip([v["month"] for v in src[1:]], g, strict=True))
    h = {s: dict(zip(QUOTES[1:], a, strict=True)) for s, a in cr.items()}
    day = dict(zip(QUOTES, ec.panel(z, "real", "log", "close")["growth"], strict=True))
    m = months("2023-01", "2025-09")
    records = [tab[t] for t in m]
    components = np.array([get(records, field+"_t") for field in ("sc", "mica", "salt")])
    require(np.min(components) > 0., "Positive route volumes")
    q = dict(zip(m[1:], np.diff(np.log(components.sum(0))), strict=True))
    rel = dict(zip(m[1:], np.diff(np.log(components[1]/components[0])), strict=True))
    prior = {t: v["month"] for v, t in zip(src[:-1], list(tab)[1:], strict=True)}
    surveys = {}
    for name, dates, qty, _, stock in cm.panels(base, e/"库存口径/正式"):
        label = name.replace("weekly", "common")
        if label not in PLAN["surveys"]:
            continue
        dates = dates[-17:]
        require(list(dates) == months("2024-05", "2025-09"), "Survey dates")
        sq, s = np.diff(np.log([qty[-17:], stock[-17:]]))
        surveys[label] = (dict(zip(dates[1:], sq, strict=True)), dict(zip(dates[1:], s, strict=True)))
    require(list(surveys) == PLAN["surveys"], "Missing stock instrument")
    assigned = {}
    for label in ["common_last", "common_nearest"]:
        _, stamps = cm.rm.sp.stock(base, months(*cm.rm.PLAN["panel"]), label == "common_nearest", .99)
        assigned[label] = sum(t[:7] > m for m, t in zip(months("2024-05", "2025-09"), stamps[-17:], strict=True))
    require(assigned["common_last"] == 0, "Lookahead in month-end survey")
    def select(series, dates):
        return np.array([series[t] for t in dates])
    def lag(series, dates):
        return np.array([series[prior[t]] for t in dates])
    def corr(x, y):
        return np.corrcoef(x, y)[0, 1]
    # These independent checks deliberately reproduce the old unequal windows first.
    dates = months(*PLAN["original"]["route"])
    u, v, r = [select(x, dates) for x in [p, q, rel]]
    for actual, benchmark in [
        (corr(u, v), ref["route"]["pq"]), (corr(lag(p, dates), v), ref["route"]["lag"]),
        (corr(u, r), ref["rise"]), (corr(v, r), ref["output"]),
        (corr(cr["growth"], cr["premium"]), ref["chain"]["now"]),
        (corr(cr["premium"], cr["forward"]), ref["chain"]["future"]),
        (u.std(ddof=1), ref["route"]["sd_p"]), (v.std(ddof=1), ref["route"]["sd_q"]),
        (r.std(ddof=1), ref["relative_sd"]), (cr["premium"].std(ddof=1), ref["chain"]["spread"])]:
        close(actual, benchmark, 1.e-10)
    for key, (qty, stock) in surveys.items():
        a, b, c = [select(x, months(*PLAN["original"]["inventory"])) for x in (p, qty, stock)]
        for k, observed in [("pq", corr(a, b)), ("ps", corr(a, c)), ("qs", corr(b, c))]:
            close(observed, ref["stocks"][key][k], 1.e-10)
    require(sorted(set.intersection(*(set(months(*period)) for period in PLAN["original"].values())))
            == months(*PLAN["joint"]["core"]), "Common origins")
    def panel(dates, clock, survey):
        spot = {"monthly": p, "tenth": day}[clock]
        volume, stock = surveys[survey]
        data = {k: select(x, dates) for k, x in dict(price=spot, route=q, own_q=volume, stock=stock,
                relative=rel, current=h["growth"], next=h["forward"], spread=h["premium"]).items()}
        data.update(lag=lag(spot, dates), error=data["next"]-data["spread"])
        return data
    return tab, groups, panel, assigned


def earlier(eligible, issue, allow_tie):
    options = [t for t in eligible if t < issue or (allow_tie and t == issue)]
    require(bool(options), "No preceding common quote")
    key = max(options)
    require(key[:7] == issue[:7], "Stale cross-month snapshot")
    return key


def calendar(base, tab, groups):
    home = base/"第一阶段_产业依据与方程检验/研究复核"
    daily = mapped(measurement(home, "daily_local.csv", "计算结果"), "date")
    w = mapped(intake(home, "weekly_production.csv"), "date")
    s = mapped(intake(home, "lc_inventory.csv"), "date")
    bars = rows(home/"补采_期货/数据表/market.csv", read(doc("gfex_extra"))["local_sha256"]["market.csv"])
    prices = {(v["trade_date"], v["contract"]): v for v in bars}
    require(len(prices) == len(bars), "Repeated contract-day")
    snapshots = {"prior": [], "inclusive": []}
    logs, values = [], []
    for a, x, c in zip(groups["minus"], groups["tenth"], groups["plus"], strict=True):
        issue, end, key = x["current_dates"], x["end"], x["contract"]
        prev, before, after = x["previous_dates"], a["current_dates"], c["current_dates"]
        require(prev < before < issue < after < end and x["target_dates"] == end
                and x["month"] == issue[:7] == tab[x["month"]]["quote_date"][:7]
                and tab[x["month"]]["quote_date"] == issue and a["contract"] == c["contract"] == key,
                "Nonadjacent chain")
        def spot(t):
            return float(daily[t]["P"])
        for stamp, source in [(prev, x["previous"]), (before, a["current"]),
                              (issue, x["current"]), (after, c["current"]), (end, x["target"])]:
            close(spot(stamp), float(source))
        close(float(x["close"]), float(prices[issue, key]["close_price"]))
        require(prices[issue, key]["expiry_rule_proxy"] == end, "Delivery month")
        flash = report_before(tab[prev[:7]], tab[issue[:7]], issue)
        f = float(x["close"])
        row = dict(p=np.log(spot(issue)/spot(prev)), b=np.log(f/spot(issue)),
                   y=np.log(spot(end)/spot(issue)), pre=np.log(spot(before)/spot(prev)),
                   post=np.log(spot(end)/spot(after)), err=np.log(spot(end)/f), report=flash)
        close(row["y"] - row["b"], row["err"], 1.e-13)
        values.append(row)
        log = dict(month=issue[:7], contract=key, prior_report=tab[prev[:7]]["published_at"],
                   previous=prev, before=before, issue=issue, after=after, terminal=end, **row)
        eligible = [t for t in (s.keys() & w.keys() & daily.keys()) if (t, key) in prices and
                    float(prices[t, key]["volume"]) > 0]
        for name in snapshots:
            day = earlier(eligible, issue, name == "inclusive")
            bar = prices[day, key]
            require(bar["expiry_rule_proxy"] == end and
                    0 < float(bar["low_price"]) <= float(bar["close_price"]) <= float(bar["high_price"]),
                    "Matched futures quote")
            age = (date.fromisoformat(issue)-date.fromisoformat(day)).days
            x0 = dict(spot=spot(day), q=float(w[day]["total_t"]), stock=float(s[day]["smelter_t"]),
                      relative=float(w[day]["mica_t"])/float(w[day]["spodumene_t"]),
                      f=float(bar["close_price"]), future=spot(end), age=age)
            snapshots[name].append(x0)
            log[name] = day
            log.update({name+"_"+k: v for k, v in x0.items()})
        logs.append(log)
    require(all(a["terminal"] == b["issue"] and a["issue"] == b["previous"]
                for a, b in zip(logs[:-1], logs[1:], strict=True)), "Broken quote chain")
    return {k: np.array([v[k] for v in values[1:]]) for k in values[0]}, snapshots, logs
