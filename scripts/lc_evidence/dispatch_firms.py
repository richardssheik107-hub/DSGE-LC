"""Firm cross-checks at native frequencies. No decomposition into monthly firm data.

An exploratory feasibility test, conditional on the proxy, not a fitted price rule.
An unknown positive scale is common across quarters. Separate arbitrary nonnegative
purchase weights are allowed in every quarter, summing to one. Only archived dates
are in the daily support. A lag shifts the proxy window only, not physical output.
"""

from itertools import combinations, pairwise
from math import fsum, isfinite
from pathlib import Path
from statistics import fmean

from .record import VERIFY, close, digest, mapped, measurement, months, read, require, rows

SUP = VERIFY / "lc_evidence_supplement_20261217.json"
PERIOD = months("2024-10", "2025-09")
EPS = 1e-11


def span(values, cap=1.0):
    """Min/max averages when each observation receives at most cap of the mass."""
    x = sorted(values)
    n = len(x)
    require(n and all(isfinite(v) and v > 0 for v in x), "Invalid positive support")
    require(1 / n <= cap <= 1, "Impossible weight cap")
    w = [min(cap, max(0.0, 1.0-j*cap)) for j in range(n)]
    close(fsum(w), 1, 1e-12)
    return tuple(fsum(a*b for a, b in zip(w, seq)) for seq in (x, reversed(x)))


def scales(prices, bands, half=0.5):
    """Positive scale range for firm prices rounded to the nearest yuan."""
    require(len(prices) == len(bands) > 0 and half >= 0, "Mismatched quarters")
    out = []
    for p, (low, high) in zip(prices, bands):
        require(isfinite(p) and p > half and 0 < low <= high and isfinite(high), "Invalid units")
        out.append(((p-half)/high, (p+half)/low))
    return out, max(a for a, _ in out), min(b for _, b in out)


def fits(lo, hi):
    return lo <= hi + EPS


def mixed(prices, pairs, cap=1.0, half=0.5):
    """Feasible current share for a common two-month pricing formula.

    Per purchase month the proxy is previous + x*(current-previous), x in [0,1].
    Within each quarter split x at every crossing of these affine prices. Min
    and max averages are affine on the resulting intervals, even with a cap.
    Scale elimination gives all inequalities (p_i-h)*min_j <= (p_j+h)*max_i.
    """
    require(len(prices) == len(pairs) and len(prices) > 0 and min(prices) > half >= 0,
            "Mixed window")
    knots = {0.0, 1.0}
    for block in pairs:
        for (a, b), (c, d) in combinations(block, 2):
            slope_gap = (b-a) - (d-c)
            if slope_gap:
                x = (c-a)/slope_gap
                if 0 < x < 1:
                    knots.add(x)

    def violations(x):
        bands = [span([a+x*(b-a) for a, b in block], cap) for block in pairs]
        return [(p-half)*lo - (q+half)*hi
                for p, (_, hi) in zip(prices, bands) for q, (lo, _) in zip(prices, bands)]

    result = []
    for start, end in pairwise(sorted(knots)):
        left, right = start, end
        for u, v in zip(violations(start), violations(end)):
            if max(u, v) <= 0:
                continue
            if min(u, v) > 0:
                left = end+1
                break
            bound = start + (end-start)*u/(u-v)
            if u > 0:
                left = max(left, bound)
            else:
                right = min(right, bound)
        if left <= right:
            if result and left <= result[-1][1] + EPS:
                result[-1][1] = right
            else:
                result.append([left, right])
    return result


def threshold(ok, low):
    """The feasible set is nested under relaxation of the largest allowed weight."""
    if ok(low):
        return low
    if not ok(1):
        return None
    high = 1.0
    for _ in range(48):
        mid = (low+high)/2
        if ok(mid):
            high = mid
        else:
            low = mid
    return high


def native_windows(daily, monthly, prices):
    """Do not require common transaction weights across materials or across periods."""
    details, checks = [], []
    for lag in range(4):
        for kind in ("month_mean", "daily"):
            grids, labels = [], []
            for i in range(3):
                block = PERIOD[3+3*i-lag:6+3*i-lag]
                grids.append([monthly[k] for k in block] if kind == "month_mean"
                             else [v for k in block for v in daily[k]])
                labels.append((block[0], block[-1]))
            bands = [span(x) for x in grids]
            intervals, lo, hi = scales(prices, bands)
            for i, ((a, b), (c, d)) in enumerate(zip(bands, intervals)):
                details.append(dict(quarter="2025Q"+str(i+1), lag=lag, frequency=kind,
                                    start=labels[i][0], end=labels[i][1], observations=len(grids[i]),
                                    min_cny_t=a, max_cny_t=b, mean_cny_t=fmean(grids[i]),
                                    min_scale=c, max_scale=d, joint_lower=lo, joint_upper=hi,
                                    compatible=fits(lo, hi)))

            n = max(map(len, grids))

            def ok(ratio):
                # Common upper bound on the multiple of each window's own equal weight.
                boxes = [span(x, min(1.0, ratio*n/len(x))) for x in grids]
                return fits(*scales(prices, boxes)[1:])

            z = threshold(ok, 1.0/n)
            checks.append(dict(lag=lag, frequency=kind, fits=fits(lo, hi),
                               pre_july_only=fits(*scales(prices[:2], bands[:2])[1:]),
                               equal_weights=fits(*scales(prices, [(fmean(g),)*2 for g in grids])[1:]),
                               min_peak_over_uniform=None if z is None else round(z*n, 6)))
    return details, checks


def firm_cross_check(home, quarterly):
    m = mapped(measurement(home, "联合观察月表.csv"), "month")
    daily = {t: [] for t in PERIOD}
    seen = set()
    for v in measurement(home, "daily_local.csv", "计算结果"):
        t = v["month"]
        if t not in daily or not v["sc6_cny"]:
            continue
        require(v["date"][:7] == t and v["date"] not in seen, "Date mismatch or duplicate")
        seen.add(v["date"])
        quote = float(v["sc6_cny"])
        close(quote, float(v["sc6_usd"])*float(v["cny_per_usd"]))
        daily[t].append(quote)
    monthly = {}
    for t, g in daily.items():
        require(len(g) == int(m[t]["quote_days"]) > 0, "SC6 quote count")
        monthly[t] = fmean(g)
        close(monthly[t], float(m[t]["sc6_cny"]))

    require([v["季度"] for v in quarterly] == [f"2025Q{i}" for i in range(1, 5)], "Quarter list")
    require([v["统计期"] for v in quarterly] == ["期内"]*3+["期后"], "Hold out Q4")
    native, prices = [], []
    for i, v in enumerate(quarterly[:3]):
        require(v["来源"] == "YS2026" and v["PDF页"] == "2", "Quarterly source")
        sale = float(v["碳酸锂不含税售价元吨"])
        purchase = float(v["锂盐业务锂辉石采购均价元吨"])
        rev, cost = float(v["营业收入万元"]), float(v["营业成本万元"])
        low = (cost-.5)*(sale-.5)/(rev+.5)
        high = (cost+.5)*(sale+.5)/(rev-.5)
        close(low, float(v["隐含销售成本下限元吨"]), 0.000051)
        close(high, float(v["隐含销售成本上限元吨"]), 0.000051)
        prices.append(purchase)
        block = PERIOD[3+3*i:6+3*i]
        native.append(dict(quarter=v["季度"], ore_purchase_cny_t=purchase,
                           sc6_mean_cny_t=fmean(monthly[k] for k in block),
                           sales_cost_low_cny_t=low, sales_cost_high_cny_t=high,
                           opposite_robust=(i > 0 and prices[-2]-.5 > purchase+.5
                                            and native[-1]["sales_cost_high_cny_t"] < low),
                           contract_trial_period=(i==2), source="YS2026 p2; p3; p10; p12"))
    detail, checks = native_windows(daily, monthly, prices)
    pairs = [[(monthly[PERIOD[j-1]], monthly[PERIOD[j]]) for j in range(k, k+3)]
             for k in (3, 6, 9)]
    intervals = mixed(prices, pairs)
    boundary = threshold(lambda cap: bool(mixed(prices, pairs, cap)), 1/3)
    stats = dict(quarters=len(native), valid_quote_days=len(seen),
                 opposite_ore_down_sales_cost_up=sum(r["opposite_robust"] for r in native),
                 separate_fixed_windows=checks, mixed_current_share=intervals,
                 mixed_unrounded_share=mixed(prices, pairs, half=0),
                 mixed_min_peak_month_weight=boundary, quarterly_to_monthly_allocations=False,
                 scope="Ex post compatibility of nominal SC6 CNY/t with one positive conversion "
                       "and unrestricted purchase timing per quarter. The two-month mix is an "
                       "exploratory restriction, not an estimated contract or physical response. "
                       "Q3 coincides with a partial post-pricing trial. Sales cost includes tolling.")
    return stats, native, detail


def build(home: Path):
    home = Path(home)
    sup = read(SUP)
    folder = home/"缺口补采_20261217"

    def load(file):
        return rows(folder/file, sup["tables_read_or_catalogued"][file])

    originals = set()
    for section, listing, field in (("企业与气价", "01_来源与排除清单.csv", "本地文件"),
                                    ("企业生产补充", "01_来源与用途.csv", "文件")):
        for v in load(section+"/"+listing):
            if v["编号"] in ("RH2023", "YS2026", "YSaudit") or v["编号"].startswith("KD"):
                p = (folder/section/v[field]).resolve()
                require(p.is_relative_to(folder.resolve()) and digest(p)==v["SHA256"], "PDF hash mismatch")
                originals.add(v["编号"])
    require({"RH2023", "YS2026", "YSaudit"} <= originals, "Missing corporate disclosures")
    events = [v for v in load("企业与气价/06_投产与采购事件.csv")
              if v["事项"] in ("锂精矿定价", "定价对照", "后点价", "结算", "会计映射")]
    require(len(events) == 5 and any(v["期间"]=="2025-07起" for v in events), "Contract archive")
    stats, native, detail = firm_cross_check(home, load("企业与气价/05_永杉季度碳酸锂与锂矿.csv"))
    gas = [v for v in load("企业与气价/02_容汇公司能源采购.csv") if v["物料"]=="天然气"]
    require([v["年"] for v in gas] == ["2020", "2021", "2022"], "Annual gas")
    for v in gas:
        require(v["计量单位"]=="立方米" and v["来源"]=="RH2023", "Annual gas units")
        close(float(v["披露单价元每单位"]), float(v["采购额万元"])*10000/float(v["采购量"]), .005)
    firm = load("企业生产补充/03_蓝科单季差分.csv")
    cumulative = mapped(load("企业生产补充/02_蓝科原始累计.csv"), "截至季度")
    require([v["季度"] for v in firm] == [f"{2022+i//4}Q{i%4+1}" for i in range(15)], "Brine quarter")
    direction = []
    for i, v in enumerate(firm):
        t = v["季度"]
        require(cumulative[t]["来源"] == v["当期文件"] and v["当期文件"] in originals, "Quarter source")
        for key in ("产量吨", "销量吨"):
            before = 0 if t.endswith("Q1") else float(cumulative[firm[i-1]["季度"]]["累计"+key])
            close(float(v[key]), float(cumulative[t]["累计"+key])-before)
        if i:
            prev = firm[i-1]
            signs = []
            for k in ("产量", "销量"):
                delta = float(v[k+"吨"])-float(prev[k+"吨"])
                step = float(prev[k+"半步界吨"])+float(v[k+"半步界吨"])
                signs.append(1 if delta > step else -1 if delta < -step else 0)
            direction.append(dict(quarter=t, production_sign=signs[0], sales_sign=signs[1],
                                  opposite=signs[0]*signs[1]<0, ambiguous=0 in signs,
                                  inventory_flag=v["库存对照"], source=v["当期文件"]))
    summary = dict(procurement=stats, gas_annual_only=len(gas),
                   brine=dict(quarter_pairs=len(direction), opposite=sum(r["opposite"] for r in direction),
                              unresolved=sum(r["ambiguous"] for r in direction),
                              inventory_exceptions=[r["quarter"] for r in direction
                                                    if r["inventory_flag"]=="超出显示精度"]),
                   scope="Gas is annual company procurement. Brine output and sales are distinct from "
                         "spodumene. No native series is repeated monthly or pooled across firms.")
    return summary, {"永杉采购与销售成本.csv": native, "采购窗口对照.csv": detail,
                     "企业合同口径.csv": events, "容汇年度购气核验.csv": gas, "蓝科产销方向.csv": direction}
