"""Public filings only. Separate sale, shipment, title and annual stock boundaries."""
import argparse
import hashlib
import re
from pathlib import Path
from urllib.request import urlopen

from .record import (ROOT, VERIFY, check_hashes, close, digest, fingerprints, finish,
                     private_directory, read, require, write_json)

REF = ROOT / "references/lc_evidence_firm_stock_clearance_20261220.json"
OUT = VERIFY / REF.name
GRID = VERIFY / "lc_evidence_reserved_grid_20261220.json"
WH_REG = ROOT / "references/lc_phase1_gfex_extra_20261216.json"
FILES = [WH_REG, Path(__file__).resolve(), REF, GRID, Path(__file__).with_name("reserved.py")]
SALTS = ("碳酸锂", "氢氧化锂")
# Literal anchors, not numerical entries for the quantity tests.
NOTES = {
    ("RJ23", 14): "合并范围内的锂盐业务以长和华锂为运营主体",
    ("RJ23", 16): "产品为电池级锂盐",
    ("RJ24", 13): "合并范围内的锂盐业务以长和华锂为运营主体",
    ("RJ25", 9): "产品为电池级碳酸锂，产能为3,000吨/年",
    ("RJ25", 10): "粗制碳酸锂或工业级碳酸锂外购",
    ("RJ25", 15): "合并范围内的锂盐业务以长和华锂为运营主体",
    ("RJ25", 20): "锂盐4,470,587.25",
    ("RJ25", 21): "电池级碳酸锂套期保值业务尚未进行交割",
    ("RJ25", 22): "合并范围是否发生变动□是☑否",
    ("RJ25", 27): "货币资金29,822,854.57银行承兑汇票保证金及利息合计29,822,854.57",
    ("RJ25", 28): "碳酸锂期货27,521.2800-6,383.77",
    ("RJ25", 56): "向关联人采购原材料采购锂盐",
    ("RJ25", 102): "按照经双方确认的数量和销售合同约定的价格确认",
    ("RJ25", 115): "委托加工物资25,786,948.44",
    ("RJ25", 143): "碳酸锂期货合约的数量与碳酸锂存货数量总体匹配",
    ("RJ25", 146): "成都融捷锂业加工锂盐产品",
    ("RJ26Q1", 2): "上年度末套保业务完成交割所致",
    ("RJ26Q1", 3): "上年度末套保业务交割及本期新增套保业务",
    ("RJH", 2): "现货库存及采购、销售或贸易订单",
    ("YS23", 15): "减少库存积压以降低库存成本",
    ("YS24", 14): "碳酸锂订单较为稳定，公司排产相对增加",
    ("YS25", 18): "安全库存量随着增加",
    ("YS22B", 14): "半成品11,985.82委托加工物资595.13",
    ("YS22B", 15): "通常采用先款后货的信用政策",
    ("YS22B", 19): "有销售订单支撑的存货",
    ("JUN", 2): "表中数据统计包含受托加工业务",
    ("JUN", 3): "当月销售次月回款",
    ("AUG", 55): "通过控股子公司湖南永杉开展",
    ("AUG", 65): "深加工锂产品103.011,421.5729,309.69",
    ("AUG", 66): "业务模式由自主采购转为以代理合作为主",
    ("AUG", 68): "公司不负责仓储保管与物流配送，且未获取交易商品的控制权",
    ("AUG", 69): "2024年度1蜂巢能源科技（上饶）有限公司碳酸锂、氢氧化锂",
    ("AUG", 73): "交付产品来源于自产或外购、仓库发货或供应商直接发货",
    ("AUG", 74): "代理业务模式下公司向客户转让商品前不取得商品控制权",
    ("AUG", 75): "主要为在途物资（锂辉石）",
    ("AUG", 78): "具体交货数量由下游客户根据生产计划以订单确认",
    ("AUG", 83): "除部分辅助材料、低值易耗品和包装物外均有对应订单支撑",
    ("AUG", 90): "8月1日开始碳酸锂的生产",
    ("AUD", 54): "除部分辅助材料、低值易耗品和包装物外均有对应订单支撑",
    ("PRO", 59): "由委托方组织采购锂矿资源或工业级碳酸锂",
}


def warehouse(year, data):
    """Mirror is a secondary check on labels. Missing rows are not zero-filled."""
    names = {"last": "lastWbillQty", "reg": "regWbillQty", "logout": "logoutWbillQty",
             "today": "wbillQty", "diff": "diff"}
    require(data, "Missing warehouse data")
    count = reg = logout = zero = 0
    prior = None
    for day, doc in sorted(data.items()):
        require(day == doc["data_date"] and day.startswith(str(year)+"-"), day)
        summary, rows = doc["summary"]["lc"], doc["details"]["lc"]
        require(doc["source"] in ("GFEX warehouse daily", "广州期货交易所 仓单日报") and
                summary["code"] == "LC" and summary["variety"] == "碳酸锂", day)
        require(len(rows) == len({r["warehouse"] for r in rows}), "Duplicated sites")
        for r in rows:
            require(all(type(r[k]) == int and (k == "diff" or r[k] >= 0) for k in names), day)
            require(r["today"]-r["last"] == r["diff"] == r["reg"]-r["logout"], day)
        require(all(sum(r[k] for r in rows) == summary[v] for k, v in names.items()), day)
        require(prior is None or prior == summary["lastWbillQty"], "Daily stock discontinuity")
        prior = summary["wbillQty"]
        group = next((r for r in rows if r["warehouse"] == "融捷集团"), None)
        if group is not None:
            count += 1
            reg += group["reg"]
            logout += group["logout"]
            zero += int(group["today"] == 0)
        if day == f"{year}-12-31":
            require(group is not None, "Missing year-end warehouse")
    require(max(data) == f"{year}-12-31", "No endpoint")
    return dict(days=len(data), group_rows=count, shown_zero=zero,
                registrations_seen=reg, cancellations_seen=logout,
                end_group_lots=group["today"], end_market_lots=prior)


def issuer_or_warehouse(t):
    title = "融捷集团指融捷投资控股集团有限公司，公司控股股东"
    require(all(title in t[k, 5] for k in ("RJ24", "RJ25")), "Legal names")
    require("广期所发〔2024〕316号" in t["JF", 0], "Member reprint")
    for key in ("JF", "CF"):
        require("融捷投资控股集团有限公司位于四川省成都市邛崃市" in t[key, 0] and
                "标准仓单最大量由300吨增加至600吨" in t[key, 0], key)
    require("40手，折合现货40吨" in t["UNIT", 0], "Lot unit")
    y24 = warehouse(2024, t["WH24", 0])
    y25 = warehouse(2025, t["WH25", 0])
    close(numbers(t["HT", 1], r"截至12月31日，碳酸锂仓单量(\d+)手")[0], y24["end_market_lots"])
    for p in (4, 24):
        close(numbers(t["WK", p], r"12月31日，广期所碳酸锂注册仓单(\d+)吨")[0], y25["end_market_lots"])
    return [y24, y25]


def pages(folder, fetch):
    import pypdfium2 as pdf

    folder.mkdir(exist_ok=True, parents=True)
    text = {}
    for key, src in read(REF).items():
        require(Path(src["file"]).name == src["file"], "Source basename")
        path = folder / src["file"]
        if key.startswith("WH"):
            prev = next(r for r in read(WH_REG)["files"] if r["name"] == path.name)
            require(prev["url"] == src["url"] and prev["sha256"] == src["sha256"], key)
        if fetch and not path.exists():
            url = src["url"]
            require(url.startswith("https://"), key)
            with urlopen(url, timeout=60) as r:
                require(r.url == url, "Redirect")
                data = r.read()
            require(hashlib.sha256(data).hexdigest() == src["sha256"], key)
            with path.open("xb") as f:
                f.write(data)
        require(digest(path) == src["sha256"] and path.stat().st_size == src["bytes"], key)
        if path.suffix == ".html":
            text[key, 0] = path.read_text(encoding="utf8")
            continue
        if path.suffix == ".json":
            text[key, 0] = read(path)
            continue
        with pdf.PdfDocument(path) as doc:
            for j in src["pages"]:
                p = doc[j-1]
                t = p.get_textpage()
                try:
                    text[key, j] = re.sub(r"\s+", "", t.get_text_bounded())
                finally:
                    t.close()
                    p.close()
    return text


def numbers(text, pattern):
    matches = list(re.finditer(pattern, text))
    require(len(matches) == 1, pattern)
    return [float(n.replace(",", "")) for n in matches[0].groups()]


def annual_columns(text):
    two = r"(-?[\d,]+\.\d{2})"
    three = r"([\d,]+\.\d{3})"
    panel = {"RJ": [], **{k: [] for k in SALTS}}
    for i, j in enumerate([26, 26, 23, 21]):
        label = "冶炼及压延加工" if not i else "加工及冶炼"
        key = f"RJ{22+i}"
        v, v0, _, q, q0, _, s, s0, growth = numbers(
            text[key, j], f"有色金属{label}行业销售量吨" + two*3 +
            "%生产量吨" + two*3 + "%库存量吨" + two*3 + "%")
        if i:
            last = panel["RJ"][-1]
            require([q0, v0, s0] == [last[k] for k in ("Q", "V", "S")], key)
        panel["RJ"].append(dict(year=2022+i, Q=q, V=v, S=s, yoy_pct=growth))
    for i, j in enumerate([16, 14, 14, 18]):
        for salt in SALTS:
            q, v, s, _, _, growth = numbers(text[f"YS{22+i}", j], salt+"吨"+three*3+two*3)
            panel[salt].append(dict(year=2022+i, Q=q, V=v, S=s, yoy_pct=growth))

    for k, p, s in [("AUG", 89, 55), ("AUD", 60, 27)]:
        for y in range(2023, 2026):
            _, qc, _, _, qh = numbers(text[k, p], str(y)+"年度碳酸锂"+two*3+"%氢氧化锂"+two*2)
            for salt, quantity in zip(SALTS, [qc, qh]):
                close(quantity, panel[salt][y-2022]["Q"], .0055)
        for salt in SALTS:
            sales, = numbers(text[k, s], salt+"销量"+two+"吨")
            close(sales, panel[salt][-1]["V"], .0055)
    return panel


def extract(t):
    for page, anchor in NOTES.items():
        require(anchor in t[page], str(page))
    two = r"(-?[\d,]+\.\d{2})"
    j = t["JUN", 2]
    require("氢氧化锂碳酸锂小计"*4 in j, "Order of products")
    # Each amount has a comma and exactly three digits on the right.
    n = r"(\d{1,3},\d{3})"
    prices = numbers(j, "销售均价不含税（元/吨）" + (2*n+"/")*4 + "/")
    rev = numbers(j, "营业收入（万元）" + n*13 + "营业成本")
    qtrs = []
    for i in range(4):
        h, c, total = rev[3*i:3*i+3]
        close(h+c, total, 1.5)
        qtrs.append(dict(quarter=i+1, carbonate_yuan_t=prices[2*i+1],
                         hydroxide_yuan_t=prices[2*i], carbonate_wan=c, hydroxide_wan=h))
    close(sum(rev[2:12:3]), rev[12], 2.5)
    other = t["YS22B", 14]
    merchandise = [numbers(other, "——"+k+two)[0] for k in SALTS]
    volume, orders, coverage = numbers(other, "库存商品数量"+two+"吨，在手订单"+two+"吨，覆盖率为"+two)
    close(sum(merchandise), volume, .015)
    close(100*orders/volume, coverage, .02)
    t77 = t["AUG", 77]
    total, = numbers(t77, "合计"+two+"100.00%17,616.34")
    transit, recent, older = numbers(t77, "在途物资"+two+"---6,352.01-库存商品"+two*2)
    liability, = numbers(t["RJ25", 144], "交易性金融负债："+two+"元")
    old, = numbers(t["RJ26Q1", 2], "交易性金融负债—"+two+"-100.00%")
    change, = numbers(t["RJ25", 29], "库存碳酸锂尚未交割的变动金额为"+two+"万元")
    close(liability, old)
    close(liability, -change*10000, 50)
    return dict(group_warehouse=issuer_or_warehouse(t), panel=annual_columns(t),
                quarters=qtrs, goods_2022_t=merchandise, orders_2022_t=orders,
                book_2025_wan=dict(goods=round(recent+older, 2), transit=transit, total=total),
                rj_2025_yuan=dict(derivative_liability=liability,
                    related_salt_purchase=numbers(t["RJ25", 146], "成都融捷锂业采购锂盐产品"+two)[0],
                    processing=numbers(t["RJ25", 146], "成都融捷锂业加工锂盐产品"+two)[0]))


def annual_lp(panel, design, with_processing_q, with_processing_v, settled,
              objective, h, zero_free=False, survival=.99, with_processing_s=None):
    """One linked monthly account, no statistical estimation. All boundary orders open.

    Two accounting slack variables are hypothetical finished-product inflows
    and withdrawals. No optimality, capacity restrictions or policy envelopes.
    """
    import numpy as np
    from scipy.optimize import linprog

    n = 12*(len(panel)-1)
    e, tau, lag = (design[k] for k in ("advance", "processing", "second"))
    kq = 1-(1-with_processing_q)*tau
    kv = 1-(1-with_processing_v)*tau
    require(n >= 12 and 0 < survival <= 1 and objective in ("gross", "in", "peak"), "LP inputs")
    require(all(0 <= x <= 1 for x in (e, tau, lag, with_processing_q, with_processing_v))
            and (with_processing_s is None or 0 <= with_processing_s <= 1), "LP coverage")
    # Inclusive columns I[0:n], C[-1:n], Q, flexible, inflow, withdrawal, peak.
    m = np.eye(6*n+4)
    peak, m = m[-1], m[:-1]
    inv, orders, q, flex, inbound, outbound = np.split(m, [n+1, 2*n+3, 3*n+3, 4*n+3, 5*n+3])
    due = (1-lag)*orders[1:]+lag*orders[:-1]
    early = e*due/survival
    current = (1-e)*due[:-1]+early[1:]
    eq = q+survival*inv[:-1]+inbound-inv[1:]-flex-current-outbound
    if zero_free:
        eq = np.vstack((eq, inv))
    lhs, rhs = [], []

    def le(x, b):
        lhs.append(x)
        rhs.append(b)

    if objective == "peak":
        eq = np.vstack((eq, (inbound+outbound).sum(axis=0)))
        for row in inv:
            le(row-peak, 0.)
    for row in tau*current-q:
        le(row, 0.)  # nonnegative own production
    sk_min, sk_max = 1-tau, 1.
    if with_processing_s is not None:
        sk_min = sk_max = 1-tau*(1-with_processing_s)
    for j, b in enumerate(panel):
        t = 12*j
        le(inv[t]+sk_min*early[t], b["S"]+h)
        le(-inv[t]-sk_max*early[t], -b["S"]+h)
        if not j:
            continue
        s = slice(t-12, t)
        vs = current if settled else due[:-1]
        for block, value in [(q[s]-(1-kq)*current[s], b["Q"]), (flex[s]+kv*vs[s], b["V"])]:
            aggregate = block.sum(axis=0)
            le(aggregate, value+h)
            le(-aggregate, -value+h)
    g, b = np.array(lhs), np.array(rhs)
    c = peak if objective == "peak" else inbound.sum(axis=0)
    if objective == "gross":
        c += outbound.sum(axis=0)
    fit = linprog(c, g, b, eq, np.zeros(len(eq)), bounds=(0., None), method="highs")
    if fit.status == 2:
        require(zero_free or objective == "peak", "No feasible unrestricted reconciliation")
        return None
    require(fit.success, fit.message)
    # Dual feasibility and objective agreement guard against reporting a mere
    # feasible cost as an unavoidable minimum. No invented paths are returned.
    z, mu, lam = fit.x, fit.ineqlin.marginals, fit.eqlin.marginals
    residual = max(np.max(np.abs(eq@z)), np.max(g@z-b), -np.min(z),
                   np.max(mu), np.max(g.T@mu+eq.T@lam-c), abs(c@z-b@mu))
    require(residual <= 1e-6, f"Monthly certificate {residual}")
    return round(round(float(c@z), 8), 5) or 0.


def linked(panel, design):
    result = []
    for name in ("RJ", *SALTS):
        for q in (0, 1):
            for v in (0, 1):
                for settle in (False, True):
                    args = (panel[name], design, q, v, settle)
                    h = .005 if name == "RJ" else .0005
                    incoming = annual_lp(*args, "in", h)
                    gross = annual_lp(*args, "gross", h)
                    zero = annual_lp(*args, "gross", h, zero_free=True)
                    require(0 <= incoming <= gross+1e-5 and (zero is None or gross <= zero+1e-5), "Nested limits")
                    peaks = {}
                    if gross == 0.:
                        for key, s in [("variable", None), ("seller", 0), ("all", 1)]:
                            peaks[key] = annual_lp(*args, "peak", h, with_processing_s=s)
                        require(peaks["variable"] is not None, "Missing feasible peak")
                    result.append(dict(product=name, Q_incl=q, V_incl=v,
                                       clock="new" if settle else "physical", min_in=incoming,
                                       min_gross=gross, min_gross_zero_free=zero,
                                       no_extra_peak=peaks))
    return result

def sign_bound(panel, h, tau, survival=.99):
    """Stable partial inclusion, even if Q and V use different coverage.

    For every year j, A_j = sales - Q + r*delta(Y) has a common sign
    when I=0, scope coefficients are stable, and no other flows enter.
    Relax the sign and r independently. Over [-tau/k,1/k] minimize the
    worst violation allowing all four numbers per year to round favorably.
    """
    from itertools import combinations

    require(0 <= tau < 1 and 0 < survival < 1 and len(panel) >= 2 and h >= 0, "Sign inputs")
    lines = [(b["V"]-b["Q"], b["S"]-a["S"]) for a, b in zip(panel, panel[1:])]
    low, high = -tau/(1-tau), 1/(1-tau)
    knots = {low, 0., 1., high}
    for (a, b), (c, d) in combinations(lines, 2):
        if b != d:
            knots.add((c-a)/(b-d))
    # On either side of 0 all lines have the same rounding allowance.
    # Include intersections with the zero lower bound for both signs.
    for a, b in lines:
        for p in (-2*h, 2*h):
            for q in (-2*h, 2*h):
                if b != q:
                    knots.add((p-a)/(b-q))
    # Piecewise affine / positive affine has no strict interior minimum.
    results = {}
    for direction, name in ((1, "nonnegative"), (-1, "nonpositive")):
        trials = []
        for r in sorted(knots):
            if low <= r <= high:
                errors = [max(0., -direction*(a+b*r)-2*h*(1+abs(r))) for a, b in lines]
                need = max(errors)
                trials.append((need, need/(abs(1-r)+12*(1-survival)), r))
        breach, _, ratio = min(trials)
        peak_row = min(trials, key=lambda t: t[1])
        results[name] = dict(min_violation=breach, r_violation=ratio, peak_bound=peak_row[1],
                             r_peak=peak_row[2])
    return dict(by_sign=results, violation=min(v["min_violation"] for v in results.values()),
                peak=min(v["peak_bound"] for v in results.values()))


def yoy_possible(s0, s1, pct, h0, h1):
    lo = 100*((s1-h1)/(s0+h0)-1)
    hi = 100*((s1+h1)/(s0-h0)-1)
    return lo <= pct+.005 and hi >= pct-.005


def margins(initial, q, v, end, h, tau):
    """Positive => excluded, even with independent half-place errors and no loss.

    Sellers' share k=1-tau. Any reported stock lies in [I+B, I+B+H].
    Q and V either both include or both omit tolls, or have the same
    intermediate inclusion share. The last two checks relax even that.
    """
    require(0 <= tau < 1 and min(initial, q, v, end) >= h >= 0, "Range")
    k = 1-tau
    g = end-initial-q+v
    # If V counts deliveries and all processing is reported, hidden *opening*
    # stock can be at most tau/k times observed opening. With no processing
    # reported, the closing survey could add up to tau times observed close.
    all_delivery = end-initial/k-q+v-(3+1/k)*h
    seller_delivery = k*end-initial-q+v-(k+3)*h
    # If V counts new settlements, g <= E_end <= V/k. Also g <= S_end.
    # Compute the worst lower endpoint for each linear form *after* cancellation.
    early_vs_v = k*(end-initial-q)-tau*v-(3*k+tau)*h
    v_vs_input = v-initial-q-3*h
    # Whatever the sale clock, S_seller,end <= S_seller,open + Q_seller.
    no_sales = k*end-initial-q-(2+k)*h
    # With physical deliveries at least k*V must come from sellers.
    any_delivery = k*(end+v)-initial-q-(2+2*k)*h
    return dict(gap=g, gap_low=g-4*h, gap_high=g+4*h,
                no_sales_full=end-initial-q-3*h,
                delivery_all=all_delivery, delivery_seller=seller_delivery,
                delivery_any_matched=min(all_delivery, seller_delivery),
                settled_excess_sales=v_vs_input, settled_excess_reserved=early_vs_v,
                settlement_any_matched=max(v_vs_input, early_vs_v),
                no_sales_mixed=no_sales, delivery_mixed=any_delivery)


def fixed_units(y23, y24, y25, h=.0005):
    """Changing signs over 2024/25 cannot be explained by any fixed u,v>=0."""
    def bounds(a, b):
        q, v, ds = b["Q"], b["V"], b["S"]-a["S"]
        require(q > h and min(v, ds) > 2*h, "Two increasing year-end stocks")
        return dict(stock_change=[(ds-2*h)/(q+h), (ds+2*h)/(q-h)],
                    sales=[(v-h)/(q+h), (v+h)/(q-h)])

    x, y = bounds(y23, y24), bounds(y24, y25)
    dx = x["sales"][0]-y["sales"][1]
    dy = x["stock_change"][0]-y["stock_change"][1]
    # If p = u - v*x + error, dx>0 implies err24 - err25 >= dy.
    return dict(y2024=x, y2025=y, max_abs_error_over_Q_min=max(0, dy/2) if dx > 0 else 0.)


def ratios(quarters, salt, annual):
    """Ratios only test a volume-weighted price hypothesis. No actual quarterly tonnage."""
    est = []
    for row in quarters:
        p, r = row[salt+"_yuan_t"], row[salt+"_wan"]
        require(p > .5 and r > .5, salt)
        est.append(dict(quarter=row["quarter"], salt=salt,
                        low=10000*(r-.5)/(p+.5), mid=10000*r/p,
                        high=10000*(r+.5)/(p-.5)))
    lo, mid, hi = [sum(row[key] for row in est) for key in ("low", "mid", "high")]
    return dict(rows=est, annual_ratio_t=[lo, mid, hi],
                annual_distance_t=max(0., lo-annual-.0005, annual-.0005-hi))


def tidy(x):
    if isinstance(x, dict):
        return {k: tidy(v) for k, v in x.items()}
    if isinstance(x, list):
        return [tidy(v) for v in x]
    if isinstance(x, float):
        return round(x, 9) or 0.
    return x


def compute(facts):
    design = next(v["design"] for v in read(GRID)["cases"] if v["id"] == 26)
    tau = design["processing"]
    require(tau == .5 and design["advance"] == .25, "R26")
    panel = facts["panel"]
    rows = []
    for k in ("RJ", *SALTS):
        sequence = panel[k]
        require([v["year"] for v in sequence] == list(range(2022, 2026)), k)
        h = .005 if k == "RJ" else .0005
        for a, b in zip(sequence, sequence[1:]):
            init, q, v, end = a["S"], b["Q"], b["V"], b["S"]
            require(yoy_possible(init, end, b["yoy_pct"], h, h), f"{k} {b['year']}")
            data = margins(init, q, v, end, h, tau)
            rows.append(dict(product=k, year=b["year"], opening=init, output=q, sales=v,
                             end=end, half_place=h, **data))
    lc = SALTS[0]
    goods = {}
    for k, y in zip(SALTS, facts["goods_2022_t"]):
        s22, s23 = panel[k][:2]
        goods[k] = dict(merchandise_minus_reported_t=y-s22["S"],
                        subsequent_yoy_matches_goods=yoy_possible(y, s23["S"], s23["yoy_pct"],
                                                                  .005, .0005))
    book = facts["book_2025_wan"]
    rj = facts["rj_2025_yuan"]
    require(rj["processing"] > 0 and rj["related_salt_purchase"] > 0, "Business scope")
    checks = {k: ratios(facts["quarters"], n, panel[k][-1]["V"])
              for k, n in zip(SALTS, ("carbonate", "hydroxide"))}
    warehouse_test = []
    for b, wh in zip(panel["RJ"][-2:], facts["group_warehouse"]):
        lots = wh["end_group_lots"]
        require(lots > 0 and b["S"] > .005, "Warehouse bounds")
        warehouse_test.append(dict(year=b["year"], group_t=lots,
                                   group_outside_report_min=max(0., lots-b["S"]-.005),
                                   closing_outside_group_min=max(0., b["S"]-.005-lots),
                                   max_fraction_of_group=min(1., (b["S"]+.005)/lots),
                                   max_fraction_of_stock=min(1., lots/(b["S"]-.005))))
    sign_cases = {k: sign_bound(v, .005 if k == "RJ" else .0005, tau) for k, v in panel.items()}
    # Alternative initial stock only, widening all cells to the supplement's precision.
    alternative = [dict(S=facts["goods_2022_t"][0]), *panel[lc][1:]]
    sensitivity = {str(h): sign_bound(panel[lc], h, tau)["peak"] for h in (.5, 1., 2., 3.)}
    return tidy(dict(facts=facts, group_envelopes=warehouse_test, design_R26=design, annual=rows, goods_2022=goods,
                     YS_2025_lithium_stock_gross_value_shares={k: book[k]/book["total"] for k in ("goods", "transit")},
                     fixed_coverage=sign_cases, YS_lc_peak_sensitivity_t=sensitivity,
                     YS_lc_2022_alternative=sign_bound(alternative, .005, tau),
                     linked_monthly=linked(panel, design), a=.99, primal_dual_tol=1.e-6,
                     conditional_ratios=checks, YS_lc_units=fixed_units(*panel[lc][1:]),
                     simultaneous_negative_2025=all(r["gap_high"] < 0 for r in rows
                                                    if r["product"] in SALTS and r["year"] == 2025),
                     shipment_observed=False, matched_plant_month=False, discretionary_t=None,
                     allocated_t=None, purchased_finished_t=None, hedge_t=None,
                     listed_company_receipts_t=None, tolling_included_in_annual_rows=None,
                     sha256_lf=fingerprints(FILES)))


def tables(record):
    return {"annual.csv": record["annual"],
            "quarter_ratios.csv": [r for s in SALTS for r in record["conditional_ratios"][s]["rows"]]}


def validate(record):
    check_hashes(record, FILES)
    require(compute(record["facts"]) == {k: v for k, v in record.items() if k != "local_sha256"},
            "Recalculation changed")
    items = {(r["product"], r["year"]): r for r in record["annual"]}
    for name, year, gap in [("RJ", 2023, 90.), ("RJ", 2024, 0.), ("RJ", 2025, 2100.),
                            (SALTS[0], 2024, 288.394), (SALTS[0], 2025, -45.779)]:
        close(items[name, year]["gap"], gap)
    require(len(record["group_envelopes"]) == 2 and len(record["linked_monthly"]) == 24,
            "Warehouse or linked case coverage")
    require(all(not row["subsequent_yoy_matches_goods"] for row in record["goods_2022"].values()),
            "Goods and operating stocks differ")
    return record


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--pdf", type=Path)
    cli.add_argument("--out", type=Path)
    cli.add_argument("--fetch", action="store_true")
    cli.add_argument("--publish", action="store_true")
    args = cli.parse_args()
    if not args.pdf:
        require(not (args.fetch or args.publish or args.out), "Supply --pdf and --out")
        validate(read(OUT))
        print("Portable calculations only. No original disclosures read.")
        return
    require(args.out and not args.pdf.resolve().is_relative_to(ROOT), "Keep source PDFs outside repo")
    audit = validate(compute(extract(pages(args.pdf, args.fetch))))
    finish(private_directory(args.out), audit, tables(audit))
    if args.publish:
        write_json(OUT, audit)
    elif OUT.exists():
        require(audit == read(OUT), "New extraction differs")
    print("Rechecked 22 sources, 9 annual bridges, 8 conditional ratios and 24 LP cases.")


if __name__ == "__main__":
    main()
