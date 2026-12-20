"""Trace a rescheduled LFP order through deliveries, costs, stocks and production.

The public audit is arithmetic on official filings. The licensed LC panel and model
are deliberately not inputs. Separate the same filing repeated by two signatories
from genuinely distinct observations. Never expand a quarterly total into months.
"""

import argparse
import hashlib
import re
from datetime import date
from pathlib import Path

from .record import (ROOT, VERIFY, check_hashes, close, digest, fingerprints, finish,
                     private_directory, read, require, write_json)


NAME = "lc_evidence_firm_orders_20261220.json"
REF, REPORT = ROOT / "references" / NAME, VERIFY / NAME
FILES = [Path(__file__).resolve(), REF]
DEC = r"(-?[0-9][0-9,]*\.[0-9]{2})"
BOUNDARIES = dict(
    product="磷酸铁锂",
    seller="湖北万润新能源科技股份有限公司",
    buyer="宁德新能源科技有限公司",
    reused_filing_not_extra_orders=True,
    old_orders_2021_individual_tonnes=None,
    monthly_2022_Q1=None,
    post_June_per_month=None,
    lithium_carbonate_end_use_by_customer=None,
    inventory_legal_title_split=None,
    identified_sector_parameters=False,
)


def official_pages(directory, fetch=False):
    import pypdfium2 as pdf

    require(not directory.resolve().is_relative_to(ROOT), "Use an external PDF directory")
    directory.mkdir(exist_ok=True, parents=True)
    out = {}
    for key, rec in read(REF).items():
        url = rec["url"]
        require(url.startswith(("https://static.sse.com.cn/stock/",
                                "https://static.cninfo.com.cn/finalpage/")), "Official domain")
        p = directory / url.rsplit("/", 1)[-1]
        if fetch and not p.exists():
            import requests

            r = requests.get(url, timeout=45, allow_redirects=False)
            require(r.status_code == 200 and r.content.startswith(b"%PDF-"), "PDF expected")
            require(hashlib.sha256(r.content).hexdigest() == rec["sha256"], "Source revised")
            with p.open("xb") as f:
                f.write(r.content)
        require(p.stat().st_size == rec["bytes"] and digest(p) == rec["sha256"], key)
        doc = pdf.PdfDocument(p)
        try:
            require(len(doc) == rec["pdf_pages"], key)
            for n in rec["pages"]:
                page = doc[n - 1]
                text = page.get_textpage()
                try:
                    out[key, n] = re.sub(r"\s+", "", text.get_text_bounded())
                finally:
                    text.close()
                    page.close()
        finally:
            doc.close()
    return out


def series(text, label, count):
    """Read adjacent published cells with two decimals, preserving negative signs."""
    hits = re.findall(re.escape(label) + DEC * count, text)
    require(len(hits) == 1, label)
    cells = (hits[0],) if count == 1 else hits[0]
    return [float(c.replace(",", "")) for c in cells]


def one(text, label):
    return series(text, label, 1)[0]


def first_amount(text):
    match = re.match(DEC, text)
    require(match is not None, "Amount at beginning of cell")
    return float(match.group(1).replace(",", ""))


def round2(x):
    return round(x, 2) or 0.0


def response(t, auditor):
    """Two filings preserve the same units and dates, even across page breaks."""
    if auditor:
        a, s, b, c, d, e = (t["WRA", i] for i in [32, 33, 34, 35, 37, 39])
        stocks = a + s
    else:
        a, s1, s2, b, c, d, e = (t["WR3", i] for i in [34, 35, 36, 37, 38, 40, 42])
        stocks = s1 + s2

    past = a.split("2021年4-12月公司陆续向宁德新能源交付产品")[1].split("吨，")[0]
    months = [float(v) for v in past.split("吨、")]
    require(len(months) == 9, "Nine 2021 observations")
    totals = c.split("截至2022年6月30日已累计交付")[1]
    require("2022年3月31日支付宁德新能源" in c, "Cash return")
    label = "交货月份2022年4月2022年5月2022年6月合计交货数量（吨）"
    q2 = series(c, label, 4)
    require("2022年3月23日" in d and "12个月内完成" in d, "Replacement term")
    # Single row: ten-digit reference, net CNY/kg, tonnes, net CNY.
    order = re.search(r"货物数量（吨）净值（元）[0-9]{10}" + DEC * 3, d)
    require(order is not None, "New order")
    price, tonnes, value = [float(x.replace(",", "")) for x in order.groups()]
    require("2022年1-3月2022年4-5月2022年1-5月合计数量" in e, "Cost periods")
    pnl = {k: series(e, title, 3) for k, title in [
        ("delivered_t", "合计数量"), ("revenue_wan", "营业收入①"),
        ("cost_wan", "营业成本②"), ("gross_wan", "毛利③=①-②"),
    ]}

    inventory = {}
    for year, customers in [
        ("2020", ["宁德时代", "比亚迪", "宁德新能源", "亿纬锂能", "万向一二三", "其他客户"]),
        ("2021", ["宁德时代", "比亚迪", "赣锋锂电", "中航锂电", "其他零星客户"]),
    ]:
        part = stocks.split(year + "年末已对应订")[1].split("合计", 1)
        by_order, rest = part[0].split("未对应订单")
        inventory[year] = dict(
            customers_t={k: one(by_order, k) for k in customers},
            assigned_t=one(by_order, "小计"), unassigned_t=one(rest, "小计"),
            needs_rework_t=one(rest, "磷酸铁锂（山东鑫动能）") if year == "2021" else None,
            impaired_t=one(rest, "磷酸铁锂"), debt_goods_t=one(rest, "磷酸铁锂（浩普瑞物料）"),
            total_t=first_amount(part[1]),
        )
    return dict(
        order_t=tonnes, net_cny_kg=price, net_cny=value,
        refund_cny=one(c, "2022年3月31日支付宁德新能源"),
        apr_to_jun_t=q2[:3], q2_total_t=q2[3], q2_text_t=first_amount(totals),
        june_open_t=one(c, "剩余未交付数量"), actual=pnl, lfp_inventory=inventory,
        raw_lc_2021_end_t=one(b, "碳酸锂结存数量"),
    ), months


def production(t):
    a, b = t["WR1", 104].split("2021年1-9月1山东鑫动能")
    b += t["WR1", 105].split("2020年度")[0]
    fields = {
        "own_t": "磷酸铁锂自产产量", "outsourced_t": "委托加工产量",
        "total_t": "产量合计", "capacity_t": "产能", "sales_t": "销量",
    }
    periods = {}
    for i, (period, prod, lc, toll) in enumerate([
        ("FY", t["WRY", 198], t["WRY", 201], a),
        ("M9", t["WR9", 182], t["WR9", 185], b),
    ]):
        item = prod[prod.index("磷酸铁锂自产产量"):].split("磷酸铁自产产量")[0]
        lc = lc[lc.index("碳酸锂采购量（吨）"):].split("占原材料")[0]
        r = {k: one(item, label) for k, label in fields.items()}
        r.update(lc_qty_t=one(lc, "碳酸锂采购量（吨）"), lc_spend_wan=one(lc, "采购金额（万元）"))
        r["own_capacity_t"] = series(t["WR1", 103], "自产产能", 2)[i]
        r["plants_t"] = {
            "山东鑫动能": one(toll.split("2中航信诺")[0], "磷酸铁锂"),
            "中航信诺": one(toll, "中航信诺磷酸铁锂"),
            "圣钒科技": one(toll, "圣钒科技磷酸铁锂"),
        }
        for field, page, label in [
            ("own_t", 103, "磷酸铁锂自产产量"), ("total_t", 94, "产量磷酸铁锂"),
            ("sales_t", 126, "磷酸铁锂销售量（吨）②"), ("lc_qty_t", 94, "采购量碳酸锂"),
        ]:
            close(r[field], series(t["WR1", page], label, 2)[i])
        periods[period] = r
    return periods


def purchase_versions(t):
    """LC orders only. Compare status labels, not quantities or imputed delivery days."""
    registries = {}
    for key, first in (("WR6", 442), ("WR8", 443), ("WRY", 448)):
        block = "".join(t[key, n] for n in range(first, first + 5))
        block = block.split("一、重大合同")[1].split("（二）销售合同")[0]
        require("4,000万元以上或" in block, "Material contracts only")
        if key == "WRY":
            require("采购合同截至2022年8月11日" in block, "Status date")
        else:
            require("招股说明书签署日期【】年【】月【】日" in t[key, 3], "Early cutoff unobserved")
        pattern = (r"([0-9]+)([^0-9]{5,65})订单合同碳酸锂" + DEC +
                   r"(\d{4}/\d+/\d+)(履行完毕|正在履行)")
        rows = {}
        for n, who, amount, signed, status in re.findall(pattern, block):
            require("公司" in who and int(n) not in rows, "Contract parties and row")
            rows[int(n)] = (who, signed, amount, status)
        require(len(rows) == block.count("订单合同碳酸锂") > 0, key)
        registries[key] = rows

    final = registries["WRY"]
    prior = {}
    for key, table in registries.items():
        require(prior.keys() <= table.keys() <= final.keys(), "Unexpected omission")
        for n, row in table.items():
            require(row[:3] == final[n][:3], "Row, supplier + buyer, date, amount")
            if n in prior and prior[n][3] == "履行完毕":
                require(row[3] == "履行完毕", "Reversal in reported status")
        prior = table

    detail = [dict(row=n, parties=who, signed=signed, wan=amount.replace(",", ""),
                   **{k: rows[n][3] if n in rows else None for k, rows in registries.items()})
              for n, (who, signed, amount, _) in final.items()]
    # Include all groups, not only the two with mixed outcomes.
    groups = {}
    for row in detail:
        pair = (row["parties"], row["signed"])
        groups.setdefault(pair, []).append(row["WRY"])
    pairs = [dict(parties=k[0], signed=k[1], completed=v.count("履行完毕"),
                  pending=v.count("正在履行")) for k, v in groups.items() if len(v) > 1]
    summary = {k: dict(n=len(rows), ongoing=[i for i, v in rows.items() if v[3] == "正在履行"])
               for k, rows in registries.items()}
    return dict(versions=summary, repeated_pairs=pairs, parties_dates=len(groups),
                arrived_t=None, contract_due_date=None), detail


def check_purchases(item):
    expected = dict(WR6=37, WR8=43, WRY=46)
    versions = item["versions"]
    require({key: row["n"] for key, row in versions.items()} == expected, "Order counts")
    require(item["arrived_t"] is None and item["contract_due_date"] is None, "No delivery data")
    pairs = item["repeated_pairs"]
    require(item["parties_dates"] + sum(p["completed"] + p["pending"] - 1 for p in pairs) == 46,
            "Pair counts")
    discordant = [p for p in pairs if p["completed"] and p["pending"]]
    same_day = set(range(51, 56))
    require(same_day <= set(versions["WR8"]["ongoing"]), "Earlier version")
    require(same_day.intersection(versions["WRY"]["ongoing"]) == {53, 55}, "Final version")
    return dict(groups_repeated_on_same_date=len(pairs),
                groups_in_mixed_status=len(discordant),
                min_status_errors=sum(min(p["completed"], p["pending"]) for p in pairs),
                elapsed_days=(date(2022, 8, 11) - date(2022, 6, 21)).days)


def extract(t):
    for key, n, note in [
        ("WRY", 21, "宁德新能源指宁德新能源科技有限公司"),
        ("WRY", 199, "产能利用率包含外协加工厂的产能"),
        ("WR9", 182, "产量、销量中包含了委托加工的产品数量"),
        ("WRY", 463, "公司存在未依照《战略合作协议》及相关订单足额供货的情况"),
        ("WR2", 198, "替代原订单协议中相同规格型号且相等数量的货物"),
        ("WR2", 199, "加权平均值计算所得"), ("WR2", 199, "以6个月银行承兑汇票支付"),
        ("WR2", 218, "包含库存商品、发出商品及委托加工物资"),
        ("WRA", 6, "碳酸锂、磷酸铁、磷酸等主要材料属于公司存货"),
        ("WRA", 7, "中航信诺自产品签收时取得产品的控制权"),
        ("WRA", 31, "截至2022.3.18尚未交付数量磷酸铁锂2020年11月2021年1月///"),
        ("WRA", 32, "库存数量难以匹配宁德新能源已形成的订单需求"),
        ("WRA", 32, "2021年4-12月公司陆续向宁德新能源交付产品"),
        ("WRA", 35, "未再签署新的合作协议"),
        ("WRA", 33, "再加工过程才能满足公司下游客户交付要求"),
        ("WRA", 36, "根据实际供货量将预计负债冲减主营业务成本"),
        ("WR1", 71, "无法精确到与最终销售客户一一对应"),
        ("WR1", 75, "双方收入与成本确认时间不同"),
        ("WR1", 148, "锁定产能"), ("WR22", 44, "待执行合同亏损执行完毕"),
        ("AD", 16, "实际订单及预测订单情况编制月度销售计划预测"),
    ]:
        require(note in t[key, n], (key, n, note))

    r, prior = response(t, True)
    require((r, prior) == response(t, False), "Issuer vs accountant")
    close(r["refund_cny"], one(t["WR2", 198], "资金占用利息合计"))
    close(r["raw_lc_2021_end_t"], one(t["WR2", 209], "原材料碳酸锂"))
    close(r["lfp_inventory"]["2021"]["total_t"], one(t["WR2", 210].split("（2）")[0], "库存商品磷酸铁锂"))
    r["prior_quarter_t"] = [round2(sum(prior[j:j+3])) for j in (0, 3, 6)]
    r["provision_wan"] = one(t["WRY", 405], "待执行亏损合同")
    close(r["provision_wan"], one(t["WR22", 205], "待执行的亏损合同") / 10000, .005)
    r["production"] = production(t)
    r["q4_sales_t"] = one(t["WR1", 148], "实现磷酸铁锂销售数量")
    r["purchased_lfp_t"] = one(t["WR1", 70], "采购数量")
    r["third_party"] = {key: series(t["WRA", 5], label, 3) for key, label in [
        ("processed_t", "委托加工数量"), ("sold_t", "销售数量"),
        ("own_t", "公司自产数量"), ("their_batches_t", "委托中航信诺加工数量")]}
    r["lc_buyer_wan"] = [one(t["WR1", 73], s + "公司从无棣金海湾碳酸锂采购金额")
                         for s in ("2021年1-9月，", "2021年10-12月，")]
    r["lc_supplier_wan"] = [one(t["WR1", 75], s + "小计/////")
                            for s in ("2021年1-9月", "2021年10-12月")]
    r["prior_book_wan_t"] = one(t["WR1", 149], "主要客户磷酸铁锂产品在手订单")
    r["jan_sales_t"] = one(t["WR1", 148].split("即公司2022年1月")[1], "其中：磷酸铁锂")
    r["year_sales_t"] = series(t["WR22", 40], "磷酸铁锂吨", 2)[1]

    def anda(order, sales, table):
        require("截止2024年12月31日" in order and "2025年一季度" in sales, "Cutoffs")
        x = dict(book_t=one(order, "在手订单数量需求为"), short_t=one(order, "短期在手订单"),
                 long_t=one(order, "长期合作协议订单"), q1_t=one(sales, "磷酸铁锂实现销售"))
        close(x["q1_t"], one(table, "季度上年同期"))
        return x

    r["anda"] = anda(t["AD", 16], t["AD", 17], t["AD", 33])
    require(r["anda"] == anda(t["ADA", 20], t["ADA", 21], t["ADA", 38]), "Anda vs accountant")
    r["purchase_book"], details = purchase_versions(t)
    return r, prior, details


def pct(part, total):
    require(total > 0, "Positive denominator")
    return round(100 * part / total, 8)


def delivery(x):
    """Only the replacement order has one identified beginning and end balance."""
    order = x["order_t"]
    months = x["apr_to_jun_t"]
    require(len(months) == 3 and min(months) > 0 and x["june_open_t"] >= 0, "Q2 coverage")
    require(order > 0 and x["net_cny_kg"] > 0, "New order terms")
    close(order * 1000 * x["net_cny_kg"], x["net_cny"], .005)
    close(x["q2_total_t"], x["q2_text_t"])
    close(sum(months), x["q2_total_t"])
    close(order - sum(months), x["june_open_t"])
    pnl = x["actual"]
    for seq in pnl.values():
        require(len(seq) == 3, "Q1 then Apr–May then five-month total")
        close(seq[0] + seq[1], seq[2], .015)
    for rev, cost, gross in zip(pnl["revenue_wan"], pnl["cost_wan"], pnl["gross_wan"]):
        close(rev - cost, gross, .015)
    close(sum(months[:2]), pnl["delivered_t"][1])
    earned = sum(months[:2]) * x["net_cny_kg"] / 10
    close(earned, pnl["revenue_wan"][1], .005)
    timeline = []
    for m, qty in enumerate(months, 1):
        open_t = round2(order - sum(months[:m]))
        timeline.append(dict(month=f"2022-{m+3:02d}", delivered_t=qty, open_t=open_t,
                             cumulative_pct=pct(order - open_t, order)))
    return dict(
        timeline=timeline,
        # If completed without cancellation, all tons left at June-end can
        # first ship in July. This lower bound uses calendar month indices.
        min_weighted_lag_months_if_completed=round(
            (sum(i*v for i, v in enumerate(months, 1)) + 4*x["june_open_t"]) / order, 7),
        after_two_full_months_pct=pct(timeline[1]["open_t"], order),
        implied_apr_may_revenue_wan=round(earned, 6),
        apr_may_loss_per_t_wan=round(-pnl["gross_wan"][1] / pnl["delivered_t"][1], 6),
        # No monthly allocation for Q1. The April–May entries are a subset of Q2.
        h1_delivered_t=round2(pnl["delivered_t"][0] + x["q2_total_t"]),
        delivered_2021_apr_dec_t=round2(sum(x["prior_quarter_t"])),
    )


def inventory(x):
    inventories = x["lfp_inventory"]
    summary = {}
    for year, line in inventories.items():
        gap = sum(line["customers_t"].values()) - line["assigned_t"]
        close(gap, 0, .005 * (1 + len(line["customers_t"])))
        close(line["assigned_t"] + line["unassigned_t"], line["total_t"])
        require((line["needs_rework_t"] is None) == (year == "2020"), "Missing rework")
        parts = [line[k] for k in ("needs_rework_t", "impaired_t", "debt_goods_t")]
        close(sum(q for q in parts if q is not None), line["unassigned_t"])
        summary[year] = dict(allocated_pct=pct(line["assigned_t"], line["total_t"]),
                             assignment_rounding_t=round2(gap), available_t=None)
    # Counterfactual only: do not reassign named clients' existing batches. Count
    # every unsold, impaired or unmatched tonne AND the miscellaneous client line.
    end = inventories["2021"]
    ceiling = end["unassigned_t"] + end["customers_t"]["其他零星客户"]
    gap = x["order_t"] - ceiling
    summary["snapshot"] = dict(
        conditional_ceiling_t=round2(ceiling), conditional_shortfall_t=round2(gap),
        # Three terms printed to 0.01 tonne. Bounds use worst-case nearest rounding.
        shortfall_floor_t=round(gap - .015, 3),
        title_by_client_observed=False,
    )
    return summary


def output_bridge(x):
    """Cumulative windows, then a non-overlapping comparison from exact differences."""
    y, a = (x["production"][k] for k in ("FY", "M9"))
    b = {k: round2(y[k] - a[k]) for k in a if k != "plants_t"}
    b["plants_t"] = {k: round2(y["plants_t"][k] - v) for k, v in a["plants_t"].items()}
    close(b["sales_t"], x["q4_sales_t"])
    batch = x["third_party"]
    close(batch["processed_t"][0], y["plants_t"]["中航信诺"])
    for i in range(3):
        close(batch["sold_t"][i], batch["own_t"][i] + batch["their_batches_t"][i])
    utilisation = {}
    for key, item in (("M9", a), ("FY", y), ("Q4_if_additive", b)):
        require(min(item["plants_t"].values()) >= 0, "Missing subcontractor")
        close(sum(item["plants_t"].values()), item["outsourced_t"])
        close(item["total_t"], item["own_t"] + item["outsourced_t"])
        utilisation[key] = dict(own_pct=pct(item["own_t"], item["own_capacity_t"]),
                                all_pct=pct(item["total_t"], item["capacity_t"]))
    diffs = [round2(p - s) for p, s in zip(x["lc_buyer_wan"], x["lc_supplier_wan"])]
    require(len(diffs) == 2, "Recognition windows")
    close(sum(diffs), 0, .02)
    prices = [s["lc_spend_wan"] / s["lc_qty_t"] for s in (a, b)]
    # These are the same two periods. The alternative day weight is a robustness check.
    changes = {}
    for key in ["lc_qty_t", "own_t", "outsourced_t", "total_t", "sales_t"]:
        changes[key] = dict(
            first_9_monthly=round(a[key] / 9, 5), q4_monthly=round(b[key] / 3, 5),
            monthly_pct=pct(b[key] / 3 - a[key] / 9, a[key] / 9),
            daily_pct=pct(b[key] / 92 - a[key] / 273, a[key] / 273))
    # Proxy using only finished goods. This must not be forced to balance.
    stocks = x["lfp_inventory"]
    gap = stocks["2020"]["total_t"] + y["total_t"] + x["purchased_lfp_t"]
    gap -= y["sales_t"] + stocks["2021"]["total_t"]
    # Midpoint identity: extra own output = more capacity + changed utilisation.
    q0, q1 = a["own_t"] / 9, b["own_t"] / 3
    k0, k1 = a["own_capacity_t"] / 9, b["own_capacity_t"] / 3
    cap_effect = .5 * (q0/k0 + q1/k1) * (k1 - k0)
    util_effect = .5 * (k0 + k1) * (q1/k1 - q0/k0)
    close(cap_effect + util_effect, q1 - q0)
    return dict(
        own_monthly_if_capacity_additive=dict(
            capacity_effect_t=round(cap_effect, 5), utilisation_effect_t=round(util_effect, 5),
            total_change_t=round(q1-q0, 5)),
        q4=b, utilisation=utilisation, changes=changes,
        lc_unit_wan_per_t=[round(p, 7) for p in prices],
        lc_unit_change_pct=pct(prices[1] - prices[0], prices[0]),
        buyer_minus_supplier_wan=diffs,
        partial_finished_goods_gap_t=round2(gap), allocation_to_atl_t=None,
    )


def order_limits(x):
    """Bound matched tons, leaving unknown due dates, pre-shipment and releases open."""
    ad = x["anda"]
    close(ad["book_t"], ad["long_t"] + ad["short_t"])
    low = (x["prior_book_wan_t"] - .005) * 10000
    return dict(
        wr_jan_pct_ceiling=pct(x["jan_sales_t"] + .005, low),
        wr_year_pct_ceiling=pct(x["year_sales_t"] + .005, low),
        ad_short_only_pct_ceiling=pct(ad["short_t"] + .005, ad["q1_t"] - .005),
        ad_all_pct_ceiling=pct(ad["book_t"] + .005, ad["q1_t"] - .005),
        ad_min_outside_t=round2(ad["q1_t"] - ad["book_t"] - .01),
        ad_new_orders_t=None,
    )


def compute(x):
    return dict(lc_status=check_purchases(x["purchase_book"]),
                delivery=delivery(x), inventory=inventory(x),
                production=output_bridge(x), overlap_limits=order_limits(x))


def validate(record):
    check_hashes(record, FILES)
    require(record["scope"] == BOUNDARIES, "Unsupported customer, product or inference")
    require(record["record_count"] == len(read(REF)) == 11, "Official PDFs")
    require(record["results"] == compute(record["inputs"]), "Check quantities, dates and bounds")
    require(len(record["inputs"]["prior_quarter_t"]) == 3, "2021 Q2–Q4 only")
    require(record["inputs"]["lfp_inventory"]["2021"]["needs_rework_t"] > 0,
            "Keep unsold rework separate")
    require(set(record["inputs"]["lfp_inventory"]) == {"2020", "2021"}, "Year-end observations")


def local_tables(r, prior, contracts):
    x, result = r["inputs"], r["results"]
    ship = []
    for i, v in enumerate(prior, 4):
        ship.append(dict(period=f"2021-{i:02d}", scope="原订单合计", delivered_t=v,
                         balance_t=None, source="WRA p32, WR3 p34"))
    ship.append(dict(period="2022Q1", scope="季合计，不拆月", delivered_t=x["actual"]["delivered_t"][0],
                     balance_t=None, source="WRA p39, WR3 p42"))
    for month in result["delivery"]["timeline"]:
        ship.append(dict(period=month["month"], scope="2022-03-23重签",
                         delivered_t=month["delivered_t"], balance_t=month["open_t"],
                         source="WRA p35, WR3 p38"))
    stock = []
    for year, row in x["lfp_inventory"].items():
        for key, v in row["customers_t"].items():
            stock.append(dict(year=year, assigned="已对应订单", category=key, tonnes=v))
        for key, label in (("needs_rework_t", "需再加工"), ("impaired_t", "低性能"),
                           ("debt_goods_t", "抵债形成")):
            if row[key] is not None:
                stock.append(dict(year=year, assigned="未对应订单", category=label, tonnes=row[key]))
    periods = []
    for key, row in [*x["production"].items(), ("Q4差额", result["production"]["q4"])]:
        periods.append(dict(period=key, **{k: v for k, v in row.items() if k != "plants_t"},
                            **row["plants_t"]))
    return {"碳酸锂重大采购.csv": contracts, "单客户交付.csv": ship, "磷酸铁锂库存.csv": stock, "产销与碳酸锂采购.csv": periods}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--pdf", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--fetch", action="store_true")
    p.add_argument("--publish", action="store_true")
    args = p.parse_args()
    if args.pdf is None:
        require(not (args.fetch or args.publish or args.out), "Specify --pdf")
        validate(read(REPORT))
        print("Portable aggregate identities and bounds verified. PDFs not reread.")
        return
    require(args.out is not None and not args.out.resolve().is_relative_to(ROOT), "External --out")
    x, m, contracts = extract(official_pages(args.pdf, args.fetch))
    record = dict(sha256_lf=fingerprints(FILES), record_count=len(read(REF)), scope=BOUNDARIES,
                  inputs=x, results=compute(x))
    validate(record)
    finish(private_directory(args.out), record, local_tables(record, m, contracts))
    if args.publish:
        write_json(REPORT, record)
    elif REPORT.exists():
        require(record == read(REPORT), "Independent extraction differs")
    print("Eleven original PDFs verified. 12 monthly deliveries and one quarterly aggregate.")


if __name__ == "__main__":
    main()
