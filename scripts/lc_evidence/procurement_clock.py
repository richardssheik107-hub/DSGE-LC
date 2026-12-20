"""Reconcile procurement announcements, supply obligations and actual receipts separately."""
import argparse
import hashlib
import re
from datetime import date, timedelta
from pathlib import Path
from urllib.parse import urlparse

import numpy as np
from scipy.optimize import linprog

from .record import (ROOT, VERIFY, check_hashes, close, digest, fingerprints, finish,
                     private_directory, read, require, write_json)

REF = ROOT/"references/lc_evidence_procurement_clock_20261220.json"
OUT = VERIFY/REF.name
FILES = [REF, Path(__file__).resolve()]
D = r"(20\d\d\.\d\d\.\d\d)"
CASH = r"([0-9,]+\.\d{2})"
INT = r"([0-9,]+)"
DAY = r"(20\d\d年\d{1,2}月\d{1,2}日)"


def stamp(value):
    return date(*map(int, re.findall(r"\d+", value))).isoformat()


def compact(text):
    return re.sub(r"\s+", "", text)


def capture(text, pattern):
    found = re.findall(pattern, text)
    require(len(found) == 1, "Expected one match: "+pattern)
    return found[0]


def number(value):
    return float(value.replace(",", ""))


def checked(folder, row, fetch):
    path = folder/row["file"]
    if fetch and not path.exists():
        import requests
        r = requests.get(row["url"], timeout=35, allow_redirects=False)
        require(r.status_code == 200 and hashlib.sha256(r.content).hexdigest() == row["sha256"],
                "Publication unavailable or different; use archived copy")
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as fp:
            fp.write(r.content)
    require(path.stat().st_size == row["size"] and digest(path) == row["sha256"], "Digest")
    return path


def publications(folder, fetch):
    import pypdfium2 as py
    from bs4 import BeautifulSoup

    texts = {}
    src = read(REF)["sources"]
    for key, rec in src.items():
        path = checked(folder, rec, fetch)
        loc = rec["locators"]
        if path.suffix == ".html":
            soup = BeautifulSoup(path.read_bytes(), "html.parser")
            if key == "snindex":
                titles = soup.select("ul.area-list li h4")
                linked = [t.parent["href"] for t in titles if "碳酸锂" in t.get_text()]
                require(len(titles) == 216 and linked ==
                        [urlparse(src[k]["url"]).path for k in ("snq2", "snq1")], "Index coverage")
                texts["index"] = dict(count=len(titles), matched=len(linked))
            t = {"html": compact(soup.get_text(strip=True))}
        else:
            t = {}
            with py.PdfDocument(path) as doc:
                for page in loc:
                    sheet = doc[int(page)-1]
                    tp = sheet.get_textpage()
                    try:
                        t[page] = compact(tp.get_text_bounded())
                    finally:
                        tp.close()
                        sheet.close()
        for p, tokens in loc.items():
            require(all(token in t[p] for token in tokens), f"{key}, {p}")
        texts[key] = t if "html" not in t else t["html"]
    return texts


def notice(text):
    published = stamp(capture(text, "来源：本站原创"+D))
    written = stamp(capture(text, "四川蜀能矿产有限责任公司"+DAY))
    amount = int(capture(text, "附件吨"+INT))
    start, stop = capture(text, "报价时间为："+DAY+r"上午10:00起至"+DAY+r"下午17:30止")
    reference = capture(text, "电池级碳酸锂([日月])度平均价")
    require(all(k in text for k in ("均衡供货", "先签订框架供货协议", "在一季度", "发送采购订单当日",
                                      "验收合格后", "当月25日前", "次月25日前")), "Tender sequence")
    ranked = re.findall("第[一二三]名供应"+INT+"%（"+INT+"吨）", text)
    return dict(published=published, written=written, start=stamp(start), end=stamp(stop), expected=amount,
                stated_contract_quarter=1, basis=reference, rolled="顺延到三季度" in text,
                ranks=[[int(a), int(b)] for a, b in ranked])


def plant(t):
    def event(key):
        return stamp(capture(t[key], "来源：本站原创"+D))

    require("4月2日" in t["snstart"] and "计划于4月6日" in t["snstart"] and
            "4月6日" in t["snship"] and "有序装车" in t["snship"], "Dispatch evidence")
    return dict(index=t["index"], first=notice(t["snq1"]), second=notice(t["snq2"]),
                launch=event("snstart"), scheduled="2024-04-06", actual=event("snship"),
                trial="2023-07-28" if "2023年7月28日" in t["snship"] else None,
                h1_over_t=int(capture(t["shh1"]["13"], "累计生产磷酸铁锂正极材料"+INT+"余吨")),
                q3_over_t=float(capture(t["shq3"]["7"], r"累计产销磷酸铁锂正极材料超(\d+\.\d+)万吨"))*10000)


def buyer(pages):
    text = "".join(pages.values())
    schedule = capture(text, "1-3月各"+INT+"吨，4-9月各"+INT+"吨，10-12月各"+INT+"吨")
    old, revised = capture(text, "将上述供货量由"+INT+"吨变更为"+INT+"吨")
    lo, hi = capture(text, "供应量应在"+INT+"-"+INT+"吨")
    first, last = capture(text, "上月"+INT+"日-"+INT+"日告知")
    start, stop = capture(text, "上月"+INT+"日到当月"+INT+"日上海有色")
    require(all(k in text for k in ("销售给其他第三方", "陆续发货", "自动取消", "当月的购销合同",
                                     "款到3个工作日内", "3月份无需供货")), "Conditionality")
    quote = set(re.findall("提前支付2022年1月份货款"+INT+"万元", text))
    require(len(quote) == 1, "January stated consideration")
    # Cash ledger dates differ from receipt and invoice dates.
    paid = re.findall(D+"(?:应收票据背书|电汇付款|开立银行承兑汇票付款)"+CASH+"金辉锂业", text)
    require(len(paid) == 4, "Payment ledger")
    incoming = re.findall(D, text.split(paid[-1][0])[-1].split("注：表格中仅列示")[0])
    accrual = capture(text, "暂估入库-"+CASH)
    purpose = capture(text, "支付预付款"+CASH+"万元用于向其采购2022年1月"+CASH+"吨")
    amount, qty = capture(text, "支付预付款"+CASH+"万元用于向其采购2021年12月"+CASH+"吨")
    require("2021年12月31日向金辉锂业支付1亿元" in text and "2021年12月陆续到货" in text
            and "暂估入库不含税金额为"+accrual in text, "Prepayment and provisional accrual")
    offset = re.findall(r"20(?:21年12|22年1)月"+CASH+"吨碳酸锂预付款"+CASH+CASH+r"(2022年1月)", text)
    totals = capture(text, "吨碳酸锂预付款"+CASH+"合计"+CASH+CASH)
    return dict(original=int(number(old)), revised=int(number(revised)),
                monthly=[int(k) for k in schedule], ordinary=[int(lo), int(hi)],
                notify=[int(first), int(last)], quote=[int(start), int(stop)], cancelled="2022-03",
                contracted_advance=number(quote.pop()), january_paid=number(purpose[0]),
                january_t=number(purpose[1]), december_paid=number(amount), december_t=number(qty),
                cash=[[stamp(a), number(b)] for a, b in paid], accrued=[stamp(t) for t in incoming],
                posted=number(accrual), offset=[[number(a), number(b), number(c), d] for a, b, c, d in offset],
                balances=list(map(number, totals)))


def contract_table(prospectus):
    t = prospectus["381"]
    amended, prev, new, received, total = capture(
        t, "于"+DAY+"签订补充协议，将全年碳酸锂供应量"+CASH+"吨变更为"+CASH+
        "吨。截至2022年3月底，公司已收到金辉锂业"+CASH+"吨碳酸锂供货，采购金额合计"+CASH+"万元（含税）")
    combined = "".join(prospectus[str(k)] for k in range(448, 453))
    contract = re.findall(r"江西金辉锂业有限公司(?:万润新能源|湖北虹润|湖北宇浩|安庆德润|/)+订单合同碳酸锂"+
                          CASH+r"(2022/\d+/\d+)(履行完毕|正在履行)", combined)
    listed = [dict(day=stamp(d), amount=number(v), status=s) for v, d, s in contract]
    framework = capture(combined, r"江西金辉锂业有限公司万润新能源/湖北虹润/湖北宇浩框架合同碳酸锂以具体订单金额为准(2022/\d+/\d+)")
    return dict(signed=stamp(framework), amended=stamp(amended), prior=number(prev), annual=number(new),
                cut="2022-03-31", received=number(received), tax_inclusive=number(total), orders=listed)


def parse(t):
    z = buyer(t["wr"])
    require(z == buyer(t["wr_cpa"]), "Issuer vs accountant")
    return dict(plant=plant(t), agreement=z, table=contract_table(t["wrpros"]),
                rolling=rolling(t["roll"], t["rollcpa"]))


def rolling(p, cpa):
    total, factory, picked = map(number, capture(
        p["10"], "垫资采购碳酸锂合计"+INT+"吨，其中"+INT+"吨直接由司祈曼负责运输至发行人指定的生产工厂，剩余"+INT+"吨"))
    original = stamp(capture(p["10"], DAY+"签订碳酸锂供货协议"))
    changes = [stamp(d) for d in re.findall(DAY+"签署第[一二三]次补充协议", p["10"])]
    require(len(changes) == 3 and "2020年第四季度采购数量由1,516吨变更为500吨" in p["10"]
            and "分别变更为191吨、547吨、1,398.8吨" in p["10"], "Vintages")
    # Three qualities in rows, Sep 2020 / 2020Q4 / 2021Q1 in columns. No frequency conversion.
    initial = [[96, 384, 384], [220, 460, 460], [96, 672, 672]]
    direct = [[0, 120, 428.5], [119, 259, 299.5], [72, 168, 670.8]]
    transfer = [[315, 0], [409, 40], [528, 0]]
    for key, matrix, printed in (("11", initial, "4121,5161,516"), ("11", direct, "1915471,398.8"),
                                 ("12", direct, "1915471,398.8"), ("12", transfer, "1,25240")):
        line = "".join(g+"）"+"".join(map(str, row)) for g, row in zip("abc", matrix))
        require(line+"合计"+printed in p[key], "Agreement composition")
    source, diverted = map(number, capture(p["12"], "约定的"+INT+"吨划转而来，划转额度为"+INT+"吨"))
    require("2020年12月a）20合计20" in p["12"] and "采购额度并非发行人划转而来" in p["12"]
            and "采购数量（吨）60.0060.0060.0070.00" in p["14"], "Separate purchases")
    require(all(z in p["11"] for z in ("后三个月", "精确到每个月", "尽合理商业努力满足备货",
            "另行同意", "买方具有约束力", "DDP", "EXW", "买方确认收到产品")), "Schedule")
    require("公司、深圳精一2,0001,312" in p["17"] and "上海鹏科、司祈曼注[1]1,292" in p["17"] and
            "上海鹏科、瑞博新能源、司祈曼注[1]20" in p["17"] and
            "采购数量(吨)1,312.001,312.001,312.00" in cpa["8"], "Funded channel")
    rates = list(map(number, capture(cpa["98"], "入库总数量比例"+(CASH+"%")*6)))
    cycle = list(map(int, capture(cpa["170"], "生产周期一般情况约为"+INT+"-"+INT+"天")))
    return dict(agreement=original, supplements=changes, original=source, shifted=diverted,
                initial=initial, q4_first_change=500, direct=direct, transfer=transfer,
                extra_december=20, extra_february=60, rolling_horizon_months=3,
                financed_plan=2000, financed_total=total, plant_t=factory, pickup_t=picked,
                locked_entry_pct=rates, normal_cycle_days=cycle)


def routes(r, entries):
    original = np.array(r["initial"]).sum(axis=0)
    direct = np.array(r["direct"])
    indirect = np.array(r["transfer"])
    close(original.sum(), r["original"])
    close(indirect.sum(), r["shifted"])
    close(r["shifted"]+r["extra_december"], r["financed_total"])
    close(r["plant_t"]+r["pickup_t"], r["financed_total"])
    total = direct[:, 1:]+indirect
    qty = direct.sum(axis=0)
    delta = qty[2]-qty[1]
    correction = indirect[:, 0].sum()-indirect[:, 1].sum()
    require(correction > 0, "Channel timing")
    # Is the reversal robust to assigning the unexplained contract gap to either quarter?
    wedge = r["original"]-qty.sum()-indirect.sum()
    from_both = total.sum(axis=0)
    dd = from_both[1]-from_both[0]
    q4, q1 = r["locked_entry_pct"][1:3]
    require(q4 > .005 and q1 > .005, "Received shares")
    closure = {}
    for delay in (0, 1, 7):
        same_month = []
        for duration in r["normal_cycle_days"]:
            same_month.append(sum(gap(d, "2021-12-31") >= delay+duration for d in entries))
        closure[str(delay)] = same_month
    return dict(direct_change_t=round(float(delta), 4),
                combined_t=from_both.round(4).tolist(),
                combined_change_t=round(float(dd), 4),
                combined_grade_changes_t=(total[:, 1]-total[:, 0]).round(4).tolist(),
                transfer_fraction_for_zero=round(float(delta/correction), 8),
                original_minus_direct_and_transfer_t=round(float(wedge), 4),
                one_sided_gap_upper_change_t=round(float(dd+abs(wedge)), 4),
                with_other_two_purchases_t=round(float(dd+r["extra_february"]-r["extra_december"]), 4),
                financed_fill_pct=round(100*r["financed_total"]/r["financed_plan"], 4),
                self_pickup_pct=round(100*r["pickup_t"]/r["financed_total"], 4),
                final_revision_after_september_days=gap("2020-09-30", r["supplements"][-1]),
                first_change_after_october_days=gap("2020-10-31", r["supplements"][0]),
                locked_q1_minus_q4_pp=round(q1-q4, 4),
                total_receipts_ratio_for_equal_locked=[round((q4+v)/(q1-v), 8) for v in (-.005, 0, .005)],
                hypothetical_dec_completion_entry_counts=closure)


def gap(a, b):
    return (date.fromisoformat(b)-date.fromisoformat(a)).days


def possible_dates(first, last, launch, delay=0):
    """Inclusive calendar dates counted from quote close. No business-day conversion."""
    start = date.fromisoformat(first) + timedelta(days=delay)
    end = min(date.fromisoformat(last), date.fromisoformat(launch))
    base = date.fromisoformat(launch)
    dates = {}
    while start <= end:
        lag = (base.year-start.year)*12 + base.month-start.month
        dates[str(lag)] = dates.get(str(lag), 0) + 1
        start += timedelta(days=1)
    return dates


def sequence(plant):
    first, second = plant["first"], plant["second"]
    launch, actual = plant["launch"], plant["actual"]
    require(first["written"] < first["start"] < first["published"] < first["end"] <
            launch < actual < second["written"] < second["published"] ==
            second["start"] < second["end"], "Public event ordering")
    require(actual == plant["scheduled"] and plant["trial"] < first["written"],
            "First commercial dispatch differs from trial")
    require(first["basis"] == "日" and second["basis"] == "月" and second["rolled"],
            "No common filling or pricing rule")
    ranks = second["ranks"]
    close(sum(tons for _, tons in ranks), second["expected"])
    close(sum(pct for pct, _ in ranks), 100)
    # Literal time clause for both notices. Empty window on the second notice is retained.
    latest = ["2024-03-31" if s["stated_contract_quarter"] == 1 else None for s in (first, second)]
    return dict(
        posted_to_launch_days=gap(first["published"], launch),
        posted_to_dispatch_days=gap(first["published"], actual),
        close_to_launch_days=gap(first["end"], launch),
        close_to_dispatch_days=gap(first["end"], actual),
        dispatch_to_next_post_days=gap(actual, second["published"]),
        q1_contract_calendar_counts=[
            possible_dates(first["end"], latest[0], launch, k) for k in (0, 1)],
        q1_possible_arrival_counts=possible_dates(first["end"], launch, launch),
        q2_literal_contract_counts=possible_dates(second["end"], latest[1], "2024-06-30"),
        planned_increase_t=second["expected"]-first["expected"],
        planned_increase_pct=round(100*(second["expected"]/first["expected"]-1), 6),
        rank_minus_exact_t=[round(v-p*second["expected"]/100, 4) for p, v in ranks],
        award=None, linked_arrival=None, linked_output_t=None)


def ledger_bounds(paid, posted, amount, prepaid_only):
    """Bounds on lags in nominal ledger clearing, *not* quantity or physical lead times."""
    require(amount > 0 and posted and paid and all(m >= 0 for _, m in paid), "Ledger")
    n, h = len(paid), len(posted)
    cap = np.asarray([m for _, m in paid], dtype=float)
    lags = np.array([gap(a, b) for a, _ in paid for b in posted], dtype=float)
    prior = np.array([a[:7] < b[:7] for a, _ in paid for b in posted], dtype=float)
    allowed = (lags >= 0) if prepaid_only else np.ones(len(lags), dtype=bool)
    ub = np.repeat(np.eye(n), h, axis=1)[:, allowed]
    eq = np.ones((1, allowed.sum()))
    require(allowed.any(), "No assignment")
    result = {}
    for key, obj in (("prior_wan", prior), ("signed_gap_days", lags/amount)):
        bounds = []
        for sign in (1., -1.):
            c = sign * obj[allowed]
            lp = linprog(c, A_ub=ub, b_ub=cap, A_eq=eq, b_eq=[amount], method="highs-ds")
            require(lp.success, "No feasible ledger allocation")
            x, u, y = lp.x, lp.ineqlin.marginals, float(lp.eqlin.marginals[0])
            require(np.min(x) >= -1e-8 and np.max(ub@x-cap) <= 1e-8 and np.max(u) <= 1e-8 and
                    np.max(ub.T@u+y-c) <= 1e-8, "Primal or dual")
            close(x.sum(), amount)
            close(c@x, cap@u + amount*y)
            bounds.append(round(float(obj[allowed]@x), 8))
        result[key] = bounds
    result["prior_pct"] = [round(100*v/amount, 6) for v in result["prior_wan"]]
    return result


def clearing(a, table):
    cash, entries = a["cash"], a["accrued"]
    annual, outstanding, released = a["balances"]
    require(len(cash) == 4 and len(entries) == 8 and sorted(set(entries)) == entries and
            all(d.startswith("2021-12-") for d in entries) and
            cash[0][0] < "2021-12-01" <= cash[1][0] < entries[0] < cash[2][0] <
            entries[-1] < cash[3][0] == "2021-12-31", "Book dates")
    close(annual, 10000)
    close(sum(m for _, m in cash) - a["posted"], outstanding)
    close(outstanding - released, annual)
    require(len(a["offset"]) == 2, "January clearing")
    for line, qty, value in zip(a["offset"], (a["december_t"], a["january_t"]),
                                (a["december_paid"]-a["posted"], a["january_paid"])):
        close(line[0], qty)
        close(line[1], value)
        close(line[2], value)
        require(line[3] == "2022年1月", "Posting month")
    close(sum(x[2] for x in a["offset"]), released)
    # Subtract other stated uses of the final payment. Do not invent a receipt on that day.
    paid = cash[:-1]+[[cash[-1][0], round(cash[-1][1]-annual-a["january_paid"], 2)]]
    close(sum(m for _, m in paid), a["december_paid"])
    bounds = {}
    for flag, tag in ((True, "prepaid_only"), (False, "post_entry_allowed")):
        z = ledger_bounds(paid, entries, a["posted"], flag)
        eligible = sum(v for d, v in paid[1:] if not flag or d <= entries[-1])
        close(z["prior_wan"][0], max(a["posted"]-eligible, 0))
        close(z["prior_wan"][1], min(a["posted"], paid[0][1]))
        bounds[tag] = z
    return dict(ledger_total_wan=round(sum(m for _, m in cash), 2),
                dec31_residual_december_wan=paid[-1][1],
                november_to_first_entry_days=gap(paid[0][0], entries[0]),
                last_entry_to_last_payment_days=gap(entries[-1], paid[-1][0]),
                funds_to_signed_days=gap(cash[-1][0], table["signed"]),
                jan_paid_minus_stated_wan=a["january_paid"]-a["contracted_advance"],
                amount_matching=bounds)


def limits(received, target, limit, remaining):
    require(received >= 0 and target >= received and remaining > 0 and limit >= 0, "Quantity support")
    max_total = received+limit*remaining
    return dict(max_total_t=max_total, shortfall_t=max(0., target-max_total),
                necessary_peak_t=round((target-received)/remaining, 6))


def obligations(a, table):
    m1, m2, m3 = a["monthly"]
    close(3*m1+6*m2+3*m3, table["prior"])
    close(a["original"], table["prior"])
    close(a["revised"], table["annual"])
    close(table["prior"]-table["annual"], m1)
    require(table["amended"][:7] == a["cancelled"] == "2022-03" and
            table["cut"] == "2022-03-31" and table["amended"] <= table["cut"], "March stop")
    orders = table["orders"]
    q1 = [x for x in orders if x["day"] <= table["cut"]]
    require(len(orders) == 7 and len(q1) == 2 and q1[0]["day"] == table["signed"] and
            all(o["status"] == "履行完毕" for o in q1), "Selected contracts at disclosure date")
    close(a["january_paid"], q1[0]["amount"])
    first, last = a["notify"]
    begin, end = a["quote"]
    # Joint applicability is hypothetical. Calendar days do not imply same count of SMM fixings.
    windows = []
    for m in range(4, 13):
        start, stop = date(2022, m-1, begin), date(2022, m, end)
        windows.append(dict(month=stop.isoformat()[:7],
                            full_days=(stop-start).days+1,
                            max_elapsed=max(0, last-begin+1),
                            days_after_latest=(stop-date(2022, m-1, last)).days))
    return dict(
        updated_cap_test=limits(table["received"], table["annual"], a["ordinary"][1], 9),
        old_remainder_plus_actual_t=table["received"]+6*m2+3*m3,
        q1_listed_wan=sum(x["amount"] for x in q1),
        q1_amount_residual_wan=round(table["tax_inclusive"]-sum(x["amount"] for x in q1), 2),
        signatures_in_notice_window=sum(first <= int(o["day"][-2:]) <= last for o in orders),
        months_with_signature=len({x["day"][:7] for x in orders}),
        benchmark_if_both_clauses=windows)


def compute(info):
    a, t = info["agreement"], info["table"]
    return dict(plant=sequence(info["plant"]), ledger=clearing(a, t), quantity=obligations(a, t),
                route=routes(info["rolling"], a["accrued"]))


def timeline(info):
    p, a, t = info["plant"], info["agreement"], info["table"]
    events = []
    r = info["rolling"]
    events.append([r["agreement"], "WR", "Siqiman_agreement", r["original"], "contract_LC_t"])
    for i, day in enumerate(r["supplements"], start=1):
        events.append([day, "WR", f"Siqiman_amendment_{i}", "", "contract"])
    for key in ("first", "second"):
        for event in ("written", "published", "start", "end"):
            events.append([p[key][event], "SN", key+"_"+event, p[key]["expected"], "expected_LC_t"])
    for key in ("trial", "launch", "scheduled", "actual"):
        events.append([p[key], "SN", key, "", "LFP"])
    for d, m in a["cash"]:
        events.append([d, "WR", "payment_or_note", m, "wan"])
    for d in a["accrued"]:
        events.append([d, "WR", "provisional_entry", "", "amount_unknown"])
    for key in ("signed", "amended"):
        events.append([t[key], "WR", key, "", "contract"])
    for order in t["orders"]:
        events.append([order["day"], "WR", "selected_order", order["amount"], "wan"])
    events.append([t["cut"], "WR", "cumulative_received", t["received"], "LC_t"])
    return [dict(day=d, firm=f, event=e, value=q, kind=u) for d, f, e, q, u in sorted(events)]


def validate(record):
    check_hashes(record, FILES)
    require(record["summary"] == compute(record["input"]), "Replication")
    require(record["events"] == len(timeline(record["input"])), "Dated events")
    return record


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--folder", type=Path)
    cli.add_argument("--out", type=Path)
    cli.add_argument("--fetch", action="store_true")
    cli.add_argument("--publish", action="store_true")
    args = cli.parse_args()
    if args.folder:
        require(args.out is not None, "Specify a fresh output")
        home = args.folder.resolve()
        require(not home.is_relative_to(ROOT) or home.is_relative_to(ROOT / "local"), "Use private directory")
        data = parse(publications(home, args.fetch))
        rows = timeline(data)
        audit = validate(dict(input=data, summary=compute(data), sha256_lf=fingerprints(FILES), events=len(rows)))
        report = finish(private_directory(args.out), audit, {"events.csv": rows})
        if args.publish:
            write_json(OUT, report)
    else:
        require(not (args.out or args.fetch or args.publish), "Specify --folder")
        report = validate(read(OUT))
    print(report["events"], report["summary"]["plant"]["close_to_launch_days"],
          report["summary"]["quantity"]["updated_cap_test"])


if __name__ == "__main__":
    main()
