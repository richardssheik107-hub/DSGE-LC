"""Title before location. Bound delivery cover conditional on the original shipping calendar."""
import argparse
from math import isfinite
from pathlib import Path
import re

from . import tolling
from .record import (ROOT, VERIFY, check_hashes, close, digest, fingerprints, finish,
                     private_directory, read, require, write_json)

KEY = "lc_evidence_inventory_title_20261220.json"
REF, OUT = ROOT / "references" / KEY, VERIFY / KEY
FILES = [REF, Path(__file__).resolve(), *tolling.FILES]
SRC = read(REF)["sources"]


def relief(stock, due, replenishment, change=0.):
    """First satisfy orders, then sell the remainder. Allow explicit unmet demand."""
    require(all(isfinite(x) and x >= 0 for x in (stock, due, replenishment, change)), "Quantities")
    residual = max(0., due - replenishment - change)
    held = min(stock, residual)
    return dict(held_t=held, free_t=stock-held, still_short_t=max(0., residual-stock))


def physical_union(first, second):
    """Two sets of interchangeable physical units. No assumption on overlapping lots."""
    require(all(isfinite(a) and a >= 0 for a in [first, second]), "Physical tonnes")
    return [max(first, second), first+second]


def sources(folder):
    import pypdfium2 as pdf
    from bs4 import BeautifulSoup

    extracted = {}
    for key, rec in SRC.items():
        f = folder/rec["file"]
        require(f.stat().st_size == rec["bytes"] and digest(f) == rec["sha256"], "Source changed: "+key)
        if key in tolling.SRC:
            require(tolling.SRC[key]["sha256"] == rec["sha256"], "Firm continuity")
        locators = rec["locators"]
        if rec["pdf_pages"] is None:
            soup = BeautifulSoup(f.read_text(encoding="utf8"), "html.parser")
            t = re.sub(r"\s+", "", soup.get_text())
            require(rec["published"] in t and all(a in t for a in locators["html"]), "SMM vintage "+key)
        else:
            with pdf.PdfDocument(f) as doc:
                require(len(doc) == rec["pdf_pages"], "Page count")
                for n, anchors in locators.items():
                    page = doc[int(n)-1]
                    txt = page.get_textpage()
                    t = re.sub(r"\s+", "", txt.get_text_bounded())
                    txt.close()
                    page.close()
                    require(all(a in t for a in anchors), f"Table changed {key} p{n}")
                    extracted[key, int(n)] = t.replace(",", "")
    return extracted


def parse(folder):
    t = sources(folder)
    # Reuse 44a's reconciled own, externally converted and accepted quantities.
    monthly, annual, fees = tolling.parse(tolling.pages(folder))
    s = t["sxd", 45]
    num = tolling.numbers
    amount = tolling.NUM
    first, second, third, fourth, fifth, b2, rev = num(
        s, r"客户B22025-11-12(\d+)424.772025-11-13(\d+)222.822025-11-14(\d+)224.93"
        r"2025-11-17(\d+)455.152025-11-18(\d+)230.88小计(\d{3})"+amount)
    close(first+second+third+fourth+fifth, b2)
    require(f"{rev:.2f}1790.12" in t["sxd", 26], "B2 month")
    b1, b3, b5, total = num(s, r"客户B12025-11-08(\d+)210.254客户B32025-12-11(\d+\.\d)4.14"
                            r"5客户B52025-12-11(\d+)95.00合计--(\d+\.\d)2064.39")
    close(total, monthly[0]["accepted"]+b2+b1+b3+b5)
    schedule = num(t["sxd", 59], r"合计需交付(\d+)吨电池级碳酸锂，其中，2025年11月交付(\d+)吨，"
                   r"2025年12月交付(\d+)吨，2026年度交付(\d+)吨")
    close(schedule[0], sum(schedule[1:]))
    nov = num(t["sxd", 53], r"客户B1(\d+)2025年11月2025年11月湖北宜昌湖北十堰"
              r"(\d+)2025年11月2025年11月湖北宜昌湖北十堰(\d+)2025年11月")
    dec = num(t["sxd", 53], r"湖北十堰(\d+)2025年12月2025年12月湖北宜昌湖北十堰"
              r"(\d+\.\d)2025年12月2025年12月湖北宜昌湖北十堰合计")
    close(sum(nov), monthly[1]["toll"])
    close(sum(dec), monthly[2]["toll"])
    p = t["djextra", 111]
    book = num(p, "新增电池级碳酸锂存货余额"+amount+"万元，其中在产品"+amount+
               "万元、原材料"+amount+"万元、库存商品"+amount+"万元")
    close(book[0], sum(book[1:]))
    q1 = num(p, "实际验收结算数量"+amount*4)
    close(q1[0], sum(m["produced"] for m in monthly))
    f = ["capacity", "produced", "toll", "delivered_input", "orders", "accepted", "own_accepted"]
    return dict(months=[{k:m[k] for k in f} for m in monthly], annual=annual,
                recovery=fees["recovery"], b1_schedule=schedule[1:3], b1_own_nov_floor=b1,
                b2_nov_floor=b2, non_b1_dec_floor=b3+b5, book_total_wip_raw_finished=book,
                q1_production_orders_acceptance=q1[1:])


def summarize(d):
    oct_, n, dec = months = d["months"]
    sold, produced, stock = d["annual"]
    close(produced-sold, stock)
    close(sum(m["produced"]+m["toll"] for m in months), produced)
    close(sum(m["accepted"] for m in months), sold)
    for m in months:
        require(m["capacity"] >= m["produced"] >= 0 and m["orders"] >= 0, "Output ceiling")
        close(m["accepted"], m["own_accepted"]+m["toll"])
    close(oct_["orders"], oct_["accepted"])
    close(oct_["toll"] + oct_["delivered_input"], 0.)
    carry = n["delivered_input"]*d["recovery"]-n["toll"]
    close(carry + dec["delivered_input"]*d["recovery"], dec["toll"])
    own = sum(m["produced"] - m["own_accepted"] for m in months[:2])
    close(own + dec["produced"]-dec["own_accepted"], stock)
    require(min(own, carry, stock) >= 0, "Nonnegative balances")
    b1 = sum(d["b1_schedule"])
    alllo, allhi = n["toll"]+d["b1_own_nov_floor"], n["accepted"]-d["b2_nov_floor"]
    dlo, dhi = dec["toll"], dec["accepted"]-d["non_b1_dec_floor"]
    require(0 <= alllo <= allhi <= d["b1_schedule"][0] and 0 <= dlo <= dhi, "Customer subsets")
    # For the narrower bound, no net new orders outside the published schedule.
    other = sum(m["orders"] for m in months[1:])-b1
    require(n["accepted"]-alllo <= n["orders"]-d["b1_schedule"][0], "Earlier non-B1 coverage")
    joint = max(alllo+dlo, n["accepted"]+dec["accepted"]-other)
    require(joint <= allhi+dhi <= b1, "Schedule consistency")
    due = b1-allhi
    max_new = dec["capacity"]+dec["toll"]
    due_all = n["orders"]+dec["orders"]-n["accepted"]
    year_gap = sum(m["orders"] for m in months)-sold
    close(due_all-dec["accepted"], year_gap)
    total, wip, raw, finished = d["book_total_wip_raw_finished"]
    close(total, wip+raw+finished)
    q, orders, accepted = d["q1_production_orders_acceptance"]
    stats = dict(nov_own_unaccepted_t=own, nov_unsatisfied_toll_equivalent_t=carry,
                 nov_b1_acceptance_outer_t=[alllo, allhi], nov_b1_remaining_min_t=due,
                 dec_new_ceiling_t=max_new, nov_b1_priority=relief(own, due, max_new),
                 nov_non_b1_tipping_t=n["accepted"]+max_new+own-b1,
                 # Sensitivity only. Contract amounts treated as exact. B2 subtotal and B5
                 # +/- 0.5 t, B3 +/- 0.05 t, table amounts individually +/- 0.005 t.
                 nov_b1_stress_floor_t=due-max_new-own-(.5+7*.005),
                 yend_b1_stress_floor_t=b1-allhi-dhi-(2*.5+.05+2*.005),
                 nov_all_priority=relief(own, due_all, max_new),
                 dec_b1_acceptance_outer_t=[dlo,dhi],
                 yend_b1_original_minus_accepted_outer_t=[b1-allhi-dhi,b1-alllo-dlo],
                 yend_b1_no_extra_orders_outer_t=[b1-allhi-dhi,b1-joint],
                 yend_b1_min_gap_even_with_all_stock_t=max(0.,b1-allhi-dhi-stock),
                 yend_total_signed_minus_accepted_t=year_gap,
                 yend_free_unrestricted_outer_t=[0.,stock], yend_first_release_threshold_t=year_gap-stock,
                 yend_finished_value_share=finished/total, yend_unfinished_value_share=(wip+raw)/total,
                 q1_signed_minus_accepted_t=orders-accepted, q1_closing_if_complete_flows_t=stock+q-accepted,
                 q1_possible_draw_from_opening_t=[max(0.,accepted-q),min(stock,accepted)])
    # Display calculations in source precision without binary tails.
    return rounded(stats)


def rounded(x):
    if isinstance(x, dict):
        return {k: rounded(v) for k,v in x.items()}
    if isinstance(x, list):
        return [rounded(v) for v in x]
    return x if isinstance(x, str) else round(x, 10)


def scenarios(v):
    s = summarize(v)
    rows = []
    for name, stock, due, supply in [
            ("Nov_B1_best",s["nov_own_unaccepted_t"],s["nov_b1_remaining_min_t"],s["dec_new_ceiling_t"]),
            ("Dec_all", v["annual"][2], s["yend_total_signed_minus_accepted_t"],0.)]:
        gap = due-supply-stock
        for delta in [0.,gap,gap+stock/2,gap+stock]:
            rows.append(rounded(dict(case=name,stock_t=stock,due_t=due,baseline_t=supply,
                                     extra_supply_or_relief_t=delta,**relief(stock,due,supply,delta))))
    return rows


def validate(r):
    check_hashes(r, FILES)
    require(r["source_sha256"] == {k:v["sha256"] for k,v in SRC.items()}, "Evidence vintage")
    x = summarize(r["data"])
    require(r["month_order"] == ["2025-10", "2025-11", "2025-12"], "Reporting period")
    require(x["nov_b1_stress_floor_t"] > 0 and x["yend_b1_stress_floor_t"] > 0, "Precision sensitivity")
    require(x == r["statistics"] and x["nov_b1_priority"]["still_short_t"] > 0 and
            x["nov_b1_priority"]["free_t"] == 0 and x["yend_b1_min_gap_even_with_all_stock_t"] > 0,
            "Bound check")
    require(r["firm"] == "山西东拓" and r["smm_restatement_start"] == "2026-04-30"
            and r["historical_deduplication"] is False, "Perimeter")
    return x


def run(folder, out):
    v = parse(folder)
    r = dict(sha256_lf=fingerprints(FILES), source_sha256={k:x["sha256"] for k,x in SRC.items()},
             firm="山西东拓", month_order=["2025-10","2025-11","2025-12"],
             units="physical tonnes, book amounts in 10000 CNY, recovery fraction and value shares",
             condition="Original due dates, priority to deliveries, disclosed supply only. No legal lock inferred.",
             smm_restatement_start="2026-04-30", historical_deduplication=False,
             data=v, statistics=summarize(v))
    validate(r)
    return finish(private_directory(out), r, {"release.csv":scenarios(v)})


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--folder", type=Path)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--publish", action="store_true")
    a = ap.parse_args()
    require(bool(a.folder)==bool(a.out) and (not a.publish or a.folder), "Use separate source and output folders")
    report = run(a.folder,a.out) if a.folder else read(OUT)
    if a.publish:
        write_json(OUT,report)
    print(validate(report))
