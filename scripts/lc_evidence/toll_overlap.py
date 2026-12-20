"""Audit who commissioned, produced and was assigned the same lithium batch."""
import argparse
import hashlib
import re
from pathlib import Path

from .record import (ROOT, VERIFY, check_hashes, close, digest, fingerprints, finish,
                     private_directory, read, require, write_json)

REF = ROOT/"references/lc_evidence_toll_overlap_20261220.json"
OUT = VERIFY/REF.name
GRID = VERIFY/"lc_evidence_reserved_grid_20261220.json"
BATCH = VERIFY/"lc_evidence_batch_custody_20261220.json"
FILES = [REF, GRID, BATCH, Path(__file__).resolve()]
NAME = "湖南永杉锂业有限公司"
V = r"([0-9,]+\.[0-9]{2})"
TON = r"([0-9,]+)"


def fetch_source(folder, source, fetch):
    path = folder/source["file"]
    if fetch and not path.exists():
        import requests

        r = requests.get(source["url"], timeout=45, allow_redirects=False)
        require(r.status_code == 200 and hashlib.sha256(r.content).hexdigest() == source["sha256"],
                "Source unavailable or changed. Keep the original version.")
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as out:
            out.write(r.content)
    require(path.stat().st_size == source["size"] and digest(path) == source["sha256"], "Archive")
    return path


def get(text, pattern):
    hits = re.findall(pattern, text)
    require(len(hits) == 1, "Expected one match for "+pattern)
    row = hits[0] if isinstance(hits[0], tuple) else (hits[0],)
    return [float(x.replace(",", "")) for x in row]


def verify_column(page):
    def x(word):
        query = page.search(word)
        try:
            where = query.get_next()
            require(where is not None and query.get_next() is None, "Column label")
            return page.get_charbox(where[0])[0]
        finally:
            query.close()

    first, second = x("期末账面余额"), x("期初账面余额")
    require(first < second and abs(x("31,097,345")-first) < (second-first)/2, "Not ending balance")


def archive(folder, fetch=False):
    import pypdfium2 as py
    from bs4 import BeautifulSoup

    texts = {}
    for key, source in read(REF)["sources"].items():
        path = fetch_source(folder, source, fetch)
        if path.suffix == ".html":
            texts[key] = BeautifulSoup(path.read_bytes(), "html.parser").get_text(strip=True)
            continue
        chunks = {}
        with py.PdfDocument(path) as doc:
            for n in source["pages"]:
                sheet = doc[n-1]
                tp = sheet.get_textpage()
                try:
                    if key == "ysh1" and n == 155:
                        verify_column(tp)
                    chunks[n] = re.sub(r"\s+", "", tp.get_text_bounded())
                finally:
                    tp.close()
                    sheet.close()
        texts[key] = chunks
    return texts


def purchases(pages):
    text = "".join(pages.values())
    require(all(m in text for m in ("2021年11月16日", "2021年12月和2022年6月", "三方合作协议", "委托永杉锂业",
            "用于置换同等数量", "2022年8月-2023年3月交付巴斯夫杉杉", "折算成氢氧化锂产品",
            "采购数量根据期后3个月的平均采购价格或合同约定价格进行换算")), "Contract conditions")
    year, month, ore = get(text, r"(\d{4})年(\d+)月，发行人从Pilbara采购的"+TON+"吨锂辉石到达太仓港口")
    y, m = get(
        text, r"发行人于(\d{4})年(\d+)月和2022年6月向巴斯夫杉杉采购")
    lead = int(12*(year-y)+month-m)
    require(lead > 0, "Ore arrival timing")
    exchange, = get(text, "向巴斯夫杉杉采购"+TON+"吨SQM碳酸锂")
    tranches = get(text, "分别提供了约"+TON+"吨和"+TON+"吨SQM碳酸锂")
    estimate, funds = get(text, NAME+"碳酸锂委托加工费吨"+V+V)
    fee, = get(text, NAME+"碳酸锂"+V+r"[0-9]+\.\d{2}%")
    rate, = get(text, "碳酸锂"+NAME+"元/KG"+V)
    return dict(ore_t=ore, months_before_arrival=lead, swapped_t=exchange, approximately_t=tranches,
                advance_estimated_t=estimate, advance_wan=funds), dict(fee_wan=fee, yuan_kg=rate)


def yearly(pages):
    text = "".join(pages.values())
    total, = get(text, "永杉锂业采购碳酸锂及加工服务"+V)
    direct, = get(text, NAME+"共采购"+TON+"吨碳酸锂")
    first = get(text, "在2022年10月和11月的供应量"+TON+"吨，锁定采购价格为"+V+"万元/吨")
    last = get(text, "12月采购碳酸锂的数量为"+TON+"吨，采购价格为"+V+"万元/吨")
    quantity, price = get(text, "将该批锂辉石加工成"+TON+"吨电池级碳酸锂，加工费为"+V+"万元/吨")
    require("向永杉锂业预付人民币1.5亿元" in text and "20,000吨锂辉石销售给永杉锂业" in text,
            "Other transactions")
    return dict(total_wan=total, direct_t=direct, purchases=[first, last],
                toll_t=quantity, stated_fee_wan_t=price)


def parse(t):
    lot, full = purchases(t["trade1"])
    previous, half = purchases(t["trade2"])
    annual = yearly(t["trade1"])
    require(previous == lot and purchases(t["trade3"]) == (lot, full) and
            purchases(t["trade4"]) == (lot, half) and yearly(t["trade3"]) == annual,
            "Conflicting issuer/accountant disclosures")
    require("2021年12月31日" in t["trade1"][766] and "2021年12月31日" in t["trade2"][417],
            "Advance vintage")
    open_yuan, = get(t["ysnote"][13], "在手订单额为"+V+"元")
    require("均为本年新签尚未履行完毕加工业务订单" in t["ysnote"][13] and
            "6月下旬开始实现批量销售" in t["ysnote"][13] and "全线贯通投产" in t["ysh1"][11],
            "Scope of book")
    due, = get(t["ysh1"][155], "合同负债蜂巢能源科技股份有限公司"+V)
    require("10,000吨电池级碳酸锂" in t["ysyr"][9] and "2022年6月" in t["ysyr"][12], "Plant")
    q, sold, balance = get(t["ysyr"][16], "碳酸锂吨"+r"([0-9,]+\.\d{3})"*3)
    product, carbonate = get(t["ysreply"][14], "库存商品"+V+"——碳酸锂"+V)
    combined, backlog = get(t["ysreply"][14], "库存商品数量"+V+"吨，在手订单"+V+"吨")
    require("6月28日上午" in t["rednet"] and "第300吨电池级碳酸锂" in t["rednet"], "Public event")
    plant = dict(june_processing_book_yuan=open_yuan, june_advance_liability_yuan=due,
                 june28_event_t=300, full_capacity_t_year=10000, annual_output_t=q,
                 annual_sales_t=sold, annual_stock_t=balance, year_goods_wan=product,
                 year_carbonate_t=carbonate, year_two_salts_t=combined, year_book_t=backlog)
    return dict(lot=lot, half=half, full=full, yearly=annual, plant=plant)


def charge_volume(fee_wan, yuan_kg):
    """Counterfactual same-cohort weighted unit price. No conversion of ore into carbonate."""
    require(fee_wan > .005 and yuan_kg > .005, "Positive price and value")
    return [10*(fee_wan+i)/(yuan_kg-i) for i in (-.005, 0., .005)]


def overlap(total, earmarked, completed):
    require(0 <= completed <= total and 0 <= earmarked <= total, "Same batch")
    return [max(0., completed+earmarked-total), min(earmarked, completed)]


def overlap_cases(z):
    lot, annual, plant = z["lot"], z["yearly"], z["plant"]
    w, deal = annual["toll_t"], lot["swapped_t"]
    h1 = charge_volume(**z["half"])
    year = charge_volume(**z["full"])
    require(year[0] <= w <= year[-1] and h1[-1] < year[0], "Volume cross-check")
    close(sum(lot["approximately_t"]), deal)
    close(sum(q for q, _ in annual["purchases"]), annual["direct_t"])
    close(round(z["full"]["yuan_kg"]/10, 2), annual["stated_fee_wan_t"])
    direct = annual["total_wan"]-z["full"]["fee_wan"]
    diff = direct-sum(q*unit for q, unit in annual["purchases"])
    require(abs(diff) <= .01+.005*annual["direct_t"], "Stated unit prices")
    # The last two columns are a counterfactual. Invoicing, completion, conversion and pickup
    # need not coincide and the actual first-half physical overlap is not observed.
    lower, upper = overlap(w, deal, h1[1])
    less = overlap(w+.5, deal-.5, h1[0])[0]
    more = overlap(w-.5, deal+.5, h1[-1])[1]
    needed = h1[0]-plant["june28_event_t"]
    ratio = lot["advance_wan"]*10000/plant["june_advance_liability_yuan"]
    return dict(
        direct_wan=round(direct, 2), direct_less_rate_reconstruction_wan=round(diff, 2),
        formula_t=year, h1_formula_t=h1, h2_implied_rate_yuan_kg=(
            10*(z["full"]["fee_wan"]-z["half"]["fee_wan"])/(year[1]-h1[1])),
        advance_estimate_rate_wan_t=lot["advance_wan"]/lot["advance_estimated_t"],
        advance_to_liability=ratio, residual_at_113_yuan=round(lot["advance_wan"]*10000-
            1.13*plant["june_advance_liability_yuan"], 4),
        # Contract volumes are expressed in initial carbonate units before substitution.
        assigned_pct=100*deal/w, assigned_range_pct=[100*(deal+i)/(w-i) for i in (-.5, .5)],
        unallocated_to_swap_t=w-deal,
        first_tranche_before_ore_months=lot["months_before_arrival"], december2021_from_this_ore_at_plant_t=0,
        h1_overlap_if_same_time_t=[lower, upper],
        h1_overlap_if_rounded_and_same_time_t=[less, more],
        h1_on_site_if_timing_unverified_and_original_units_t=[0., deal],
        time_check_t=needed, minimum_average_if_three_dates_t_day=needed/3.,
        versus_annual_uniform=needed/3.*365/plant["full_capacity_t_year"],
        two_salts_book_to_product_pct=100*plant["year_book_t"]/plant["year_two_salts_t"],
        annual_stock_vs_note_t=round(plant["annual_stock_t"]-plant["year_carbonate_t"], 4))


def physical_test(reported, batch, ceiling):
    """Permit any fraction of toll output in the reported total. Keep non-toll output whole."""
    require(reported > 0 and batch > 0 and 0 < ceiling < 1, "Domain")
    # Q = reported + (1-r)T + M ; T >= linked fraction of the disclosed batch.
    return dict(ceiling=ceiling, minimum_all_toll_included=batch/reported,
                minimum_allowing_exclusion=batch/(reported+batch),
                missing_non_toll_necessary_t=max(0., batch/ceiling-reported-batch),
                largest_linked_fraction=min(1., ceiling*reported/((1-ceiling)*batch)),
                smallest_unmatched_t=max(0., batch-ceiling*reported/(1-ceiling)))


def benchmarks(z):
    def bound(v):
        support = v["support"]
        require(support["lower"]["q"] > 0 and support["upper"]["toll"] > 0, "Support")
        return support["upper"]["toll"]/support["lower"]["q"]

    old, grid = read(GRID), read(BATCH)
    r = old["cases"][26]
    require(r["id"] == 26 and old["scope"]["months"] == grid["scope"]["months"] == 69,
            "Historical support")
    rows = grid["cases"]
    good = [x for x in rows if x["support"]["minimum"] > 0]
    require(len(rows) == 45 and len(good) == 16, "Candidate count")
    require(all(x["case"]["processing"] == .5 for x in rows) and
            r["design"]["processing"] == .5, "Toll coefficient")
    limits = dict(R26=bound(r), all45=max(map(bound, rows)), supported16=max(map(bound, good)))
    # Rounded reported annual production and integer annual toll tonnage, favorable endpoints.
    y, b = z["plant"]["annual_output_t"]+.0005, z["yearly"]["toll_t"]-.5
    return {tag:physical_test(y, b, u) for tag,u in limits.items()}


def summary(z):
    return dict(contract=overlap_cases(z), production=benchmarks(z))


def validate(report):
    check_hashes(report, FILES)
    require(report["summary"] == summary(report["input"]), "Summary mismatch")
    return report


def run(folder, out, fetch=False):
    home = folder.resolve()
    require(not home.is_relative_to(ROOT) or home.is_relative_to(ROOT/"local"), "Use private input")
    raw = parse(archive(home, fetch))
    result = validate(dict(sha256_lf=fingerprints(FILES), input=raw, summary=summary(raw)))
    # At both extreme allocations the same totals and marginals must be recovered.
    total, booked = raw["yearly"]["toll_t"], raw["lot"]["swapped_t"]
    contract = result["summary"]["contract"]
    h = contract["h1_formula_t"][1]
    allocations = []
    for case, hit in zip(("lower", "upper"), contract["h1_overlap_if_same_time_t"], strict=True):
        four = [hit, h-hit, booked-hit, total-h-booked+hit]
        require(min(four) >= -1e-8, "Negative quantity")
        close(sum(four), total)
        close(four[0]+four[2], booked)
        close(four[0]+four[1], h)
        allocations.append(dict(case=case, h1_assigned=four[0], h1_other=four[1],
                                later_assigned=four[2], later_other=four[3]))
    return finish(private_directory(out), result, {"conditional.csv":allocations})


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--folder", type=Path)
    cli.add_argument("--out", type=Path)
    cli.add_argument("--fetch", action="store_true")
    cli.add_argument("--publish", action="store_true")
    args = cli.parse_args()
    if args.folder:
        require(args.out is not None, "Specify --out")
        rec = run(args.folder, args.out, args.fetch)
        if args.publish:
            write_json(OUT, rec)
    else:
        require(not (args.out or args.fetch or args.publish), "Specify --folder")
        rec = validate(read(OUT))
    print(rec["summary"]["production"]["all45"])
