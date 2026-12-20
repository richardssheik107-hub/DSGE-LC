"""Reconcile booked, dispatched, controlled and pledged goods using six public filings."""
import argparse
import re
from decimal import Decimal
from pathlib import Path

from .record import (ROOT, VERIFY, check_hashes, close, digest, fingerprints, finish,
                     private_directory, read, require, write_json)

REF = ROOT/"references/lc_evidence_title_flow_20261220.json"
OUT = VERIFY/REF.name
FILES = [REF, Path(__file__).resolve()]
DATES = ("2026-06", "2025-12", "2024-12", "2023-12")
# In physical PDF coordinates, origin lower left. Columns alternate <=3 months
# (issuer's "3个月以内") and the adjacent "3个月以上" heading.
Y = dict(transit=435, ready=417, semi=400, materials=381, outsourced=364,
         sent=347, total=329, mo_sent=311, mo_ready=258)
BOX = [(192, 232), (234, 276), (278, 318), (320, 359),
       (361, 403), (405, 436), (438, 479), (481, 513)]
PRODUCTS = tuple(Y)[:6]
UNIT = .005
NUMBER = r"([0-9,]+\.\d{2})"


def clean(s):
    return re.sub(r"\s+", "", s)


def checked(folder, row, fetch):
    file = folder/row["file"]
    if fetch and not file.exists():
        import requests
        response = requests.get(row["url"], timeout=40, allow_redirects=False)
        require(response.status_code == 200 and response.content.startswith(b"%PDF-"), "PDF required")
        import hashlib
        require(hashlib.sha256(response.content).hexdigest() == row["sha256"], "Source revision")
        file.parent.mkdir(parents=True, exist_ok=True)
        with file.open("xb") as fp:
            fp.write(response.content)
    require(file.stat().st_size == row["size"] and digest(file) == row["sha256"], "Wrong file")
    return file


def table(text):
    out = {}
    for name, y in Y.items():
        data = []
        for lo, hi in BOX:
            value = clean(text.get_text_bounded(lo, y-6, hi, y+6))
            require(not value or re.fullmatch(NUMBER, value), "Age grid")
            data.append(float(value.replace(",", "")) if value else None)
        out[name] = data
    return out


def load(folder, fetch):
    import pypdfium2 as py
    pages, grid = {}, None
    for name, row in read(REF)["sources"].items():
        docs = {}
        with py.PdfDocument(checked(folder, row, fetch)) as doc:
            for k, tokens in row["locators"].items():
                page = doc[int(k)-1]
                tp = page.get_textpage()
                try:
                    s = clean(tp.get_text_bounded())
                    require(all(word in s for word in tokens), f"{name} p{k}")
                    docs[int(k)] = s
                    if name == "ys_sep_audit" and k == "51":
                        grid = table(tp)
                finally:
                    tp.close()
                    page.close()
        pages[name] = docs
    return pages, grid


def numbers(text, pattern):
    out = re.findall(pattern, text)
    require(len(out) == 1, f"Unique table row expected: {pattern}")
    row = out[0] if isinstance(out[0], tuple) else (out[0],)
    return [float(k.replace(",", "")) for k in row]


def extract(pages, grid):
    ys, h = pages["ys_sep_audit"], pages["ys_h126"][93]
    headings = "2026年6月30日2025年12月31日2024年12月31日2023年12月31日"
    require(headings+"3个月以内3个月以上"*4 in ys[51], "Date order")
    sector = numbers(ys[51].split("钼产品")[0], "3个月以上"+(NUMBER+NUMBER+"%")*4+"合计"+(NUMBER+"100.00%")*4)
    current, previous = (numbers(x, "深加工锂产品"+NUMBER*2+NUMBER+"%"+NUMBER+NUMBER+"%钼产品")
                         for x in reversed(ys[52].split("注：")[:2]))
    for v, x in zip((current, previous), sector[-4:-2], strict=True):
        close(v[0], x)
        close(v[3]*100/x, v[4], UNIT)
    full = {}
    for name, word in [("ready", "库存商品"), ("sent", "发出商品")]:
        total = [numbers(ys[49], word+NUMBER)[0]] + numbers(ys[50].split("2024年12月31日")[0], word+NUMBER*3)[:1]
        more = re.findall(word+NUMBER, ys[50])
        require(len(more) == 3, "Periods")
        total += [float(v.replace(",", "")) for v in more[1:]]
        interim = numbers(h.split("(2)确认为")[0], word+NUMBER*6)
        for i in (0, 1):
            value = interim[3*i]/10000
            close(total[i], value, UNIT)
            total[i] = value
        full[name] = total

    def agent(data, key):
        entries = re.findall(r"客户(七十[一六七八])碳酸锂"+NUMBER*4, data[key])
        require([t[0] for t in entries] == ["七十一", "七十六", "七十七", "七十八", "七十一"], "Sequence")
        text = "".join(data[k] for k in data if k > key)
        old = numbers(text, "2024年销售客户七十一"+NUMBER+r"吨碳酸锂，其中(\d+)吨")
        sold = numbers(text, "2025年销售客户七十六"+NUMBER+r"吨碳酸锂，其中(\d+)吨")
        direct = numbers(text, "剩余的"+NUMBER+"吨公司未取得控制权")
        require("客户七十七、客户七十八、客户七十一未控制存货" in text and
                "客户自行前往上游供应商处提货" in text, "Control")
        return dict(sales=[float(t[1].replace(",", "")) for t in entries],
                    old=old, acquired=sold, direct=direct[0])

    distribution = agent(pages["shida"], 61)
    require(distribution == agent(pages["shida_cpa"], 68), "Republished table")
    g = pages["guolian"]
    row = numbers(g[50], r"碳酸锂(\d+)手折合(\d+)吨，其中(\d+)手折合(\d+)吨金额"+NUMBER+"元")
    tag = numbers(g[50], "期货交易保证金"+NUMBER+"元")
    pledged = numbers(g[57], "存货-碳酸锂"+NUMBER)
    posted = numbers(g[45], "广州期货交易所"+NUMBER*2+"%"+NUMBER)
    close(numbers(g[44].split("应收质押保证金")[-1], "广州期货交易所"+NUMBER)[0], tag[0])
    close(tag[0], posted[2])
    close(row[4], pledged[0])
    metal = numbers(g[50], "被套期项目-不锈钢"+NUMBER*4+"被套期项目-碳酸锂"+NUMBER*4+"合计"+NUMBER*4)
    other = numbers(g[57], "标准仓单"+NUMBER*2+"合计")
    fair = numbers(g[73], "（二）被套期项目"+NUMBER)
    return dict(cells=grid, sector=sector[-4:], balances=full, turnover=[current, previous],
                trade=distribution, warehouse=dict(counts=row, collateral=posted, balances=metal,
                                                   other=other[0], fair=fair[0]))


def visible(seq):
    return [x for x in seq if x is not None]


def cell_bounds(grid, k, item):
    """Use nonnegativity and age totals; an empty cell is not observed zero."""
    total = grid["total"][k]
    published = visible(grid[key][k] for key in PRODUCTS)
    floor = sum(x-UNIT for x in published)
    require(all(v > UNIT for v in published) and floor <= total+UNIT+1e-9, "Age lower sums")
    if len(published) == len(PRODUCTS):
        require(sum(published)+UNIT*len(published) >= total-UNIT-1e-9, "Age upper sums")
    x = grid[item][k]
    if x is None:
        return 0., max(0., total+UNIT-floor)
    return x-UNIT, x+UNIT


def reconcile(data, i):
    """Exhibit nonnegative balances satisfying all age totals jointly.

    The witness is not a recovered monthly stock breakdown. The age cells
    are separately rounded and unreported categories have no prescribed zero.
    """
    import numpy as np
    from scipy.optimize import linprog
    grid = data["cells"]
    first = 2*i
    matrix = np.eye(12)
    bounds = []
    for name in PRODUCTS:
        for j in (first, first+1):
            v = grid[name][j]
            bounds.append((0., None) if v is None else (v-UNIT, v+UNIT))
    A, b = [], []
    for coord, total in [(matrix[::2].sum(axis=0), grid["total"][first]),
                         (matrix[1::2].sum(axis=0), grid["total"][first+1]),
                         (matrix.sum(axis=0), data["sector"][i])]:
        A.extend((coord, -coord))
        b.extend((total+UNIT, -total+UNIT))
    for name in ("sent", "ready"):
        offset = 2*PRODUCTS.index(name)
        A.append(matrix[offset]+matrix[offset+1])
        peer = visible(grid["mo_"+name][first:first+2])
        slack = UNIT/10000 if i < 2 else UNIT
        b.append(data["balances"][name][i]+slack-sum(peer)+len(peer)*UNIT)
    sol = linprog(np.zeros(12), A, b, bounds=bounds, method="highs-ds",
                  options={"primal_feasibility_tolerance": 1.e-9})
    require(sol.success and max(np.array(A)@sol.x-b) < 1e-7, "Joint precision")
    require(all(lo-1e-7 <= x and (hi is None or x <= hi+1e-7)
                for x, (lo, hi) in zip(sol.x, bounds, strict=True)), "Witness cells")
    return True


def booked(data, i):
    grid = data["cells"]
    ids = (2*i, 2*i+1)
    age = sum(grid["total"][j] for j in ids)
    close(age, data["sector"][i], UNIT*3)
    interval = {}
    present = {}
    for key in PRODUCTS:
        lower, upper = zip(*(cell_bounds(grid, j, key) for j in ids))
        interval[key] = [sum(lower), sum(upper)]
        terms = visible(grid[key][j] for j in ids)
        present[key] = sum(terms) if terms else None

    # The consolidated shipped balance includes at least the molybdenum and
    # deep-processed lithium rows. No assumption that all other entries are nil.
    total = data["balances"]["sent"][i]
    moly = grid["mo_sent"][2*i]
    coarse = UNIT/10000 if i < 2 else UNIT
    limit = total+coarse-(moly-UNIT)
    low, high = interval["sent"]
    require(low <= limit+1e-9, "Total dispatched")
    interval["sent"][1] = min(high, limit)
    subtotal = data["balances"]["ready"][i]
    residual = subtotal-sum(visible(grid["mo_ready"][j] for j in ids))-present["ready"]
    require(residual > -UNIT*6, "Consolidated goods")
    g, h = interval["ready"]
    u, v = interval["sent"]
    shares = [u/(u+h), v/(v+g)]
    flow = dict(date=DATES[i], joint=reconcile(data, i), visible=present, intervals=interval,
                consolidated_other_ready=residual, dispatched_share=shares)
    if i < 2:
        start, _, _, used, _ = data["turnover"][i]
        close(start, data["sector"][i])
        require(0 <= used <= start+2*UNIT, "Post-close realizations")
        remain = max(0., start-used+2*UNIT)
        groups = dict(ready=g, sent=u, combined=u+g)
        flow.update(remaining_max=remain, cleared_min={k: max(0., 1-remain/w) for k, w in groups.items()})
    return flow


def physical_share(share, relative_unit_cost):
    """Only for a counterfactual common physical unit, not an imputation."""
    require(0 <= share <= 1 and relative_unit_cost > 0, "Share")
    return share/(share+relative_unit_cost*(1-share))


def mix(new, old):
    a, b = new["dispatched_share"][0], old["dispatched_share"][1]
    require(0 < b < a < 1, "Dated comparison")
    scale = a*(1-b)/(b*(1-a))
    return dict(value_change_min=a-b, cost_ratio_change_needed=scale,
                conditional_change_if_half_to_double=physical_share(a, 2.)-physical_share(b, .5))


def trade(x):
    old, cut = x["old"]
    sold, owned = x["acquired"]
    direct = x["direct"]
    q = x["sales"]
    require(len(q) == 5 and q[0] == old and q[1] == sold and 0 < cut <= old, "Trade scope")
    close(owned+direct, sold)
    total = sum(q[1:])
    return dict(total=total, noncontrolled_76=direct/sold, controlled_76=owned/sold,
                identified_control_interval=[owned/total, 1-direct/total],
                if_three_net_noncontrolled=(total-owned)/total, additional_control_needed=cut-owned,
                same_buyer_change=q[-1]-old, same_buyer_amount_controlled_old_min=cut,
                prior_ready_share_min=cut/old)


def restricted(x):
    n, tons, contracts, blocked, amount = x["counts"]
    market, discount, margin = x["collateral"]
    require(n == tons and contracts == blocked and 0 < blocked < tons, "Warehouse denominator")
    b = x["balances"]
    for j in range(4):
        close(b[j]+b[4+j], b[8+j], .01)
    close(market*discount/100, margin, .01)
    close(b[8]+x["other"], x["fair"], .01)
    # The two carrying adjustments offset; do not silently substitute carrying
    # value for either gross balance or pledged market value.
    close(b[5]-b[4], b[0]-b[1], .01)
    delta = Decimal(str(amount))-Decimal(str(b[4]))*Decimal(str(blocked))/Decimal(str(tons))
    require(abs(delta) <= Decimal(".01"), "Quantity and amount differ")
    return dict(share=blocked/tons, unpledged_upper=tons-blocked, pledged_amount_delta=float(delta),
                adjustment=b[5]-b[4], margin_fraction_of_restricted=margin/amount,
                margin_fraction_of_market=margin/market)


def compute(raw):
    series = [booked(raw, i) for i in range(len(DATES))]
    return dict(producer=series, mix=mix(series[0], series[1]), agency=trade(raw["trade"]),
                restrictions=restricted(raw["warehouse"]))


def validate(v):
    check_hashes(v, FILES)
    sources = read(REF)["sources"]
    require(len(sources) == 6 and all(row["url"].startswith("https://") and
            len(row["sha256"]) == 64 and row["size"] > 0 for row in sources.values()), "Filings")
    require(sum(len(row["locators"]) for row in sources.values()) == 19, "Page count")
    require(compute(v["input"]) == v["summary"], "Arithmetic")
    return v


def run(folder, out, fetch):
    sig = fingerprints(FILES)
    private_directory(out)
    raw = extract(*load(folder, fetch))
    result = compute(raw)
    table = []
    for item in result["producer"]:
        for name, bounds in item["intervals"].items():
            table.append(dict(report=item["date"], category=name,
                              visible=item["visible"][name], low=bounds[0], high=bounds[1]))
    record = validate(dict(sha256_lf=sig, input=raw, summary=result))
    return finish(out, record, {"producer.csv": table})


if __name__ == "__main__":
    cmd = argparse.ArgumentParser(description=__doc__)
    cmd.add_argument("--pdf", type=Path)
    cmd.add_argument("--out", type=Path)
    cmd.add_argument("--publish", action="store_true")
    cmd.add_argument("--fetch", action="store_true")
    args = cmd.parse_args()
    if args.pdf or args.out:
        require(args.pdf and args.out, "Need both pdf and output")
        audit = run(args.pdf, args.out, args.fetch)
        if args.publish:
            write_json(OUT, audit)
    else:
        require(not args.publish and not args.fetch, "Use local mode")
        audit = validate(read(OUT))
    z = audit["summary"]
    for item in z["producer"]:
        print(item["date"], item["dispatched_share"], item.get("cleared_min"))
    print(z["mix"], z["agency"], z["restrictions"])
