"""What can an annual sale tell us about material still at the plant?"""
import argparse
from pathlib import Path

from . import settlement_stock_sources as source
from .record import (VERIFY, check_hashes, close, fingerprints, finish,
                     private_directory, read, require, write_json)

OUT = VERIFY / "lc_evidence_settlement_stock_20261223.json"
FILES = [Path(__file__).resolve(), Path(source.__file__).resolve()]
PLAN = dict(quantity_half_unit_t=0.005, yoy_half_unit_pp=0.005,
            quantities_in_tonnes=True, revenue_conversions=False, total_salts_converted=False,
            first_half_days=182, annual_days=365, independent_reading_of_dashes=True,
            samples=["2012–2014M10 Galaxy", "2017–2020H1 Weihua", "2024–2025 Fangyuan",
                     "2024–2025 Shida bilateral trade subset"],
            estimate=False, identify_free_or_transferred_inventory=False)
D = PLAN["quantity_half_unit_t"]


def pair(a, b):
    require(a <= b + 1e-9, "Inconsistent bounds")
    return [round(a, 9), round(b, 9)]


def gap(a, b, n):
    return pair(a - b - n * D, a - b + n * D)


def galaxy(table):
    out = {}
    for prior, year in [("2012", "2013"), ("2013", "2014M10")]:
        q, s, i = table[year]
        out[year] = gap(table[prior][2] + q, s + i, 4)
    return dict(other_use_t=out, listed_stock_t={k: v[2] for k, v in table.items()},
                production_includes_toll_from_2014=True, stock_scope_explicit=False)


def trade(table):
    t24, c76, c77, c78, c71 = table
    require(t24 >= 160 and min(c77, c78, c71) > 0, "Trade quantities")
    close(c76, 60 + 510)
    n25 = c76 + c77 + c78 + c71
    absent = 510 + c77 + c78 + c71
    close(n25, 60 + absent)
    # Conservative: take 160 (integer text) to nearest tonne, totals to 0.01 t.
    min_share = (160 - .5) / (t24 + D)
    return dict(same_label_controlled_2024_min_share=160 / t24,
                same_label_controlled_2025_share=0, fixed_share_minimax_pp=50 * min_share,
                y2024_unclassified_t=t24 - 160, y2025_subset_t=n25,
                controlled_t=60, uncontrolled_t=absent, uncontrolled_share=absent/n25,
                bypass_t_min=510, bypass_min_share=510/n25,
                possible_warehouse_throughput_t=pair(0, n25-510),
                possible_own_warehouse_throughput_t=pair(0, 60))


def backsolve(value, growth_pp):
    """Earlier value compatible with NEXT year's printed rate; never a measured level."""
    factor = 1 + growth_pp/100
    e = PLAN["yoy_half_unit_pp"]/100
    require(factor > e and value > D, "YoY inversion")
    return pair((value-D)/(factor+e), (value+D)/(factor-e))


def fangyuan(data):
    q, s, y, *change = data["2024"]
    p, r, z, *new = data["2025"]
    total = data["including"]
    prior = [backsolve(value, growth) for value, growth in zip([q, s, y], change)]
    for old, current, yoy in zip([q, s, y], [p, r, z], new):
        require(abs((current/old-1)*100-yoy) <= .005, "2025 vs 2024")
    missing = pair(prior[2][0]+q-s-y-3*D, prior[2][1]+q-s-y+3*D)
    rest = gap(y+p, r+z, 4)
    service = gap(total, p, 2)
    # If Y = own + customer component and own flows close exactly,
    # Y24 - own24 >= gap25. The old scope would have to absorb this amount.
    own = pair(z+r-p-3*D, z+r-p+3*D)
    require(0 <= own[0] <= own[1] <= y-D, "Conditional switch witness")
    # If both stocks include other goods, the quantities booked outside the sales
    # column must remove the observed net gap plus any incremental service output.
    implied_out = gap(y+total, z+r, 4)
    return dict(from_2024_yoy_only_t=prior, other_use_2024_if_same_scope_t=missing,
                other_use_2025_t=rest, service_2025_t=service,
                implied_opening_own_t_if_switch=own,
                min_2024_scope_difference_share=1-own[1]/(y-D),
                min_other_stock_2023_if_joint=round(prior[2][0]-own[1]+q-s-2*D, 8),
                if_all_stock_includes_service_required_2025_outflow_t=implied_out,
                quantity_known_2023=False, closing_scope_identified=False)


def weihua(data):
    for ownq, owns, tollq, tolls, q, s in data.values():
        for own, toll, full in [(ownq, tollq, q), (owns, tolls, s)]:
            if toll is None:
                require(full >= own - 2*D, "Negative residual")
            else:
                close(own + toll, full)
    q18, s18 = data["2018"][2:4]
    q19, s19 = data["2019"][2:4]
    own20, _, dash, s20, total20, _ = data["2020H1"]
    require(dash is None and s20 > 0, "No direct toll output reported")
    q20max = max(0, total20 - own20 + 2*D)
    growth = gap(q19, s19, 2)
    draw = pair(s20-D-q20max, s20+D)
    # With arbitrary nonnegative opening and closing balances, both inequalities apply.
    lower = max(growth[0], draw[0])
    # Special case: no carry-in at the end of 2018; the dash is still not set to zero.
    tighter = pair(lower, growth[1])
    # Conditional falsification: balance = intercept + d * period's mean daily toll output.
    # First differences remove an unknown intercept. Outer bounds allow independent rounding.
    a = pair((q19-q18-2*D)/365, (q19-q18+2*D)/365)
    b = pair((q19-D)/365-q20max/182, (q19+D)/365)
    require(min(a[0], b[0], growth[0], draw[0]) > 0, "Sign convention")
    slope_up = pair(growth[0]/a[1], growth[1]/a[0])
    slope_down = pair(draw[0]/b[1], draw[1]/b[0])
    # For any d >= 0, max absolute error is at least max(growth_min-d*a_max,
    # d*b_min-draw_max, 0). Their intersection is a conservative lower bound.
    error = max(0, (growth[0]*b[0]-draw[1]*a[1])/(a[1]+b[0]))
    return dict(toll_2018_net_t=gap(q18, s18, 2), toll_2019_net_t=growth,
                max_implied_2020h1_toll_output_t=q20max, toll_2020h1_draw_t=draw,
                opening_2020_at_least_t_no_other_flows=lower,
                closing_2019_if_no_opening_t=tighter,
                fixed_days_from_2019=slope_up, fixed_days_from_2020h1=slope_down,
                fixed_days_minimax_net_error_t=round(error, 6),
                unconstrained_2019_upper=None, transferred_min=0, on_site_min=0)


def summarize(rows):
    return dict(weihua=weihua(rows["wh"]), galaxy=galaxy(rows["gx"]),
                fangyuan=fangyuan(rows["fy"]), shida=trade(rows["sd"]))


def local_tables(rows):
    result = []

    def add(name, when, mode, p, s, i=None):
        result.append(dict(name=name, when=when, type=mode, output_t=p, reported_sales_t=s,
                           reported_stock_t=i))

    for year, (p, s, tq, ts, q, v) in rows["wh"].items():
        add("Weihua", year, "own", p, s)
        add("Weihua", year, "service", tq, ts)
        add("Weihua", year, "both", q, v)
    for year, row in rows["gx"].items():
        add("Galaxy", year, "printed", *row)
    for year in ["2024", "2025"]:
        add("Fangyuan", year, "printed", *rows["fy"][year][:3])
    add("Fangyuan", "2025", "including_service", rows["fy"]["including"], None)
    for label, t in zip(["2024-71", "2025-76", "2025-77", "2025-78", "2025-71"], rows["sd"]):
        add("Shida", label[:4], "trade_customer_" + label[-2:], None, t)
    return result


def run(root, out):
    pages = {}
    log = [source.verify_one(root, item, pages) for item in source.SOURCES]
    rows = source.parse(pages)
    v = dict(plan=PLAN, sha256_lf=fingerprints(FILES), verified_files=len(log),
             checked_pages=len(pages), **summarize(rows))
    return finish(private_directory(out), v, {"files.csv": log, "physical.csv": local_tables(rows)})


def validate(v):
    check_hashes(v, FILES)
    require(v["plan"] == PLAN and v["verified_files"] == len(source.SOURCES) == 15 and
            v["checked_pages"] == sum(len(s["anchors"]) for s in source.SOURCES) == 34,
            "Evidence set changed")
    require(set(v["local_sha256"]) == {"physical.csv", "files.csv"} and
            all(len(d) == 64 for d in v["local_sha256"].values()), "Private fingerprints")
    wh = v["weihua"]
    require(wh["closing_2019_if_no_opening_t"] == [635.615, 635.63] and
            wh["unconstrained_2019_upper"] is None and wh["fixed_days_from_2019"][0] >
            wh["fixed_days_from_2020h1"][1] and wh["fixed_days_minimax_net_error_t"] > 160,
            "Carryover or day bounds")
    fy = v["fangyuan"]
    require(fy["other_use_2025_t"] == [48.05, 48.09] and
            fy["service_2025_t"] == [1015.74, 1015.76] and
            0.85 < fy["min_2024_scope_difference_share"] < 0.87 and
            not fy["quantity_known_2023"], "Definition changes")
    sd = v["shida"]
    close(sd["controlled_t"] + sd["uncontrolled_t"], sd["y2025_subset_t"])
    require(sd["y2025_subset_t"] == 1142 and sd["bypass_t_min"] == 510 and
            sd["possible_warehouse_throughput_t"] == [0, 632], "Bilateral trade")
    gx = v["galaxy"]
    require(all(a < 0 < b for a, b in gx["other_use_t"].values()) and
            not gx["stock_scope_explicit"], "Aggregate ledger")
    return v


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sources", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--publish", action="store_true")
    args = p.parse_args()
    if not args.sources:
        require(not args.out and not args.publish, "Source files required")
        validate(read(OUT))
        print("Portable receipt only. Original files not read.")
        return
    require(args.out, "Use a clean output directory")
    proof = validate(run(args.sources, args.out))
    if OUT.exists():
        require(proof == validate(read(OUT)), "Public and local summaries differ")
    elif args.publish:
        write_json(OUT, proof)
    print("Matched 15 source documents, 34 page checks and four firm-level tests.")


if __name__ == "__main__":
    main()
