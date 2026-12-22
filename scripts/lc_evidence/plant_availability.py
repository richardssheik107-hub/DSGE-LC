"""Physical commissioning, outage and contract evidence independent of survey inversion."""
import argparse
from calendar import monthrange
from datetime import date, timedelta
from itertools import product
from pathlib import Path

from . import plant_availability_sources as sources, summer_routes as summer
from .record import (VERIFY, check_hashes, close, fingerprints, finish, mapped, months,
                     private_directory, read, require, write_json)

OUT = VERIFY / "lc_evidence_plant_availability_20261223.json"
FILES = [Path(__file__).resolve(), Path(sources.__file__), Path(summer.__file__),
         Path(summer.cost.__file__), summer.OUT]
MONTHS = months("2023-01", "2025-09")
QUALIFIED = date(2025, 7, 31)
RATED = date(2025, 10, 26)
PLAN = dict(months=[MONTHS[0], MONTHS[-1]], first_qualified=QUALIFIED.isoformat(),
            rated=RATED.isoformat(), full_stop_month="2024-07", stop_day=None,
            route_t=5, route_pp=0.5, corporate_t=50, corporate_stress_t=100,
            annual_design_t=dict(dea_carbonate=15000, jh_second_site=20000),
            rate_denominator=365, design_is_daily_cap=False, no_restart_is_conditional=True,
            other_production_constant_per_calendar_day_is_counterfactual=True,
            link_to_survey_is_conditional=True, causal=False, no_estimation=True)


def days(month):
    return monthrange(*map(int, month.split("-")))[1]


def availability(month):
    """Dated independently of survey Q, U. Never impute the actual operating load."""
    first = date.fromisoformat(month + "-01")
    n = days(month)
    after = first + timedelta(days=n)
    qualified = max(0, (after - max(first, QUALIFIED)).days)
    rated = max(0, (after - max(first, RATED)).days)
    return dict(month=month, days=n, dea_days_from_qualified=qualified,
                dea_qualified_pre_rated_days=qualified - rated, dea_days_from_rated=rated,
                jh_full_stop_event_month=int(month == PLAN["full_stop_month"]),
                jh_off_days_min_if_no_restart=n if month > PLAN["full_stop_month"] else 0,
                jh_off_days_max_if_no_restart=n if month >= PLAN["full_stop_month"] else 0)


def ledger(year, offset, tolerance=50):
    """Net other uses = opening + production - external sales/settlements - closing."""
    opening = sources.LEDGER[year - 1][offset + 2]
    sales, output, closing = sources.LEDGER[year][offset:offset + 3]
    residual = opening + output - sales
    if closing is None:
        return dict(closing_missing=True, stock_plus_other_uses_t=[
            residual - 3 * tolerance, residual + 3 * tolerance])
    residual -= closing
    return dict(closing_missing=False, residual_t=residual,
                net_other_uses_t=[residual - 4 * tolerance, residual + 4 * tolerance])


def corporate():
    # 2025 H1 and cumulative Jan-Sep extraction are separately rounded to 0.01 万吨.
    h1, ytd = 346600, 635500
    q3 = ytd - h1
    close(14000 + 34500, sources.LEDGER[2024][4])
    # Unit checks on fee settlement and loss. Principal in judgments is not a cash receipt.
    close(1089.05 + 5400.16, 6489.21)
    close(18642.11 - 1089.05, 17553.06)
    close(17553.06 - 5400.16, 12152.90)
    require(abs(175530568.26 - 121528959.73 - 54001600) <= 50, "Reporting precision")
    gap = round(121528959.73 - (118559008.93 + 2969710.8), 2)
    return dict(ledgers={label: {str(year): ledger(year, offset, tol) for year in [2024, 2025]}
                         for label, offset, tol in [("salt", 0, 50), ("concentrate", 3, 50),
                                                    ("salt_wide", 0, 100),
                                                    ("concentrate_wide", 3, 100)]},
                third_party_share_of_2024_concentrate=34500 / 48500,
                extraction_per_calendar_day_to_4200={
                    "H1": [(h1 + e) / 181 / 4200 for e in [-50, 50]],
                    "Q3": [(q3 + e) / 92 / 4200 for e in [-100, 100]]},
                designed_days_at_4200=1050000 / 4200,
                q3_raw_extracted_t=q3, q3_raw_sold_t=98200-76600,
                q3_concentrate_sold_t=83700-48600,
                loss_minus_judged_principal_yuan=gap, receipt_date_known=False)


def seasonal(panel, route, year, start, end):
    """Compare daily rates and printed utilization for the same calendar contrasts."""
    a, b = f"{year}-{start:02d}", f"{year}-{end:02d}"
    q, u = route + "_t", route + "_pct"
    x, y = int(panel[a][q]), int(panel[b][q])
    du = int(panel[b][u]) - int(panel[a][u])
    return dict(daily_change=[(y - e) * days(a) / ((x + e) * days(b)) - 1 for e in (5, -5)],
                utilization_change_pp=[du - 1, du + 1])


def stop(june, july, august):
    """Unknown shutdown day. Test a constant daily step only, never infer an event date."""
    required, active = [], []
    for a, b, c in product((-5, 5), repeat=3):
        pre, partial, off = (june + a) / 30, (july + b) / 31, (august + c) / 31
        require(pre > partial > off > 0, "Constant step ordering")
        required.append((pre - off) * 365 / PLAN["annual_design_t"]["jh_second_site"])
        active.append(31 * (partial - off) / (pre - off))
    return dict(required_daily_loss_to_site2_design=[min(required), max(required)],
                equivalent_july_active_days=[min(active), max(active)],
                max_share_if_design_daily_ceiling=1 / min(required))


def commissioning(june, july, august, september):
    """Upper envelopes if all reported salt covers the trial volumes on a one-to-one basis."""
    lead = july - 5 - (june + 5) * 31 / 30
    single = august - july - 10
    combined = august + september - 10 - (july + 5) * 61 / 31
    require(min(lead, single, combined) > 0, "Positive excess required")
    annual = sources.LEDGER[2025][1]
    ceilings = {"h2": annual + 50 - (3199 - .5), "h2_wide": annual + 100 - (3199 - 1),
                "all_year_wide": annual + 100}
    design_rate = PLAN["annual_design_t"]["dea_carbonate"] / 365
    return dict(gap_days=(RATED - QUALIFIED).days,
                potential_days_q3=sum(availability(m)["dea_days_from_qualified"]
                                      for m in MONTHS[-3:]),
                conditional_envelopes={name: dict(company_ceiling_t=cap,
                    share_aug=cap/single, share_aug_sep=cap/combined)
                    for name, cap in ceilings.items()},
                design_scale_july_one_day=design_rate / lead,
                design_scale_aug=design_rate * 31 / single,
                design_scale_aug_sep=design_rate * 61 / combined)


def compute(panel):
    event = dict(mica={str(y): {f"{a}-{b}": seasonal(panel, "mica", y, a, b)
                                 for a, b in [(6, 7), (7, 8), (6, 8), (8, 9)]}
                       for y in range(2023, 2026)},
                 sc={str(y): {f"{a}-{b}": seasonal(panel, "sc", y, a, b)
                               for a, b in [(6, 7), (7, 8), (8, 9)]}
                     for y in range(2023, 2026)})
    return dict(calendar=event,
                jh=stop(*(int(panel["2024-" + m]["mica_t"]) for m in ["06", "07", "08"])),
                dea=commissioning(*(int(panel["2025-" + m]["sc_t"]) for m in ["06", "07", "08", "09"])))


def run(base, out):
    summer.validate(read(summer.OUT))
    root = base / "夜间推进_20261223" / "生产线核对" / "来源"
    manifest = [sources.verify_one(root, s) for s in sources.SOURCES]
    sources.verify_ledger(root)
    records = mapped([r for r in summer.cost.panel(base) if r["sc_t"]], "month")
    require(list(records) == MONTHS, "Survey months")
    private = []
    for m, r in records.items():
        total = sum(int(r[k + "_t"]) for k in ("sc", "mica", "salt", "recycle"))
        require(total - int(r["paired_t"]) == int(m == "2023-03"), "Printed sum gap")
        fields = ["report", "report_date", "sc_t", "sc_pct", "mica_t", "mica_pct"]
        private.append({**availability(m), **{f: r[f] for f in fields}})
    data = dict(sha256_lf=fingerprints(FILES), plan=PLAN, public_sources=len(manifest),
                distinct_bodies=len({s["sha256"] for s in manifest}),
                unmatched=len(sources.UNAVAILABLE), company=corporate(), events=compute(records))
    return finish(private_directory(out), data, {"exposure.csv": private, "sources.csv": manifest})


def validate(v):
    check_hashes(v, FILES)
    keys = {s["key"] for s in sources.SOURCES}
    require(v["plan"] == PLAN and v["company"] == corporate(), "Schedule or firm ledger")
    require(v["public_sources"] == len(keys) == len(sources.SOURCES) == 30 and
            v["distinct_bodies"] == len({s["sha256"] for s in sources.SOURCES}) and
            v["unmatched"] == len(sources.UNAVAILABLE), "Evidence set")
    require(set(v["local_sha256"]) == {"exposure.csv", "sources.csv"} and
            all(len(x) == 64 for x in v["local_sha256"].values()), "Digests")
    event = v["events"]
    require(set(event["calendar"]) == {"sc", "mica"}, "Routes")
    for route, years in event["calendar"].items():
        require(route in ["mica", "sc"] and set(years) == {"2023", "2024", "2025"}, route)
        for table in years.values():
            require(len(table) == (4 if route == "mica" else 3), "All date contrasts")
            for row in table.values():
                lo, hi = row["daily_change"]
                u, w = row["utilization_change_pp"]
                require(-1 < lo <= hi and w - u == 2, "Calendar uncertainty")
    a = event["calendar"]["mica"]["2024"]
    b = event["calendar"]["sc"]["2025"]
    require(a["6-8"]["daily_change"][1] < 0 and a["8-9"]["daily_change"][1] < 0 and
            b["7-8"]["daily_change"][0] > 0 and b["8-9"]["daily_change"][0] > 0,
            "Event signs")
    jh = event["jh"]
    low, high = jh["equivalent_july_active_days"]
    require(8 < low < high < 9 and jh["required_daily_loss_to_site2_design"][0] > 2,
            "Conditional single step")
    close(jh["max_share_if_design_daily_ceiling"], 1/jh["required_daily_loss_to_site2_design"][0])
    dea = event["dea"]
    caps = dea["conditional_envelopes"]
    require(dea["gap_days"] == 87 and dea["potential_days_q3"] == 62
            and caps["h2_wide"]["share_aug"] < 1 < caps["all_year_wide"]["share_aug"]
            and caps["all_year_wide"]["share_aug_sep"] < 1 and 0 < dea["design_scale_july_one_day"] < 0.02, "Conditional production limit")
    for cap in caps.values():
        for period, n in [("aug", 31), ("aug_sep", 61)]:
            scale = dea["design_scale_" + period]
            close(cap["share_" + period] / scale,
                  cap["company_ceiling_t"] * 365 / (n * PLAN["annual_design_t"]["dea_carbonate"]))
    return v


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--publish", action="store_true")
    args = p.parse_args()
    if not args.base:
        require(not args.out and not args.publish, "Need base for a local run")
        validate(read(OUT))
        print("Portable receipt only. Source files and local survey NOT checked.")
        return
    require(args.out is not None, "Choose a fresh private output")
    v = validate(run(args.base, args.out))
    if OUT.exists():
        require(v == validate(read(OUT)), "Local run diverged")
    elif args.publish:
        write_json(OUT, v)
    print(f"Verified {v['public_sources']} public files and {len(MONTHS)} survey months locally.")


if __name__ == "__main__":
    main()
