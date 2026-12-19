"""Reconcile privately saved flows and derive the binding window without an LP."""

import csv
from itertools import groupby
from math import ceil
from pathlib import Path

from scripts.lc_evidence import feed_window as fw
from scripts.lc_evidence.record import audit, close, digest, intake, mapped, months, read, require, rows


def certificate(base, report):
    """A direct interval proof, independent of both LPs and their witnesses."""
    home = base / "第一阶段_产业依据与方程检验/研究复核"
    product = {r["date"][:7]: r for r in intake(home, "cathodes.csv")}
    context = mapped(intake(home, "monthly_context.csv"), "month")
    ratio = read(audit("usage"))["direct_LC_ranges"]
    calendar = months("2023-07", "2025-08")
    domestic = [float(context[t]["lc_output_t"]) for t in calendar]
    stocks = [float(context[t]["stock_t"]) for t in ["2023-06", *calendar]]
    for case in ["low", "lopal_low"]:
        use = []
        for t in calendar:
            p = product[t]
            lfp = 5753.3 / 23000 if case == "lopal_low" and "2024-01" <= t <= "2024-06" else ratio["LFP"][0]
            use.append(lfp * float(p["lfp_t"]) + ratio["LMO"][0] * float(p["lmo_t"])
                       + ratio["LCO"][0] * float(p["lco_t"])
                       + ratio["ordinary"][0] * (float(p["ncm333_t"]) + float(p["ncm523_t"])))
        ref = report["calculations"]["reference"][case]
        # A fixed positive inventory fraction cannot improve supply in these windows.
        for i in (0, calendar.index("2024-02"), calendar.index("2024-08")):
            require(stocks[i] - stocks[-1] - .01 * sum(stocks[i:-1]) < 0, "Stock contribution")
        close((sum(use) - sum(domestic)) / use[0], ref["opening_first_ratio"])
        i = calendar.index("2024-02")
        before_march = (sum(use[i+1:]) - sum(domestic[i:])) / use[i+1]
        close(before_march, ref["second_fraction"])
        require(ceil(29 + 31 * before_march) == ref["uniform_days"], "Leap-year day restriction")
        j = calendar.index("2024-08")
        require(sum(use[j+1:]) > sum(domestic[j:]) and ref["earliest_days"] == 32,
                "Some September product must draw on July or earlier")


def check_paths(directory, unrestricted):
    openings = mapped(rows(directory / "work_in_progress.csv"), "pair")
    requirements = {(r["intensity"], r["month"]): float(r["total_t"])
                    for r in rows(directory / "input_requirements.csv")}
    records = {}
    if unrestricted:
        name = "unrestricted_schedule.csv"
        for r in rows(directory / "unrestricted_supply.csv"):
            records[r["pair"], "free_" + r["timing"]] = r
            if r["spread"]:
                records[r["pair"], "spread_" + r["timing"]] = r
    else:
        name = "inventory_schedule.csv"
        for r in rows(directory / "scenarios.csv"):
            records[r["pair"], r["timing"] + "_" + r["trade"]] = r
        for key, info in openings.items():
            if info["two_month_feasible"] == "True":
                records[key, "min_opening"] = records[key, "min_second"] = info
    calendar = months("2023-07", "2025-08")
    ngroups = 0
    with (directory / name).open(encoding="utf-8-sig", newline="") as file:
        data = csv.DictReader(file)
        for key, group in groupby(data, lambda r: (r["pair"], r["setting"])):
            rule = records.pop(key)
            dates = list(group)
            require([r["month"] for r in dates] == calendar, "Full calendar in every schedule")
            values = [{k: float(v) for k, v in r.items() if k.endswith("_t")} for r in dates]
            ngroups += 1
            if key[1].startswith("free_"):
                close(sum(v["extra_t"] for v in values), float(rule["extra_t"]), 1e-6)
            for i, v in enumerate(values):
                require(min(v.values()) >= -1e-5, "Nonnegative physical stocks and flows")
                close(v["load_t"], requirements[rule["intensity"], dates[i]["month"]])
                close(v["load_t"], v["current_t"] + v["advance_one_t"] + v["advance_two_t"], 1e-6)
                next_feed = values[i+1]["advance_one_t"] if i+1 < len(values) else 0.
                later_feed = values[i+2]["advance_two_t"] if i+2 < len(values) else 0.
                close(v["feed_t"], v["current_t"] + next_feed + later_feed, 1e-6)
                close(v["wip_start_t"] + v["feed_t"], v["load_t"] + v["wip_end_t"], 1e-6)
                close(v["lost_t"], (1 - float(rule["survival"])) * v["begin_stock_t"], 1e-6)
                close(v["q_t"] + v["begin_stock_t"] + v["extra_t"],
                      v["end_stock_t"] + v["lost_t"] + v["feed_t"] + v["slack_t"], 1e-6)
                if not key[1].startswith("free_"):
                    close(v["extra_t"], float(rule.get("net_multiplier", 0)) * v["profile_net_t"], 1e-6)
                if i:
                    close(v["begin_stock_t"], values[i-1]["end_stock_t"], 1e-6)
                    close(v["wip_start_t"], values[i-1]["wip_end_t"], 1e-6)
                else:
                    close(v["wip_start_t"], v["advance_one_t"] + values[1]["advance_two_t"], 1e-6)
                if key[1] == "min_second":
                    require(v["advance_two_t"] <= float(rule["second_fraction"]) * v["load_t"] + 1e-6,
                            "Two-month upper limit")
            close(values[-1]["wip_end_t"], 0., 1e-6)
            if key[1] == "min_opening":
                close(values[0]["wip_start_t"], float(rule["opening_t"]), 1e-6)
    require(not records, "Missing schedules")
    return ngroups


def verify_local(base, directory):
    report = read(fw.REPORT)
    fw.verify(report)
    require(read(directory / "audit.json") == report, "Review record differs")
    for name, fingerprint in report["local_sha256"].items():
        require(digest(directory / name) == fingerprint, "File changed: " + name)
    certificate(base, report)
    return [check_paths(directory, choice) for choice in (False, True)]


if __name__ == "__main__":
    import argparse

    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--base", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    print("Verified interval inequalities and schedule counts", verify_local(args.base, args.out))
