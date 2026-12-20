"""February 2024: test the short-life stock constraint across two survey clocks."""
import argparse
from datetime import date
from pathlib import Path

from . import stock_partition as partition, weekly_link as weekly
from .record import (VERIFY, check_hashes, close, fingerprints, finish, intake, private_directory,
                     read, require, rows, write_json)

OUT = VERIFY / "lc_evidence_stock_calendar_guard_20261220.json"
FILES = list(dict.fromkeys([*partition.FILES, partition.OUT, *weekly.FILES, weekly.OUT,
                            Path(__file__).resolve()]))
START = ("2024-01-25", "2024-02-01")
END = "2024-02-29"
MISSING = "2024-02-15"
DATES = (*START, "2024-02-08", "2024-02-22", END)
A = .99


def dates_check():
    regular = date.fromisoformat(END)
    days = [(regular - date.fromisoformat(t)).days for t in START]
    require(days == [35, 28], "Stock endpoints")
    return dict(opening_exclusive=list(START), ending_inclusive=END, days=days,
                change_vs_month=[d-regular.day for d in days], missing=MISSING)


def condition(required, week, peak, residual, jan, cap):
    """All volumes are in one common unit; residual is missing week + Feb 1, not an estimate."""
    require(min(week, peak, residual, jan, cap) > 0 and week <= peak, "Calendar scales")
    gap = required - A*cap*jan
    x = max(0., gap)
    # Prior: complement of Feb 1 in the Feb 1 week can supplement calendar February.
    # Nearest: subtract Feb 1 from calendar February. Weekly and monthly additivity
    # would imply D + W_missing = residual. Missing week never filled in.
    prior_upper = min(residual, week, week-gap)
    nearest_upper = min(residual, week, -gap)
    return dict(extra_required=x, extra_over_week=x/week, free_floor_prior=max(0.,required-week)/(A*jan),
                free_floor_nearest=max(0.,required)/(A*jan), prior_shortfall=max(0.,gap-week),
                nearest_shortfall=max(0.,gap), prior_day_upper=prior_upper if prior_upper >= 0 else None,
                nearest_day_upper=nearest_upper if nearest_upper >= 0 else None,
                prior_missing_required=max(0.,residual-week+gap),
                nearest_missing_required=max(0.,residual+gap),
                prior_missing_over_peak=max(0.,residual-week+gap)/peak,
                nearest_missing_over_peak=max(0.,residual+gap)/peak,
                prior_not_ruled_out=prior_upper>=0, nearest_not_ruled_out=nearest_upper>=0)


def summarize(cap, z):
    # Scale private outputs by calendar January production before signing public ratios.
    result = []
    for multiple in (1, 2):
        x = condition(*z, 1., cap*multiple)
        result.append(dict(multiple=multiple, **x))
    return result


def validate(v):
    check_hashes(v, FILES)
    ref = partition.validate(read(partition.OUT))
    weekly.validate(read(weekly.OUT))
    require(v["calendar"] == dates_check() and v["constraints"] == [1,1,A]
            and v["calendar_holiday_count_in_missing_window"] == 6, "Design")
    close(v["cap"], ref["cap"])
    z = v["jan_output_units"]
    for k in ("prior","nearest"):
        [row] = [r for r in ref["exception"] if r["a"] == A and r["date"] == k]
        require(row["survey"] == END and row["previous"] == START[int(k=="nearest")], "Survey alignment")
        close(row["lower"]*A, z[0])
    require(v["cases"] == summarize(v["cap"], z), "Recompute dimensionless scenarios")
    one, two = v["cases"]
    require(not one["prior_not_ruled_out"] and two["prior_not_ruled_out"]
            and two["prior_missing_over_peak"] > 1 and not two["nearest_not_ruled_out"],
            "Conditional conclusions")
    return v


def run(base, out):
    ref = partition.validate(read(partition.OUT))
    home = base/"第一阶段_产业依据与方程检验/研究复核"
    raw = weekly.src.seasonal(intake(home,"weekly_production.csv"),weekly.src.QKEYS)
    weeks = {d.isoformat():t["total_t"] for d,t in raw.items() if START[0] <= d.isoformat() <= END}
    require(tuple(weeks) == DATES and MISSING not in weeks, "Missing-week pattern")
    holiday = weekly.src.exposure(base)
    n = sum("2024-02-09" <= k.isoformat() <= MISSING for k in holiday)
    monthly,_,q,*_ = partition.mix.public_inputs(base)
    idx = monthly.index("2024-02")
    require(monthly[idx-1] == "2024-01", "January denominator")
    jan, feb = map(float, q[idx-1:idx+1])
    reg = {x["date"]:float(x["smelter_t"]) for x in intake(home,"lc_inventory.csv")}
    r = partition.mix.risk.validate(read(partition.mix.risk.OUT))
    paths = rows(base/"机制复核_20261220/高阶独立路径/dynamic.csv", r["local_sha256"]["dynamic.csv"])
    ratios = [float(x["I"])/float(x["q"]) for x in paths if x["form"]=="R7"]
    require(len(ratios) == 8*69, "Frozen reference")
    cap = max(ratios)
    close(cap, ref["cap"])
    require(min(reg[d] for d in START) >= 2*cap*jan, "Opening stock enough to allow cap")
    residual = feb-sum(weeks[d] for d in DATES[2:])
    quantities = [reg[END]-feb, weeks[START[1]], max(weeks.values()), residual]
    scaled = [x/jan for x in quantities]
    v = validate(dict(sha256_lf=fingerprints(FILES), calendar=dates_check(), constraints=[1,1,A],
                      cap=cap, calendar_holiday_count_in_missing_window=n,
                      jan_output_units=scaled,
                      fields=["Feb inventory minus Feb output", "week ending Feb 1",
                              "max observed week Jan 25 to Feb 29", "Feb output minus three observed weeks"],
                      cases=summarize(cap,scaled)))
    table = []
    for result in v["cases"]:
        m = result["multiple"]
        actual = condition(*quantities, jan, cap*m)
        for k,x in actual.items():
            if x is None or isinstance(x,bool):
                require(x == result[k], "Calendar result")
            elif "over_" in k or k.startswith("free_floor"):
                close(result[k], x)
            else:
                close(result[k]*jan, x, 1e-7)
        table.append(dict(multiple=m, january_t=jan, february_t=feb, stock_end_t=reg[END],
                          reference_stock_t=cap*m*jan, week_t=weeks[START[1]], **actual))
    return finish(private_directory(out), v, {"calendar.csv":table})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--base", type=Path)
    cli.add_argument("--out", type=Path)
    cli.add_argument("--publish", action="store_true")
    options = cli.parse_args()
    require(bool(options.base) == bool(options.out) and (not options.publish or options.base), "Both paths")
    record = run(options.base,options.out) if options.base else validate(read(OUT))
    if options.publish:
        write_json(OUT,record)
    print(record["cases"])
