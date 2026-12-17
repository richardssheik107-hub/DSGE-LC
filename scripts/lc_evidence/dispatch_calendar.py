"""Retrospective coverage comparison. No missing engineering cost is filled."""

from math import log
from statistics import mean
from .dispatch import GRID, OUT, SCALE, summarize, center, dot
from .record import HERE, close, read, require

PLAN = HERE / "dispatch_calendar_scope.json"
CFG = read(PLAN)


def split_cov(x, y, inside):
    """Return the contributions to population covariance, including the between-group term."""
    require(len(x) == len(y) == len(inside) and set(inside) == {True, False}, "Partition")
    n = len(x)
    total = dot(center(x), center(y)) / n
    within = []
    between = 0.
    for g in (True, False):
        a, b = [[v for v, flag in zip(z, inside) if flag == g] for z in (x, y)]
        within.append(dot(center(a), center(b)) / n)
        between += len(a) / n * (mean(a) - mean(x)) * (mean(b) - mean(y))
    close(total, sum(within) + between, 1e-12)
    return dict(total=total, within17=within[0], within_other=within[1], between=between)


def build(calendar, coverage):
    require([s["month"] for s in calendar] == [s["month"] for s in coverage] == GRID, "Calendar mismatch")
    changes, levels = [], []
    for row, month in zip(calendar, coverage, strict=True):
        m = row["month"]
        real = {k: float(month[k]) / float(month["cpi"]) for k in CFG["signals"][:-1]}
        real["spot_less_book"] = (real["full_spot"] - real["full_book"]) / SCALE
        obs = dict(month=m, Q=row["Q"], U=row["U"], per_day=row["per_day"],
                   relative_total=row["Q"] - row["total"] if row["Q"] is not None else None)
        for k, value in real.items():
            obs[k] = None if not levels else (
                value - levels[-1][k] if k == "spot_less_book" else log(value / levels[-1][k]))
        if levels:
            close(obs["full_spot"], row["spot"])
            close(obs["full_ore"], row["ore"])
        levels.append(real)
        changes.append(obs)

    def ok(i, lags):
        return all(changes[i][y] is not None for y in CFG["targets"]) and all(
            i > k and changes[i-k][s] is not None for s in CFG["signals"] for k in lags)

    main = [i for i, r in enumerate(calendar) if r["common"]]
    balanced = [i for i in range(len(changes)) if ok(i, CFG["lags"])]
    require(set(main) < set(balanced), "Primary outside balanced sample")
    groups = dict(primary17=main, outside17=[i for i in balanced if i not in main], balanced=balanced,
                  jan_may=[i for i in balanced if int(GRID[i][-2:]) <= 5],
                  jun_dec=[i for i in balanced if int(GRID[i][-2:]) > 5],
                  single_lag1=[i for i in range(len(changes)) if ok(i, [1])])
    require(list(groups) == CFG["samples"], "Grouping")
    groups.update({"exclude_"+yr: [i for i in balanced if GRID[i][:4] != yr]
                   for yr in sorted({GRID[i][:4] for i in balanced})})
    for i, z in enumerate(changes):
        for g, ids in groups.items():
            z[g] = i in ids
    fits = [dict(group=name, **summarize(changes, ids, k, y, s))
            for name, ids in groups.items() for s in CFG["signals"] for y in CFG["targets"]
            for k in ([1] if name == "single_lag1" else CFG["lags"])]
    split = [dict(signal=s, outcome=y, lag=k, **split_cov(
        [changes[i-k][s] for i in balanced], [changes[i][y] for i in balanced],
        [i in main for i in balanced]))
        for s in ("full_book", "spot_less_book") for y in OUT for k in CFG["lags"]]
    report = dict(exploratory=True, group_sizes={g: len(ids) for g, ids in groups.items()},
                  full_range=[GRID[balanced[0]], GRID[balanced[-1]]],
                  contrasts=[x for x in fits if x["outcome"] in OUT and
                             (x["signal"] == "full_book" or x["lag"] == 1)],
                  covariance=split)
    return report, {"扩窗对照.csv": fits, "扩窗分组.csv": changes, "组内与组间.csv": split}
