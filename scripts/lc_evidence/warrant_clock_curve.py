"""Post-audit tests of maturity specificity, calendar persistence and fixed-warehouse subsamples."""
from pathlib import Path

import numpy as np

from . import warrant_clock_math as m
from .record import VERIFY, close, require

PLAN = VERIFY/"lc_evidence_warrant_clock_curve_20261223.json"
FILES = [PLAN, Path(__file__).resolve()]
SUBSETS = {"all": (0, "w1"), "detailed": (8, "w1"), "fixed": (8, "fixed1")}


def indices(n, lag, width):
    """Changes indexed by t touch t and t-lag only. No reindexing after removal."""
    t = np.arange(lag, n)
    out = []
    for start in range(n-width+1):
        end = start+width
        out.append(((t < start) | (t >= end)) & ((t-lag < start) | (t-lag >= end)))
    return out


def periods(x, y, lag):
    n = len(x)
    if lag:
        x, y = x[lag:]-x[:-lag], y[lag:]-y[:-lag]
    require(len(x) == len(y) and np.isfinite(x+y).all(), "Clock cohort")
    return dict(n=len(x), raw=m.corr(x, y),
                cuts={str(w): m.bounds([m.corr(x[mask], y[mask]) for mask in indices(n, lag, w)])
                      for w in [1, 3]})


def change(x, y):
    return dict(level=periods(x, y, 0), monthly=periods(x, y, 1), four=periods(x, y, 4),
                detrended=m.partial(x, y, np.arange(len(x))), within_tape=m.corr(x[:-2], y[:-2]))


def term(x, left, right):
    den = m.norm(x, left)
    terms = [float(m.center(x)@m.center(y)/den) for y in (left, right, left-right)]
    close(terms[0], terms[1]+terms[2], 1.e-11)
    return terms


def warehouse(total, fixed, quote):
    den = m.norm(total, quote)
    terms = [float(m.center(x)@m.center(quote)/den) for x in (total, fixed, total-fixed)]
    close(terms[0], terms[1]+terms[2], 1.e-11)
    return terms


def audit(z, sessions, spans):
    require(np.all(z["gap2"] == z["gap2"][:, :1]), "Time-invariant calendar gaps")
    q = (z["f1"]-z["f2"])*30/z["gap"]
    v = (z["f2"]-z["f3"])*30/z["gap2"]
    series = {"near": q, "further": v, "curvature": q-v}
    cohorts = {}
    for name, (k, stock) in SUBSETS.items():
        x = z[stock][k:, :]
        levels = {}
        movements = {}
        for i in sessions:
            levels[str(i+1)] = dict(association={tag: change(x[:, i], y[k:, i])
                                                   for tag, y in series.items()},
                                    split=term(x[:, i], q[k:, i], v[k:, i]))
        for i, j in spans:
            movements[m.span_name(i, j)] = {
                tag: dict(start=m.corr(x[:, i], y[k:, j]-y[k:, i]),
                          overlap=periods(x[:, j]-x[:, i], y[k:, j]-y[k:, i], 0))
                for tag, y in series.items()}
        cohorts[name] = dict(levels=levels, movements=movements)
    pieces = {str(i+1): {tag: warehouse(z["w1"][8:, i], z["fixed1"][8:, i], y[8:, i])
                        for tag, y in series.items()} for i in sessions}
    return dict(cohorts=cohorts, warehouse_split=pieces)


def validate(record, earlier):
    require(list(record["cohorts"]) == list(SUBSETS), "Curve support")
    for name, data in record["cohorts"].items():
        source = earlier[name]["primary"]
        n = source["n"]
        for day, v in data["levels"].items():
            x, y, z = v["split"]
            close(y+z, x, 1.e-11)
            close(x, source["levels"][day]["curve30"], 1.e-11)
            close(x, v["association"]["near"]["level"]["raw"], 1.e-11)
            for tag, calc in v["association"].items():
                for key, lag in [("level", 0), ("monthly", 1), ("four", 4)]:
                    require(calc[key]["n"] == n-lag, "Lagged pairs")
                    for length, status in calc[key]["cuts"].items():
                        require(status["cases"] == n-int(length)+1 and
                                status["available"] <= status["cases"], "Touched pairs")
                if name == "detailed":
                    a, b, c = record["warehouse_split"][day][tag]
                    close(a, b+c, 1.e-11)
                    close(a, calc["level"]["raw"], 1.e-11)
        for key, v in data["movements"].items():
            close(v["near"]["start"], source["movements"][key]["curve30"], 1.e-11)
