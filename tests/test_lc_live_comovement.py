"""Portable algebra tests and an authorized scalar audit of #431."""
import argparse
from copy import deepcopy
from datetime import date, timedelta
from itertools import combinations
from math import fsum, log, sqrt
from pathlib import Path
import unittest

import numpy as np

from scripts.lc_evidence import live_comovement as m
from scripts.lc_evidence.record import mapped, months, read, require, rows


class TestAccounting(unittest.TestCase):
    def test_common_scale(self):
        q = np.arange(1., 13.)
        pieces = np.column_stack((q*2.+1., -q*.25, -q*.75-1.))
        result, layers = m.scores(pieces, q, (-q)[:, None], q < 7)
        np.testing.assert_allclose(result[1], [-1., -2., .25, .75])
        np.testing.assert_allclose(layers.sum(0), result)
        self.assertLess(layers[2, 1, 0], -.5)
        with self.assertRaises(AssertionError):
            m.scores(pieces, q+1., (-q)[:, None])
        with self.assertRaises(ValueError):
            m.scores(pieces, q, np.ones((12, 1)))

    def test_no_reconnection(self):
        flags = np.array([True, True, False, True, False, False, True])
        cuts = {(k, i): z.tolist() for k, i, z in m.cuts(flags)}
        self.assertEqual(cuts["change", 1], [0, 3, 6])
        self.assertEqual(cuts["level", 1], [3, 6])
        self.assertEqual(cuts["level", 2], [0, 3, 6])
        self.assertNotIn(("level", 5), cuts)

    def test_certificate(self):
        r = m.validate(read(m.OUT))
        for key in ("monthly", "daily", "pool"):
            wrong = deepcopy(r)
            values = wrong["samples"]["early"][key]
            if key == "pool":
                values = values[1]
            values[1][2] -= .01
            with self.assertRaises(ValueError):
                m.validate(wrong)
        r["samples"]["initial"]["dated"] = []
        with self.assertRaises(ValueError):
            m.validate(r)


def tape(study, version):
    """Read original release checks, primary routes and raw bars instead of strip.csv."""
    from tests import test_lc_live_announced as prior
    from scripts.lc_evidence import live_curve_data as source
    news = prior.issues(study, version)
    run = study/"真实校准_20261225"
    calendar, _, bars, _ = source.src.market(run)
    archive = mapped(rows(run/("市场"+version)/"monthly.csv",
                          read(source.wind.PRIMARY)["local_sha256"]["monthly.csv"]), "month")
    alt = mapped(rows(run/"216时点C/same_date.csv",
                      read(source.wind.OUT)["local_sha256"]["same_date.csv"]), "day")
    processes = mapped(rows(run/("工艺"+version)/"routes.csv",
                            read(m.CERT["emp_routes"])["local_sha256"]["routes.csv"]), "month")
    periods = months("2024-07", "2026-06")
    require([s["target"] for s in news] == periods, "Uniform bulletin history")
    levels, values = [], []
    for t, n in zip(periods, news, strict=True):
        d = sorted(j for j in calendar if j[:7] == t)[9]
        q = fsum(float(processes[t][k+"_t"]) for k in ("sc", "mica", "salt"))
        u = archive[t]
        require(u["day"] == d and float(u["q"]) == q and float(alt[d]["smm"]) == float(u["spot"]),
                "Independent quantities and date")
        day = date.fromisoformat(t+"-01")
        after = (day+timedelta(days=32)).replace(day=1)
        contract = "LC"+after.strftime("%y%m")
        require(contract == u["contract"], "Next delivery contract")
        levels.append(dict(month=t, day=d, length=(after-day).days, quantity=q,
                           output=float(n["reported"]), plan=float(n["planned"]),
                           stock=float(u["mysteel"]), cpi=float(u["cpi"]), spot=float(u["spot"]),
                           wind=float(alt[d]["wind"]), contract=contract))
    for previous, current, prev, issue in zip(levels[:-1], levels[1:], news[:-1], news[1:], strict=True):
        stamp, t, code = current["day"], current["month"], current["contract"]
        prior_bar = bars[code][previous["day"]]
        now = bars[code][stamp]
        def growth(k):
            return current[k]/previous[k]
        def future(k):
            return float(now[k])/float(prior_bar[k])
        def flagged(bar):
            return not float(bar["l"]) <= float(bar["s"]) <= float(bar["h"])
        early = issue["forecast"][:10] < stamp
        before = t <= "2025-09"
        require(issue["forecast"] == prev["release"] and float(issue["prior"]) == previous["output"],
                "Same bulletin")
        row = dict(month=t, previous=previous["month"], day=stamp, forecast=issue["forecast"],
                   release=issue["release"], contract=code, calendar=log(growth("length")),
                   before_month=int(issue["forecast"][:7] < t), later=int(issue["release"][:10] > stamp),
                   warning=int(bool(issue["flags"])), previous_warning=int(bool(prev["flags"])),
                   range_warning=int(flagged(prior_bar) or flagged(now)), early=int(early),
                   initial=int(early and before), extension=int(early and not before),
                   clean=int(early and not issue["flags"]), plan=log(current["plan"]/previous["output"]),
                   execution=log(current["output"]/current["plan"]),
                   scope=log(growth("quantity")/growth("output")), quantity=log(growth("quantity")),
                   inventory=log(growth("stock")))
        for price in ("spot", "wind"):
            row[price] = log(growth(price)/growth("cpi"))
            for text, k in (("close", "c"), ("settle", "s")):
                row["contract_"+text] = log(future(k)/growth("cpi"))
                row[price+"_"+text] = log(float(now[k])/current[price])
        values.append(row)
    return values


def pairwise(data, daily=False):
    """Pairwise-difference covariance, with no sample demeaning or matrix product."""
    pairs = list(combinations(range(len(data)), 2))
    def raw(r, key):
        correction = r["calendar"] if daily and key in ("plan", "quantity") else 0.
        return r[key]-correction
    def differences(k):
        return [raw(data[i], k)-raw(data[j], k) for i, j in pairs]
    def cross(a, b):
        return fsum(i*j for i, j in zip(a, b, strict=True))
    x = [differences(k) for k in ("quantity", "plan", "execution", "scope")]
    result, norms = [], []
    for name in m.FIELDS:
        y = differences(name)
        norm = sqrt(cross(x[0], x[0])*cross(y, y))
        result.append([cross(z, y)/norm for z in x])
        norms.append(norm/len(data))
    return np.array(result), np.array(norms)[:, None]


def local(study, version, dest):
    raw = tape(study, version)
    ref = read(dest/"audit.json")
    require(ref == read(m.OUT), "Expected certified aggregates")
    def table(k):
        return rows(dest/k, ref["local_sha256"][k])
    for r, g in zip(table("changes.csv"), raw, strict=True):
        require(set(r) == set(g), "Local fields")
        for key, x in g.items():
            require(x == r[key] if isinstance(x, str) else abs(x-float(r[key])) < 1.e-11,
                    "Mismatch "+key)
    omit = {(r["group"], r["omit"], r["month"], r["measure"]): r for r in table("omit.csv")}
    def agree(value, reported):
        np.testing.assert_allclose(value, reported, rtol=0., atol=.500001*10**(-m.P["precision"]))
    for label, info in ref["samples"].items():
        selected = [x for x in raw if x[label]]
        require(len(selected) == info["n"], "Comparison months")
        for k in ("before_month", "later", "warning", "previous_warning", "range_warning"):
            require(sum(r[k] for r in selected) == info[k], "Warnings and dates")
        scores, norms = pairwise(selected)
        agree(scores, info["monthly"])
        agree(pairwise(selected, True)[0], info["daily"])
        if label == "early":
            parts = []
            for stage in ("initial", "extension"):
                y, n = pairwise([r for r in raw if r[stage]])
                parts.append(y*n/norms)
            agree([*parts, scores-parts[0]-parts[1]], info["pool"])
        for mode in ("change", "level"):
            keys = ["month"] if mode == "change" else ["month", "previous"]
            dates = sorted({r[k] for r in selected for k in keys})
            trial = []
            for d in dates:
                sub = [r for r in selected if all(r[k] != d for k in keys)]
                test = pairwise(sub)[0]
                trial.append(test)
                for name, values in zip(m.FIELDS, test, strict=True):
                    record = omit.pop((label, mode, d, name))
                    require(len(sub) == int(record["n"]), "Retained transitions")
                    np.testing.assert_allclose([float(record[k]) for k in m.KEYS],
                                               values, rtol=0., atol=1.e-10)
            a = np.stack(trial)
            require(info[mode]["count"] == len(a), "All omissions")
            agree(a.min(0), info[mode]["lo"])
            agree(a.max(0), info[mode]["hi"])
            agree((a < 0).sum(0), info[mode]["negative"])
    require(not omit, "No unknown entries")
    print("Independent audit", version, len(raw), ref["omissions"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--study", type=Path, required=True)
    p.add_argument("--version", choices=["A", "B"], required=True)
    p.add_argument("--dest", type=Path, required=True)
    local(**vars(p.parse_args()))
