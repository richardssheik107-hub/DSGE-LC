"""Portable timing and receipt tests plus independent local path reconstruction."""
import unittest
from datetime import date, timedelta
from pathlib import Path
from statistics import mean

import numpy as np

from scripts.lc_evidence import settle_test as st
from scripts.lc_evidence.record import close, digest, doc, measurement, read, require, rows


def verify_private(home, out):
    """Independent one-pass replay from the frozen daily tapes, not the saved date panel."""
    home, out = Path(home), Path(out)
    audit = st.verify()
    require(read(out / "audit.json") == audit, "Receipt")
    for name, sha in audit["local_sha256"].items():
        require(digest(out / name) == sha, "Private output mismatch")
    daily = rows(home / "补采_期货/数据表/market.csv", read(doc("gfex_extra"))["local_sha256"]["market.csv"])
    prices = {r["date"]: float(r["P"]) for r in measurement(home, "daily_local.csv", "计算结果") if r["P"]}
    bars = {(r["contract"], r["trade_date"]): r for r in daily}
    sessions = sorted({day for _, day in bars})
    predictions = rows(out / "predictions.csv")
    ref = {}
    for plan in ("10th", "30d"):
        for m in st.MONTHS:
            code = "LC" + m[2:].replace("-", "")
            end = [d for d in sessions if d.startswith(m)][9]
            prev = (date.fromisoformat(m + "-01") - timedelta(days=1)).isoformat()[:7]
            days = [d for d in sessions if d.startswith(prev)]
            if plan == "10th":
                origin = days[9]
            else:
                closest, origin = min((abs((date.fromisoformat(end) - date.fromisoformat(d)).days - 30), d)
                                      for d in days)
                if closest > 3:
                    require(code == "LC2403", "Different gap")
                    continue
            window = [prices[d] for d in sessions if d <= end][-5:]
            bar = bars[code, origin]
            ref[plan, m] = dict(day=origin, code=code, end=end, spot=prices[origin], expiry=prices[end],
                                last5=mean(window), close=float(bar["close_price"]),
                                settle=float(bar["settlement_price"]))
    require(len(ref) == 41 and len(predictions) == 308, "Private test size")
    results = {}
    for p in predictions:
        q, month, method, target, rule = [p[k] for k in ("quote", "month", "price", "target", "rule")]
        row = ref[q, month]
        require((p["contract"], p["day"], p["end"]) == (row["code"], row["day"], row["end"]), "Quote")
        for k in ("spot", "actual"):
            close(float(p[k]), row["spot" if k == "spot" else target])
        if rule == "direct":
            baseline, enhanced = row["spot"], row[method]
            require(not p["training"] and not p["latest"], "Unexpected input")
        else:
            prior = {m: x for (t, m), x in ref.items() if t == q and x["end"] < p["day"]}
            require(list(prior) == p["training"].split("|") and max(x["end"] for x in prior.values()) == p["latest"],
                    "Availability")
            z = np.array([x[method] - x["spot"] for x in prior.values()])
            y = np.array([x[target] - x["spot"] for x in prior.values()])
            baseline = row["spot"] + y.mean()
            if rule == "drift":
                enhanced = row[method] + (y - z).mean()
            else:
                coef = np.linalg.lstsq(np.column_stack([np.ones_like(z), z]), y, rcond=None)[0]
                enhanced = row["spot"] + np.array([1., row[method] - row["spot"]]) @ coef
                close(float(p["slope"]), coef[1])
        close(float(p["base"]), baseline)
        close(float(p["added"]), enhanced)
        gain = abs(baseline - row[target]) - abs(enhanced - row[target])
        close(float(p["gain"]), gain)
        ident = q, method, target, rule, month
        require(ident not in results, "Duplicate score")
        results[ident] = np.array([baseline, enhanced]) - row[target]
    metrics = rows(out / "scores.csv") + rows(out / "omit_one.csv")
    for score in metrics:
        key = tuple(score[k] for k in ("quote", "price", "target", "rule"))
        group = score.get("sample", "holdout")
        panel = []
        for label, err in results.items():
            m = label[-1]
            if label[:-1] != key or m == score.get("omit"):
                continue
            if group == "development" and m >= "2025-01":
                continue
            if group == "common_delivery" and m == "2024-03":
                continue
            if group in ("holdout", "even", "odd") and m < "2025-01":
                continue
            if group in ("even", "odd") and int(m[-2:]) % 2 != int(group == "odd"):
                continue
            panel.append(err)
        X = np.array(panel)
        require(len(panel) == int(score["n"]), "Scoring count")
        for j, arm in enumerate(("base", "added")):
            close(float(score[arm + "_mae"]), np.abs(X[:, j]).mean())
            close(float(score[arm + "_rmse"]), np.sqrt((X[:, j] ** 2).mean()))
            close(float(score[arm + "_bias"]), X[:, j].mean())
        close(float(score["mae_gain"]), (abs(X[:, 0]) - abs(X[:, 1])).mean())
    return len(results), len(metrics)


class SettlementTest(unittest.TestCase):
    def test_portable(self):
        record = st.verify()
        self.assertEqual(record["rows"], {"dates.csv": 41, "predictions.csv": 308, "scores.csv": 64,
                                          "omit_one.csv": 72})
        main = record["results"]["primary"]
        self.assertEqual((main["touching"], main["overlap"]), (8, 0))
        self.assertEqual((main["wins"], main["losses"]), (4, 5))
        self.assertEqual(record["results"]["omit_one"]["nonpositive_after_omitting"],
                         ["2025-06", "2025-08"])
        self.assertFalse(record["results"]["robust_direct"])

    def test_training_cutoff(self):
        # An extreme target on the very day of the new origin must not enter training.
        points = []
        for i, m in enumerate(st.MONTHS[:13]):
            prev = (date.fromisoformat(m + "-01") - timedelta(days=1)).isoformat()[:7]
            points.append(dict(month=m, contract="test", quote="10th", day=prev + "-10",
                               cutoff=prev + "-11", end=m + "-10", start5=m + "-04", days=30, sessions=20,
                               expiry=100 + 2 * i, spot=100, close=100 + i))
        points[-2]["expiry"] = 1e6
        [s] = st.forecasts(points, "close", "expiry", "slope")
        self.assertEqual(s["n_train"], 11)
        self.assertEqual(s["latest"], "2024-11-10")
        self.assertAlmostEqual(s["added"], 124)
        points[-1]["expiry"] = 2e6
        [z] = st.forecasts(points, "close", "expiry", "slope")
        self.assertEqual((s["added"], s["base"]), (z["added"], z["base"]))
        points[-1]["start5"] = points[-1]["cutoff"]
        with self.assertRaises(ValueError):
            st.forecasts(points, "close", "expiry", "slope")

    def test_origin_rules(self):
        self.assertEqual(st.predict(100, 5, "direct", []), (100, 105, 1.0))
        past = [(4, 1)] * 9
        self.assertEqual(st.predict(100, 5, "drift", past), (101, 102, 1.0))
        with self.assertRaises(ValueError):
            st.predict(100, 5, "slope", past)
        with self.assertRaises(ValueError):
            st.predict(100, 5, "drift", past[:7])
        self.assertEqual(st.sign(0.), 0)
        self.assertEqual(st.sign(-1.), -1)
