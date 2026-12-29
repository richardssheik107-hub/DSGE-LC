from math import log, sqrt
import unittest

from scripts.lc_evidence import dispatch_recipe_prior as audit


def days():
    def leg(code, p):
        return dict(code=code, close=p, settle=p, vol=1, interest=1,
                    active=True, missing=False, in_range=1)
    return [dict(day=f"2020-04-0{i+1}", legs=[leg("LC2005", 1),
                 leg("LC2006", 2**i), leg("LC2007", 4**i)]) for i in range(9)]


def group():
    return [dict(x=i, y={"spot": i+i%2, "common": i+i%2}, month=f"2020-0{i}",
                 decision=f"2020-0{i-1}-14", end=f"2020-0{i}-14",
                 released=f"2020-0{i+1}-10", real=False) for i in range(2, 9)]


class SignalTest(unittest.TestCase):
    def test_mean_before_square(self):
        for edition in ("A", "B"):
            v, bad = audit.signal(days(), "close", edition)
            self.assertAlmostEqual(v, sqrt(8)*log(2)*1.5)
            self.assertFalse(bad)
        data = days()
        for i, row in enumerate(data):
            row["legs"][2]["close"] = 2**(8-i)
        self.assertAlmostEqual(audit.signal(data, "close", "A")[0], 0.)

    def test_no_roll_or_extra_day(self):
        data = days()
        data[3]["legs"][1]["code"] = "LC2005"
        for broken in [data, days()[:-1], days()+[days()[-1]], list(reversed(days()))]:
            with self.assertRaises(ValueError):
                audit.signal(broken, "close", "A")

    def test_settlement_missing_only(self):
        data = days()
        data[5]["legs"][2]["in_range"] = 0
        self.assertIsNone(audit.signal(data, "settle", "A")[0])
        self.assertGreater(audit.signal(data, "close", "A")[0], 0)
        data[5]["legs"][2]["interest"] = 0
        with self.assertRaises(ValueError):
            audit.signal(data, "close", "A")

    def test_unconstrained_line_and_mean(self):
        for edition in ("A", "B"):
            intercept, slope, base = audit.fit([(0, 4), (1, 3), (3, 1)], edition)
            self.assertAlmostEqual(intercept, 4)
            self.assertAlmostEqual(slope, -1)
            self.assertAlmostEqual(base, 8/3)
            with self.assertRaises(ValueError):
                audit.fit([(1, 5), (1, 2)], edition)

    def test_frozen_split_and_no_future_label(self):
        data = group()
        data[0]["x"] = None
        a, d = audit.score(data, 4, "common", "A")
        self.assertEqual([a["train"], a["test"]], [3, 3])
        self.assertEqual(d["predictions"][0]["month"], "2020-06")
        data[3]["end"] = "2020-05-15"
        with self.assertRaises(ValueError):
            audit.score(data, 4, "common", "B")

    def test_cpi_clock_and_training_freeze(self):
        data = group()
        a, ledger = audit.score(data, 4, "spot", "A")
        self.assertEqual(a["skip"], {"2020-06": "cpi_late"})
        data[-1]["y"]["spot"] += 91
        b, changed = audit.score(data, 4, "spot", "B")
        self.assertAlmostEqual(a["slope"], b["slope"])
        self.assertNotEqual(a["mse"]["linear"], b["mse"]["linear"])
        for u, v in zip(ledger["predictions"], changed["predictions"], strict=True):
            self.assertAlmostEqual(u["forecast"], v["forecast"])
            self.assertAlmostEqual(u["base"], v["base"])

    def test_shared_origin(self):
        data = group()
        data[-1]["decision"] = data[-2]["decision"]
        a, ledger = audit.score(data, 4, "common", "A")
        self.assertEqual(a["origins"], 2)
        self.assertAlmostEqual(a["shared_drop"], audit.losses(ledger["predictions"][:1])["mse"]["gain"])

    def test_portable_verification(self):
        report = audit.read(audit.PUBLIC)
        self.assertFalse(audit.verify(report)["passed"])
        report["passed"] = True
        with self.assertRaises(ValueError):
            audit.verify(report)
        report["passed"] = False
        report["results"]["calendar/close/common"]["slope"] *= -1
        report["aggregate_sha256"] = audit.canonical(report["results"])
        with self.assertRaises(ValueError):
            audit.verify(report)
