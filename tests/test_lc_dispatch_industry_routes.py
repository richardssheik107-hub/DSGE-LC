"""#832 portable checks. All route observations below are synthetic."""
from calendar import monthrange
from fractions import Fraction
import unittest

import numpy as np

from scripts.lc_evidence import dispatch_industry_routes as routes
from scripts.lc_evidence.record import digest, read


def sample():
    full, single, edition = [], [], []
    pdf = {}
    for i, m in enumerate(routes.DATES):
        d = str(monthrange(*map(int, m.split("-")))[1])
        rep = ("a" if i == 0 else "b" if i < 9 else "c" if i < 38
               else "d" if i < 42 else "th0828")
        pdf[rep] = {"sha256": rep, "url": rep}
        row = dict(month=m, days=d, month_end=m+"-"+d, report=rep, sha256=rep,
                   report_date="2026-08-28", posted="2026-08-28", source_url=rep,
                   status="selected", sc_t=str(i+10), mica_t="20", salt_t="30",
                   recycle_t="12", total_t=str(i+72), sc_pct="20", mica_pct="40",
                   salt_pct="60", recycle_pct="")
        full.append(row)
        if m >= "2024-03":
            single.append(dict(row, report="th0828", sha256="th0828", selected_report=rep,
                               q_page="13", rate_page="14"))
            edition.append(dict(month=m, report="th0828", issue="2026-08-28",
                                posted="2026-08-28", complete="True", sc=row["sc_t"],
                                mica="20", salt="30", total=row["total_t"], recycle="12",
                                sc_rate="20", mica_rate="40", salt_rate="60"))
    old = [r.copy() for r in full[:-1]]
    other = [dict(r, report=k) for k in ("other1", "other2") for r in edition]
    target = [dict(edition[-1], issued="2026-08-28", status="paired")]
    return full, single, old, edition+other, target, pdf


class IndustryRoutes(unittest.TestCase):
    def test_registration_and_upstream_hashes(self):
        self.assertEqual(read(routes.REG)["id"], 832)
        for path in (routes.OLD, routes.LATE):
            for k, sha in read(path)["sha256_lf"].items():
                self.assertEqual(digest(routes.ROOT / k, True), sha)

    def test_windows(self):
        full, single, *rest = sample()
        routes._reconcile(full, single, *rest)
        data = routes._windows(full, single)
        self.assertEqual({k: len(v["month"]) for k, v in data.items()},
                         dict(single29=29, early19=19, later11=11, full43=43, first9=9, later34=34))
        self.assertEqual(data["early19"]["month"][-1], "2025-09")
        self.assertEqual(data["later11"]["month"][0], "2025-09")
        self.assertEqual(data["first9"]["month"][-1], "2023-09")
        self.assertEqual(data["later34"]["month"][0], "2023-10")
        self.assertEqual(data["single29"]["month"], data["full43"]["month"][-29:])
        self.assertEqual(data["full43"]["days"][13], 29)
        np.testing.assert_array_equal(data["later11"]["q"][0], [42, 20, 30])
        np.testing.assert_array_equal(data["later11"]["rate"][0], [20, 40, 60])
        self.assertFalse(np.shares_memory(data["early19"]["q"], data["single29"]["q"]))

    def test_reject_swapped_or_mismatched_edition(self):
        for i, field, wrong in [(0, "month", "2023-02"), (1, "report", "other1"),
                                (1, "sc_pct", "21"), (2, "mica_t", "0"),
                                (3, "recycle", "11"), (4, "status", "incomplete")]:
            args = sample()
            args[i][0][field] = wrong
            with self.subTest(i=i, field=field), self.assertRaises(ValueError):
                routes._reconcile(*args)

    def test_display_units_and_day_alignment(self):
        panel = dict(q=np.array([[20, 40, 80], [20, 40, 80]]),
                     rate=np.array([[25, 50, 100], [25, 50, 100]]), days=[29, 31])
        point, upper = routes.limits(panel, "month", 0)
        np.testing.assert_array_equal(point, np.full((2, 3), 80.))
        np.testing.assert_array_equal(point, upper)
        for half in (0, .5, 5):
            for mode in ("month", "day"):
                lo, hi = routes.limits(panel, mode, half)
                for i, days in enumerate((29, 31)):
                    for j, (q, u) in enumerate([(20, 25), (40, 50), (80, 100)]):
                        den = days if mode == "day" else 1
                        pp = Fraction(1, 2) if half else 0
                        for sign, end in [(-1, lo), (1, hi)]:
                            exact = 100*(q+sign*Fraction(half))/((u-sign*pp)*den)
                            self.assertAlmostEqual(end[i, j], float(exact), places=12)

    def test_reject_invalid_scale_or_nonpositive_box(self):
        p = dict(q=[[6, 7, 8]], rate=[[2, 3, 4]], days=[31])
        for option in (("month", 1), ("week", .5)):
            with self.assertRaises(ValueError):
                routes.limits(p, *option)
        for update in (dict(rate=[[.5, 2, 3]]), dict(q=[[5, 7, 8]]), dict(days=[0]),
                       dict(q=[[np.nan, 1, 2]]), dict(rate=[[4, np.inf, 8]]),
                       dict(days=[[30]]), dict(rate=[[1, 2]])):
            with self.assertRaises(ValueError):
                routes.limits(dict(p, **update), "day", 5)
        for field, value in [("days", "30"), ("recycle_pct", "1"), ("mica_t", "9.5")]:
            full = sample()[0]
            full[0][field] = value
            with self.assertRaises(ValueError):
                routes._panel(full)


if __name__ == "__main__":
    unittest.main()
