"""Portable checks for LC #374. Toy calendars and aggregate certificates only."""
from datetime import date, timedelta
import math
import unittest

from scripts.lc_evidence import live_week as w, live_week_audit as au
from scripts.lc_evidence.record import check_hashes, read


def day(number):
    return date(2024, 1, 1) + timedelta(days=number-1)


def example(seq):
    return {d: {k: math.exp(i/10) for k in w.SERIES} for i, d in enumerate(seq)}


class WeekAudit(unittest.TestCase):
    def test_onset_reopening_and_unknown(self):
        days = [day(i) for i in (2, 3, 4, 8, 9, 14, 15)]
        gaps = w.gaps(days, [day(1), day(15)])
        self.assertEqual(gaps, [(day(9), day(14))])
        self.assertEqual(gaps, au.closed(set(days)))

        def flags(a, b):
            return w.flags(day(a), day(b), days, gaps, {day(1): "a", day(8): "b", day(12): "c"})

        self.assertEqual(flags(1, 9)["H"], -1)
        self.assertEqual(flags(2, 8)["holiday"], 1)
        self.assertEqual(flags(2, 8)["H"], 0)
        self.assertEqual(flags(8, 9)["H"], 0)
        self.assertEqual(flags(9, 13)["close_on_label"], 1)
        self.assertEqual(flags(9, 14)["H"], 1)
        self.assertEqual(flags(9, 14)["close_on_label"], 0)
        self.assertEqual(flags(13, 15)["H"], 0)
        self.assertEqual(flags(14, 16)["H"], -1)

    def test_shift_not_a_missing_week(self):
        dates = [date(2023, 12, 28), date(2024, 1, 5), date(2024, 1, 18)]
        a, b, c = dates
        x = w.flags(a, b, dates, [], {})
        y = w.flags(b, c, dates, [], {})
        self.assertEqual((x["L"], x["omitted"]), (1, 0))
        self.assertEqual((y["L"], y["omitted"]), (1, 1))
        self.assertEqual(au.missing(a, b, dates), 0)
        self.assertEqual(au.missing(b, c, dates), 1)

    def test_internal_weekend_label(self):
        labels = [day(i) for i in (4, 11, 20, 25, 32)]
        days = [d for d in au.dates(day(1), day(40)) if not day(11) < d < day(22)]
        phases, inside = w.phase_dates(labels, day(11), day(22))
        self.assertEqual(phases["bridge"], (day(11), day(25)))
        self.assertEqual(inside, [day(20)])
        stats, detail, _ = w.events(example(labels), days, [(day(11), day(22))], {})
        self.assertEqual(stats["timeline"][0]["interim"], [str(day(20))])
        bridge = next(z for z in detail if z["stage"] == "bridge")
        self.assertEqual((bridge["days"], bridge["omitted"], bridge["interim"]), (14, 0, 1))
        self.assertAlmostEqual(bridge["rate_D"], 10)
        self.assertIsNone(bridge["equal_D"])
        labels.remove(day(20))
        _, detail, _ = w.events(example(labels), days, [(day(11), day(22))], {})
        self.assertEqual(next(z["omitted"] for z in detail if z["stage"] == "bridge"), 1)

    def test_incomplete_event_and_suppression(self):
        phases, _ = w.phase_dates([day(2), day(9)], day(1), day(8))
        self.assertFalse(phases)
        self.assertEqual(w.stats([0.16]), {"n": 1})
        self.assertNotIn("median", w.stats([1, 2]))
        self.assertNotIn("changes", w.summary([dict(days=9)]))
        self.assertNotIn("changes", w.summary([]))
        with self.assertRaises(ValueError):
            w.change(day(3), day(2), {})

    def test_folded_week_sum_is_not_a_synthetic_observation(self):
        labels = [day(i) for i in (4, 11, 18, 32)]
        data = example(labels)
        pairs = w.controls(labels, data, [14], labels, [], {})[14]
        self.assertEqual([p["two7"] for p in pairs], [1, 0])
        self.assertAlmostEqual(pairs[0]["D"], 20)
        self.assertAlmostEqual(pairs[1]["D"], 10)
        self.assertNotIn(day(25), data)

    def test_public_suppression_across_overlapping_groups(self):
        main = read(w.OUT)
        self.assertEqual(au.disclosure(main), 12)
        for key, counts in (("over7_shift", [4, 3, 1]), ("shorter_holiday", [5, 1, 4])):
            cells = [main["strata"][g][key] for g in w.GROUPS]
            self.assertEqual([z["n"] for z in cells], counts)
            for cell in cells:
                self.assertEqual(set(cell), {"n", "lengths"})
        results = main["events"]["results"]
        for g in ("earlier", "inside"):
            for stage in w.PHASES:
                self.assertNotIn("per7", results[g][stage])
        cell = main["strata"]["all"]["over7_shift"]
        for field, value in (("mean", 1), ("median", 1), ("other", 0.1)):
            cell[field] = value
            with self.assertRaises(ValueError):
                au.disclosure(main)
            cell.pop(field)
        results["all"]["pre"]["per7"]["U"]["median"] = 0.001
        with self.assertRaises(ValueError):
            au.disclosure(main)

    def test_signed_certificates(self):
        main, audit = read(w.OUT), read(au.OUT)
        check_hashes(main, w.FILES)
        check_hashes(audit, au.FILES)
        c = main["coverage"]
        self.assertEqual([c[k] for k in ("labels", "intervals", "prelisting_labels")], [118, 117, 8])
        self.assertEqual((audit["phase_rows"], audit["comparisons"]), (32, 263))
        self.assertEqual(audit["pooled_medians"], 12)
        self.assertLess(audit["max_error"], audit["tolerance"])
        strata = main["strata"]
        counts = lambda k: [v["n"] for v in strata["all"][k].values()]
        self.assertEqual(counts("by_week"), [100, 0, 5, 4])
        self.assertEqual(counts("by_duration"), [99, 1, 2, 7])
        for field in ["by_duration", "by_week"]:
            for key, v in strata["all"][field].items():
                self.assertEqual(v["n"], sum(strata[t][field][key]["n"] for t in ("inside", "earlier")))
        s = main["events"]["results"]["all"]
        self.assertEqual((s["pre"]["changes"]["D"]["positive"],
                          s["pre"]["excess_equal"]["D"]["positive"]), (7, 4))
        self.assertEqual([s[k]["n"] for k in ("bridge_no_omission", "bridge_empty_week")], [4, 4])
        self.assertEqual(s["trajectories"]["D"]["pre_up_bridge_down"], 6)
        self.assertEqual(s["bridge"]["excess_equal"]["D"]["n"], 5)
        self.assertEqual(s["bridge_two7_excess"]["D"]["negative"], 4)


if __name__ == "__main__":
    unittest.main()
