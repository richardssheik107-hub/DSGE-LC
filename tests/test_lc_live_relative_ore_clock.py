"""Independent clocks and correlation checks using artificial matched-day quantities."""
import unittest

import numpy as np

from scripts.lc_evidence import live_relative_ore_clock as t


class CalendarControls(unittest.TestCase):
    def test_every_day_precedes_cutoff_on_irregular_tape(self):
        issued = [f"2024-01-{j:02}" for j in range(11, 21)]
        issued += [f"2024-02-{j:02}" for j in (2, 5, 6, 7, 15, 16, 20, 21, 23, 27)]
        quotes = {d: dict(ore_sc=i, ore_mica=i+1, sc=i+4, mica=i+6, wind=2.*i)
                  for i, d in enumerate(issued, 1)}
        for rank, k in [(0, 10), (5, 14), (10, 19)]:
            cut = t.dates(quotes, "2024-02", rank)
            selected, ratios = t.direct(quotes, cut)
            self.assertEqual(selected, issued[k-10:k])
            self.assertLess(selected[-1], cut)
            original = t.main.before(quotes, cut, cut)
            for field, v in ratios.items():
                self.assertAlmostEqual(original[field], v)
        with self.assertRaises(ValueError):
            t.dates(quotes, "2024-02", 7)
        with self.assertRaises(ValueError):
            t.direct(quotes, issued[5])

    def test_partial_two_independent_methods(self):
        x, y, z, price = np.random.default_rng(408).normal(size=(4, 14))
        self.assertAlmostEqual(t.main.partial(x, y, z, price), t.independent(x, y, (z, price)))
        self.assertAlmostEqual(t.independent(x, y), np.corrcoef(x, y)[0, 1])
        self.assertIsNone(t.independent(x, np.ones(14)))

    def test_no_price_outside_group(self):
        row = dict(supported=0, miss=None)
        for name in ("joint_miss", "price_fit", "price_supported"):
            self.assertFalse(t.selected(row, name))

    def test_public_scope(self):
        original = t.main.validate(t.read(t.main.OUT))
        repeat = t.validate(t.read(t.OUT))
        count = sum(len(group) for labels in original["cases"].values()
                    for cases in labels.values() for group in cases.values())
        self.assertEqual(count, repeat["parent_checks"])
        self.assertEqual(repeat["clocks"]["0"]["post"], 0)
        self.assertEqual(original["coverage"]["common"], 711)
        for name in ("long", "review", "earlier"):
            for row in repeat["samples"][name].values():
                self.assertNotIn("sc_q_gap", row["ore_change"])
