from calendar import monthrange
from itertools import product
import unittest
from unittest.mock import patch

import numpy as np

from scripts.lc_evidence import dispatch_industry_overlap as overlap


def _days(dates):
    return np.array([monthrange(*map(int, day.split("-")))[1] for day in dates])


def inputs():
    proxy = {}
    for label, first in (("single29", "2024-03"), ("later34", "2023-10")):
        dates = tuple(overlap.months(first, "2026-07"))
        quantity = np.array([[800 + i, 400 + 2*i, 900e3] for i in range(len(dates))])
        rate = np.broadcast_to([80., 40., 95.], quantity.shape)
        proxy[label] = dict(month=dates, q=quantity, rate=rate, days=_days(dates))
    chart = {}
    for label, first in (("full25", "2023-06"), ("main21", "2023-10")):
        dates = tuple(overlap.months(first, "2025-06"))
        centers = np.tile([1001., 999.], (len(dates), 1))
        chart[label] = dict(month=dates, lo=centers - 20, hi=centers + 30, days=_days(dates))
    bars = {month: dict(sc="1001", mica="999") for month in chart["full25"]["month"]}
    return proxy, chart, bars


class IndustryOverlapTest(unittest.TestCase):
    def test_shared_axis_three_endpoints_form_a_hexagon(self):
        ratio = overlap.geometry(1200)
        r = ratio["r"]
        a0, a1 = ratio["inverse_g_bounds"]
        g0, g1 = ratio["g_bounds"]
        self.assertAlmostEqual(a0*g1, 1)
        self.assertAlmostEqual(a1*g0, 1)
        self.assertAlmostEqual(a1-a0, 2*r/180000)
        normals = np.asarray(ratio["normals"])
        for a, b, c in product((-.5, .5), repeat=3):
            shift = np.array([b-a, c-b])*r
            self.assertTrue(np.all(normals @ shift <= r))
        self.assertTrue(np.all(np.abs([r, r]) <= r))
        self.assertGreater(max(normals @ [r, r]), r)
        for shift in ([r, -.3*r], [-r, r], [-.4*r, -.6*r], [0, 0]):
            errors = np.r_[0, np.cumsum(shift)/r]
            errors -= (errors.max() + errors.min()) / 2
            np.testing.assert_allclose(np.diff(errors)*r, shift)
            self.assertLessEqual(np.abs(errors).max(), .5)
        with self.assertRaises(ValueError):
            overlap.geometry(180000)

    def test_aligns_original_route_columns_and_explicit_precision_bands(self):
        proxy, chart, bars = inputs()
        panel = overlap._align(proxy, chart, bars, overlap.geometry(12), overlap.MATCHES)
        self.assertEqual(panel["single16"]["month"][0], "2024-03")
        self.assertEqual(panel["cross21"]["month"][0], "2023-10")
        self.assertEqual(panel["cross21"]["month"][-1], "2025-06")
        self.assertEqual(panel["cross21"]["q"].shape, (21, 2))
        self.assertEqual(panel["single16"]["rate"].shape, (16, 2))
        first = panel["single16"]
        np.testing.assert_array_equal(first["chart"]["center"][0], [1001., 999.])
        np.testing.assert_array_equal(first["chart"]["hi"][0], [1031., 1029.])
        np.testing.assert_allclose(first["quo"]["half"]["lo"][0], [799.5/.805, 399.5/.405])
        np.testing.assert_allclose(first["quo"]["wide"]["hi"][0], [805/.795, 405/.395])
        self.assertFalse(first["edition_break"].any())
        self.assertFalse(first["unsupported_edge"].any())
        np.testing.assert_array_equal(panel["cross21"]["edition_break"].nonzero()[0], [0])
        np.testing.assert_array_equal(panel["cross21"]["unsupported_edge"].nonzero()[0], [0])
        leap = panel["cross21"]["month"].index("2024-02")
        self.assertEqual(panel["cross21"]["days"][leap], 29)

    def test_rejects_date_gaps_and_inconsistent_days(self):
        proxy, chart, bars = inputs()
        altered = dict(chart["main21"], month=chart["main21"]["month"][1:])
        with self.assertRaisesRegex(ValueError, "fixed calendar join"):
            overlap._align(proxy, dict(chart, main21=altered), bars, overlap.geometry(12), overlap.MATCHES)
        chart["main21"]["days"][0] -= 1
        with self.assertRaisesRegex(ValueError, "natural days must agree"):
            overlap._align(proxy, chart, bars, overlap.geometry(12), overlap.MATCHES)

    def test_uses_the_selected_direct_edition_and_same_signed_stack(self):
        proxy, chart, bars = inputs()
        direct_receipt = dict(stack_sha256="stack", source_sha256="original")
        route_receipt = dict(registered_sha256={"route.csv": "signed"})
        with (patch.object(overlap.routes, "load", return_value=(proxy, route_receipt)) as q,
              patch.object(overlap.direct, "load", return_value=(chart, direct_receipt)) as c,
              patch.object(overlap.direct.old, "axis_error", return_value=12),
              patch.object(overlap, "rows", return_value=[
                  dict(row, month=month) for month, row in bars.items()]) as read,
              patch.object(overlap, "fingerprints", return_value={"code": "signed"})):
            path = "lab"
            _, a = overlap.load("study", path, "A")
            _, b = overlap.load("study", path, "B")
        self.assertEqual(a, b)
        self.assertEqual([call.args for call in q.call_args_list], [("lab",), ("lab",)])
        self.assertEqual([call.args for call in c.call_args_list], [("study", "A"), ("study", "B")])
        self.assertEqual([call.args[0].parent.name for call in read.call_args_list], ["核验", "试算02"])
        self.assertTrue(all(call.args[1] == "stack" for call in read.call_args_list))


if __name__ == "__main__":
    unittest.main()
