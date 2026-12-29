"""#839. Synthetic production identities and native parent/child addresses."""
from copy import deepcopy
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from scripts.lc_evidence import dispatch_industry_production as src


def day(n):
    p = np.repeat(np.arange(1., n//8+1), 8)[:, None]
    b = np.arange(n)[:, None] % 8
    before = p * [1., 2., 3.]
    after = before + (1.+b) * [2., 1., 1.]
    q = np.stack((before, after), axis=1)
    active = np.full_like(q, .8)
    load = np.full_like(q, .75)
    gross = (1.+4.*(1.+b)/(6.*p)).reshape(-1, 8)
    return dict(q=q, load=load, active=active, installed=active*load), gross


class Production(unittest.TestCase):
    def test_frozen_calendar(self):
        src._calendar()
        self.assertEqual((len(src.DAYS), len(src.ref.PAIRS), sum(src.N.values())), (22, 176, 1856))
        self.assertNotIn("2025-04", src.DAYS)
        self.assertEqual(src.N["2026-03"], 512)
        self.assertEqual(src.ROUTES, ("sc", "mica", "salt"))
        with self.assertRaises(ValueError):
            src.extract(".", "both")

    def test_two_kinds_of_slots_and_three_rates(self):
        a = np.array([[4., 6., 8.]])
        q = np.array([[.5, 1.5, .625]])
        K, shares = np.array([[10.]]), np.array([.25, .5, .25])
        margins = np.array([[-1.e-10, .25, .3, .3+1.e-10, .65, .675]])
        d = src._ratios(q, a, K, .8, shares, margins)
        np.testing.assert_allclose(d["active"], [[.4, .6, .8]])
        np.testing.assert_allclose(d["load"], [[.625, .625, .390625]])
        np.testing.assert_allclose(d["installed"], [[.25, .375, .3125]])
        # Moving slack to the wrong line preserves the total but breaks the route.
        with self.assertRaises(ValueError):
            src._ratios(q, a, K, .8, shares, margins[:, [1, 0, 2, 3, 4, 5]])
        margins[0, 0] -= 1.e-6
        margins[0, 3] += 1.e-6
        with self.assertRaises(ValueError):
            src._ratios(q, a, K, .8, shares, margins)

    def test_aggregate_growth_and_position(self):
        for n in (64, 512):
            d, gross = day(n)
            src._check_day(d, n, gross)
            with self.assertRaises(ValueError):
                src._check_day(d, n, gross[:, ::-1])
            wrong = (d["q"][:, 1] / d["q"][:, 0]).mean(1).reshape(-1, 8)
            with self.assertRaises(ValueError):
                src._check_day(d, n, wrong)
            d["q"][1, 0, 0] += 1.
            with self.assertRaises(ValueError):
                src._check_day(d, n)

    def test_delayed_parent_repetition(self):
        # Only synthetic, already allocated levels. No D solution or market input.
        t = SimpleNamespace(mode="near", ix=1, extra=False,
                            m=SimpleNamespace(pickup_r=.09375, flex_k=1., u=1., title_excluded=0.))
        X = [np.zeros((8**i, 27)) for i in range(5)]
        V = [np.zeros((8**i, 32)) for i in range(5)]
        expected, _ = day(64)
        parent = {k: v[::8, 0] for k, v in expected.items()}
        child = {k: v[:, 1] for k, v in expected.items()}
        X[2][:, 4] = expected["q"][:, 0].sum(1)
        X[2][:, 20:23] = expected["active"][:, 0]
        z = {"q": parent["q"].sum(1), **{"a_"+r: parent["active"][:, i]
                                        for i, r in enumerate(src.ROUTES)}}
        with patch.object(src, "_level", side_effect=[(parent, z), (child, {})]), \
                patch.object(src.ref.state, "_edge", return_value={"restart": 0.}):
            actual = src._pair(t, X, V, 2)
        for k in src.FIELDS:
            np.testing.assert_array_equal(actual[k], expected[k])

    def test_dual_archive_cannot_rely_on_external_hash_only(self):
        panel = {d: day(src.N[d])[0] for d in src.DAYS}
        a = (panel, {"panel_sha256": src._panel_hash(panel)})
        b = deepcopy(a)
        self.assertIs(src.verify_pair(a, b), a)
        b[0]["2026-03"]["q"][123, 1, 2] += .01
        with self.assertRaises(ValueError):
            src.verify_pair(a, b)
        with self.assertRaises(ValueError):
            src._panel_hash(dict(reversed(list(panel.items()))))
        with patch.object(src, "extract", side_effect=[a, deepcopy(a)]) as extract:
            src.load(".")
        self.assertEqual([item.args[1] for item in extract.call_args_list], ["A", "B"])


if __name__ == "__main__":
    unittest.main()
