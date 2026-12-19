import unittest
from datetime import date

import numpy as np

from scripts.lc_evidence import weekly_link as w
from scripts.lc_evidence import weekly_link_scale as scale


class TestWeeklyLink(unittest.TestCase):
    def test_endpoints_and_no_filling(self):
        day = date(2025, 1, 9)
        unit = w.src.DAY
        p = {day+i*unit: v for i, v in [(-8, 70), (-7, 10), (-1, 20), (0, 80), (7, 40)]}
        end = day+7*unit
        self.assertEqual(w.src.quote(p, day, -7, -1, end), (15., 2))
        self.assertEqual(w.src.quote(p, day, 1, 7, end), (40., 1))
        self.assertEqual(w.src.quote(p, day, 0, 0, end), (80., 1))
        self.assertEqual(w.src.quote(p, day, 1, 7, end-unit), (None, 0))
        self.assertEqual(w.src.quote({}, day, 0, 0, end), (None, 0))

    def test_no_bridging_and_stock_intersection(self):
        data = [dict(date=date(2024, 1, 1)+i*w.src.DAY, smelter=1 if i != 7 else None,
                     day=3 if i != 42 else None) for i in [0, 7, 14, 20, 28, 35, 42, 49]]
        self.assertEqual(len(list(w.windows(data, 'day', 1))), 3)
        self.assertEqual(len(list(w.windows(data, 'day', 2))), 1)
        self.assertEqual(len(list(w.windows(data, 'day', 1, stock=True))), 1)
        self.assertEqual(len(list(w.windows(data, 'day', 2, stock=True))), 0)

    def test_routes_and_ties(self):
        items = np.array([[3., 2., 7.], [1., 2., 1.]])
        final = np.array([[4., 2., 6.], [2., 3., 4.]])
        result = w.split_quantity(items.sum(1), final.sum(1), items, final)
        np.testing.assert_allclose(result[0], [1/12, 0, -1/12])
        self.assertAlmostEqual(result[1].sum(), np.log(9/4))
        np.testing.assert_allclose(w.ranks(np.array([2., 1., 5., 2.])), [2.5, 1., 4., 2.5])

    def test_temporal_order(self):
        v = np.array([1., -2., 1., -3.])
        a, b = np.zeros((4, 4)), np.zeros((4, 4))
        a[:, 0], b[:, 2] = v, v
        self.assertAlmostEqual(w.additive(a, b)[0]['price_date_first'], 1.)
        self.assertAlmostEqual(w.additive(b, a)[0]['quantity_date_first'], 1.)
        self.assertAlmostEqual(sum(scale.order(a, b).values()), 1.)
        self.assertEqual(scale.order(b, a)['earlier'], 0.)

    def test_calendar_growth_identity(self):
        rng = np.random.default_rng(61220)
        x = rng.uniform(1, 2, 25)
        weights = np.kron(np.eye(5), np.ones((1, 5))*.2)
        gaps = np.arange(24) % 4 != 1
        sums, parts = scale.split(x, weights, gaps)
        np.testing.assert_allclose(sums.sum(axis=1), np.diff(np.log(x.reshape(5, 5).mean(1))))
        np.testing.assert_allclose(sums[:, 0], parts[:, gaps].sum(axis=1))
        z = np.ones(25)
        np.testing.assert_allclose(scale.split(z, weights, gaps)[0], 0., atol=1.e-12)

    def test_portable_and_reject_change(self):
        rec = w.read(w.OUT)
        facts = w.validate(rec)
        t = facts['by_window']
        self.assertEqual(t['day_1_inventory']['ps']['n'], 80)
        self.assertEqual(t['day_4_inventory']['ps']['n'], 57)
        self.assertEqual(t['day_1']['pq']['common']['n'], 92)
        self.assertAlmostEqual(t['day_1']['pq']['r'], .160532734)
        self.assertAlmostEqual(t['day_4_inventory']['ps']['r'], -.427, places=3)
        self.assertEqual(facts['time_scale']['blocks']['disjoint'], 4)
        self.assertEqual(len(rec['local_sha256']), 5)
        facts['by_window']['day_4']['cross']['same'] += .001
        with self.assertRaises(ValueError):
            w.validate(rec)
