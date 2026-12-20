import unittest
from copy import deepcopy
from itertools import product

import numpy as np
from scipy.optimize import linprog

from scripts.lc_evidence import plant_coverage as pc


class TestPlantCoverage(unittest.TestCase):
    def test_bar_geometry_and_chart_scale(self):
        img = np.full((140, 55, 3), 255, dtype=np.uint8)
        img[20:120, 10:16] = [192, 0, 0]
        img[40:120, 26:31] = [200, 10, 0]
        img[:6, 34:39] = [180, 10, 0]
        self.assertEqual(pc.bars(img), [100, 80])
        self.assertEqual(pc.incompatible([500, 400], [100, 80], 3), [])
        self.assertEqual(pc.incompatible([500, 500], [100, 80], 3), [(0, 1)])

    def test_ambiguous_minimum_is_preserved(self):
        levels = {'a': 100, 'b': 100, 'c': 100}
        both = pc.diagnostic_cover(levels, {'x': {'a': 20, 'b': 50}}, 2, [])
        self.assertEqual(both['smallest'], [['a'], ['b']])
        centered = pc.diagnostic_cover(levels, {'x': {'a': 20, 'b': 50, 'c': 50}}, 2, [])
        self.assertEqual(centered['smallest'], [['a']])

    def test_title_can_omit_goods_but_not_physical_delivery(self):
        # Same reported 40 units, 50% of each order ready a month ahead.
        # Measuring all goods implies 80 due. If only half are counted, 160 are due.
        for r, due in [(1., 80.), (.5, 160.)]:
            info = pc.flows(100., 100., 40., 40., 0., 1., .5, r)
            self.assertAlmostEqual(info['balance_flow'], 100.)
            self.assertAlmostEqual(info['slack'], 100.-due)
        with self.assertRaises(ValueError):
            pc.flows(100., 100., 40., 40., 0., 1., .5, 0.)

    def test_free_threshold_matches_separate_level_lp(self):
        # Variables are I0, I1, E0, E1, nonnegative discretionary outflow and common cap.
        for r, e, y, z in product([.5, 1.], [.25, .5, 1.], [5., 50.], [20., 70.]):
            a, q0, q1 = .99, 100., 85.
            eq = [[1, 0, r, 0, 0, 0], [0, 1, 0, r, 0, 0],
                  [-a, 1, a/e-a, 1, 1, 0]]
            lp = linprog([0, 0, 0, 0, 0, 1], [[1, 0, 0, 0, 0, -q0], [0, 1, 0, 0, 0, -q1]],
                         [0, 0], eq, [y, z, q1])
            self.assertTrue(lp.success)
            self.assertAlmostEqual(pc.needed_free(q0, q1, y, z, a, e, r), lp.fun)

    def test_most_favorable_corner(self):
        ref = pc.flows(100., 100., 50., 60., .1, .99, .25, .5)
        for y0, y1, q0, q1 in product([50., 55.], [60., 65.], [90., 100.], [90., 100.]):
            val = pc.flows(q0, q1, y0, y1, .1, .99, .25, .5)
            self.assertLessEqual(val['slack'], ref['slack']+1e-9)

    def test_constant_scale_and_competing_title(self):
        data = [dict(month='a', s_low=.6, s_high=.6, m_low=.3, m_high=.3),
                dict(month='b', s_low=.6, s_high=.6, m_low=.35, m_high=.35)]
        same = pc.cross(data, .1, 0.)
        self.assertGreater(same['lower'], same['upper'])
        title = pc.cross(data, .1, .5)
        self.assertAlmostEqual(title['lower'], 1.)
        self.assertAlmostEqual(title['upper'], 1.)

    def test_shared_demand_and_rounding(self):
        self.assertTrue(pc.common([100, 200, 300], [10., 20., 30.]))
        self.assertFalse(pc.common([100, 200, 300], [15., 20., 30.]))
        with self.assertRaises(ValueError):
            pc.common([100, 200, 300], [0., 20., 30.])

    def test_registered_observations(self):
        v = pc.validate(pc.read(pc.OUT))
        self.assertEqual(v['below_all_weeks'], 17)
        self.assertEqual(v['clock']['all_tests']['dispatch'], [77, 2])
        self.assertEqual(v['clock']['same_day_hits'], [0, 0, 0])
        self.assertEqual(v['charts'][1]['smallest'], [['2024-05', '2024-06', '2024-08']])
        for row in v['flows']:
            self.assertEqual(row['all']['fails'], 16)
            self.assertEqual(row['later']['fails'], 7)
        changed = deepcopy(v)
        changed['flows'][0]['all']['fails'] = 0
        with self.assertRaises(ValueError):
            pc.validate(changed)
