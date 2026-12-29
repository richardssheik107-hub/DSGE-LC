"""Independent buyer-balance calculations for the #749 necessary test."""

import unittest
from warnings import catch_warnings, filterwarnings

import numpy as np
from scipy.optimize import linprog, OptimizeWarning

from scripts.lc_evidence import dispatch_buyer_test as buyer


def minimum(stock, radius, timing, key):
    """Optimize gross old claims or end backlog directly over three levels."""
    old, u, backlog, j0, j1, j2 = np.eye(6)
    obj = old if key == 'opening_old' else backlog
    lo, hi = np.asarray(stock)-radius, np.asarray(stock)+radius
    results = []
    for early in (False, True) if timing == 'advance_allowed' else (False,):
        equality = [.99*old-u-j1+j0, (1. if early else .99)*u-backlog-j2+j1]
        limits = [(0, None), (None, 0) if early else (0, None), (0, None), *zip(lo, hi, strict=True)]
        with catch_warnings():
            filterwarnings('ignore', 'Unrecognized options detected.*threads.*', OptimizeWarning)
            solution = linprog(obj, A_eq=equality, b_eq=np.zeros(2), bounds=limits, method='highs-ds',
                               options=dict(threads=1, primal_feasibility_tolerance=1.e-10,
                                            dual_feasibility_tolerance=1.e-10))
        if solution.success:
            results.append(solution.fun)
        elif solution.status != 2:
            raise AssertionError(solution.message)
    return 100.*min(results)/hi[0]


class BuyerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            from scipy.optimize._highspy._core import _Highs
        except ImportError:
            return
        reset = getattr(_Highs, 'resetGlobalScheduler', None)
        if reset is not None:
            reset(True)
            cls.addClassCleanup(reset, True)

    def test_distinct_opening_and_closing_stocks(self):
        result = buyer.bounds([100., 120., 106.], 0.)
        self.assertEqual(result['signs'], [1, -1, 1])
        self.assertAlmostEqual(result['no_advance']['opening_old'], 20./.99)
        self.assertAlmostEqual(result['no_advance']['closing_backlog'], 14.)
        self.assertAlmostEqual(result['advance_allowed']['opening_old'], 6./.99)
        self.assertEqual(result['advance_allowed']['closing_backlog'], 0.)
        self.assertEqual(result['nonzero_e']['net_inflow_if_no_old'], 6.)
        self.assertEqual(result['nonzero_e']['second_outflow_if_no_advance_and_clear'], 14.)

    def test_sharp_rounded_floors_match_independent_buyer_lp(self):
        cases = ([100, 120, 106], [100, 105, 106], [110, 105, 108],
                 [108, 100, 95], [100, 100, 100], [100, 101, 101], [300, 410, 189])
        for stock in cases:
            for width in (0., .5, 2.):
                got = buyer.bounds(stock, width)
                for mode in ('no_advance', 'advance_allowed'):
                    for key, actual in got[mode].items():
                        self.assertAlmostEqual(actual, minimum(stock, width, mode, key), places=9)

    def test_display_corner_can_keep_both_changes_uncertain(self):
        got = buyer.bounds([10, 11, 10], .5)
        self.assertEqual(got['signs'], [0, 0, 0])
        self.assertEqual(got['no_advance']['opening_old'], 0.)
        self.assertEqual(got['nonzero_e']['second_outflow_if_no_advance_and_clear'], 0.)
        with self.assertRaises(ValueError):
            buyer.bounds([10, 0, 10], .5)

    def test_early_calendar_excludes_a_printed_forecast_stock(self):
        spec = dict(cover='2025-04-26', first='2024-04', last='2025-02', forecasts=2, extra_stock=1)
        calendar = '4月5月6月7月8月9月10月11月12月2025.12月3 月 E 4 月 E'
        page = '国内碳酸锂供需平衡表\n单位 ' + calendar + '\n正极库存 吨 ' + ' '.join(map(str, range(10, 22)))
        parsed = buyer.cathode(page, spec)
        self.assertEqual(len(parsed), 11)
        self.assertEqual((parsed['2024-04'], parsed['2025-02']), (10, 20))
        self.assertNotIn('2025-03', parsed)
        with self.assertRaises(ValueError):
            buyer.cathode(page.replace('7月', '8月'), spec)

    def test_latest_uses_whole_window_and_keeps_old_only_windows(self):
        old = {'2024-12': 100, '2025-01': 110, '2025-02': 120}
        new = {'2025-01': 112, '2025-02': 130, '2025-03': 121}
        versions = {'2025-04-26': buyer.windows(old, .5), '2026-02-23': buyer.windows(new, .5)}
        selected = buyer.latest_covered(versions)
        self.assertEqual(list(selected), ['2025-01', '2025-02'])
        self.assertEqual(selected['2025-01'], ('2025-04-26', buyer.bounds([100, 110, 120], .5)))
        self.assertEqual(selected['2025-02'], ('2026-02-23', buyer.bounds([112, 130, 121], .5)))

    def test_aggregate_has_only_counts_directions_and_thresholds(self):
        panel = [buyer.bounds(j, .5) for j in ([100, 120, 106], [100, 90, 80], [100, 100, 100])]
        checked = buyer.aggregate(panel)
        buyer._check_aggregate(checked, 3)
        self.assertEqual(checked['signs'][2], dict(up=1, flat_or_uncertain=1, down=1))
        self.assertEqual(checked['nonzero_e']['net_inflow_if_no_old']['positive'], 1)
        checked['inventories'] = [100, 120, 106]
        with self.assertRaises(ValueError):
            buyer._check_aggregate(checked, 3)


if __name__ == '__main__':
    unittest.main()
