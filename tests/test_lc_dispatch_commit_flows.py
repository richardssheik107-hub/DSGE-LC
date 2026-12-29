"""Synthetic #791 ledgers and hand-built dispatch witnesses. No LP calls."""
import unittest

import numpy as np

from scripts.lc_evidence.dispatch_commit_flows import audit


def ledger(shape):
    unit = np.ones(shape)
    own = unit[..., None]*[.4, .4, 0.]
    ore = unit[..., None]*[.2, .2]
    return dict(q=unit, flex=.599*unit, batch=.4*unit, toll=.2*unit, free=.1*unit,
                free_floor=.1*unit, w=unit/8, stock=.2*unit, prev_stock=.2*unit,
                installed=own+[.2, .2, 0.], own=own, ore=ore, ore_floor=ore.copy())


class CommitFlows(unittest.TestCase):
    def setUp(self):
        self.a = ledger((8,))
        self.b = ledger((8, 8))
        self.s, self.t = 4, 3
        self.level = np.array([1., 1., .2, .2, 1., .2, 1., 1.])
        self.truth = np.zeros((2, 4))
        self.x = np.r_[1., 0., 0., .4, .4, 1., np.ones(8), np.ones(7), np.full(70, .599), 1.]

    def run_case(self, band=False, box=None):
        if box is None:
            box = self.level, self.level.copy()
        return audit(self.a, self.b, box, self.s, self.t, self.truth, self.x, band)

    def test_positions_and_fixed_outputs(self):
        for self.s, self.t in ((0, 7), (4, 3), (7, 0)):
            self.x[28:91] = np.linspace(.55, .59, 63)
            res = self.run_case(True)
            self.assertTrue(res['ok'])
            self.assertIs(type(res['violation']), float)
            mask = np.arange(8) != self.s
            np.testing.assert_array_equal(res['q2'][mask], self.b['q'][mask])
            np.testing.assert_array_equal(res['f2'][mask].ravel(), self.x[35:91])
            np.testing.assert_array_equal(np.delete(res['f2'][self.s], self.t), self.x[28:35])
            self.assertAlmostEqual(res['f2'][self.s, self.t], .599)
            self.assertEqual(res['q1'].shape, (8,))
            self.assertEqual(res['f1'].shape, (8,))
        self.b['own'][6, 1, 0] -= .01
        self.assertAlmostEqual(self.run_case()['checks']['fixed'], .01)

    def test_all_successors_inherit_free_with_survival(self):
        # Seven parents can consume .08 now, protected by smaller future
        # shipments even though their old continuation floor was .01.
        self.a['free_floor'][:] = .01
        self.b['free_floor'][:] = .0099
        self.x[21:28] += .08
        self.x[35:91] -= .99*.08
        res = self.run_case()
        self.assertTrue(res['ok'])
        np.testing.assert_allclose(res['v2'], 0., atol=1.e-14)
        self.x[90] += .02
        self.assertAlmostEqual(self.run_case()['violation'], .0101)
        self.x[21] += .03
        self.assertAlmostEqual(self.run_case()['checks']['stock'], .0198)
        self.x[90] = -.025
        self.assertAlmostEqual(self.run_case()['checks']['shipment'], .025)

    def test_no_separate_middle_reports(self):
        # A flat physical path allows middle [.19,.21] from month one,
        # [.23,.25] from month two. Both fit the printed interval separately.
        self.level[5] = .24
        lo, hi = self.level.copy(), self.level.copy()
        lo[3], hi[3] = .18, .26
        res = self.run_case(box=(lo, hi))
        self.assertFalse(res['ok'])
        self.assertAlmostEqual(res['violation'], .02)
        np.testing.assert_allclose(res['middle'], [.23, .21])
        lo[5] = hi[5] = .22
        self.assertTrue(self.run_case(box=(lo, hi))['ok'])

    def test_signed_changes_in_both_months(self):
        self.x[1:3] = [.03, -.02]
        # Physical stocks differ in level from printed stocks.
        self.level[[2, 3, 5]] = [.3, .33, .28]
        self.truth[:, 2] = np.log([.23/.2, .18/.23])
        result = self.run_case(True)
        self.assertTrue(result['ok'])
        self.assertAlmostEqual(result['f1'][self.s], .569)
        self.assertAlmostEqual(result['f2'][self.s, self.t], .599+.99*.03+.02)
        self.truth[1, 2] *= -1
        self.assertFalse(self.run_case(True)['ok'])
        self.assertTrue(self.run_case()['ok'])

    def test_current_mineral_and_future_ceiling(self):
        self.x[3:5] = [.5, .3]
        self.a['ore_floor'][self.s, 0] = .03
        self.b['ore_floor'][self.s, 6] = [.03, .04]
        # Both minerals must be counted independently: .33+.54 can cover .8.
        self.assertTrue(self.run_case()['ok'])
        self.x[6+6] = 1.1
        self.level[7] += .1/8
        self.assertAlmostEqual(self.run_case()['checks']['successors'], .03)
        self.a['ore'][self.s, 0] = .08
        self.assertAlmostEqual(self.run_case()['checks']['selected'], .02)
        self.x[3:5] = [.35, .35]
        self.assertAlmostEqual(self.run_case()['checks']['selected'], .1)

    def test_off_path_ore_protection(self):
        self.x[14] += .08
        self.level[6] += .08/8
        self.x[21] += .08
        self.assertTrue(self.run_case()['ok'])
        self.a['ore_floor'][0] = [.03, .04]
        self.b['ore_floor'][0, 5] = [.03, .04]
        self.assertAlmostEqual(self.run_case()['checks']['siblings'], .01)

    def test_weighted_plans_and_inverse_scale(self):
        self.a['w'] = np.arange(1, 9)/36.
        self.b['w'][self.s] = np.arange(8, 0, -1)/36.
        self.x[14] += .04
        self.x[6] += .04
        self.level[6:] += [.04/36, .32/36]
        self.level *= 2.
        self.x[0] = .5
        self.assertTrue(self.run_case()['ok'])
        self.level[7] -= .01
        self.assertAlmostEqual(self.run_case()['violation'], .005)
        self.level[6] += .03
        self.assertAlmostEqual(self.run_case()['checks']['plans'], .015)
        self.x[0] = .47
        self.assertAlmostEqual(self.run_case()['checks']['scale'], .03)

    def test_growth_closure_without_price_or_basis(self):
        self.truth[:, [0, 3]] = 5.
        self.x[6+self.t] += .006
        self.level[4] += .006
        self.level[7] += .006/8
        self.truth[1, 1] = np.log(1.006)+.01
        self.assertTrue(self.run_case(True)['ok'])
        self.truth[1, 1] = -.001
        self.assertGreater(self.run_case(True)['checks']['band'], .005)
        self.truth[1, 1] = 0.
        self.assertFalse(self.run_case(True)['ok'])
        self.assertTrue(self.run_case()['ok'])

    def test_unit_and_bad_input(self):
        self.x[-1] += 2.e-9
        self.assertFalse(self.run_case()['ok'])
        self.x[1] = np.nan
        with self.assertRaises(ValueError):
            self.run_case()
        self.x = np.ones(91)
        with self.assertRaises(ValueError):
            self.run_case()


if __name__ == '__main__':
    unittest.main()
