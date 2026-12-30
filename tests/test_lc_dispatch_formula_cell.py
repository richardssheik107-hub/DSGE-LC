"""Public synthetic checks for the fixed #938 proxy and engineering units."""
from unittest import TestCase, main

import numpy as np
from numpy.testing import assert_allclose

from scripts.lc_evidence import dispatch_formula_cell as cell


class FormulaCell(TestCase):
    def test_currency_mass_and_energy_unit_conversion(self):
        # At 0.5 yuan/Wh and 100,000 yuan/t, each revenue share point
        # is 0.05 kg/kWh. A doubling of the marginal wedge halves it.
        q = np.array([[2.,3.,7.,7.],[2.,3.,7.,14.]])
        assert_allclose(np.exp(cell.intensity(q,.5,100000.)),[.9375,1.875])
        q[0,3] = 6.
        with self.assertRaisesRegex(ValueError,'Model inputs'):
            cell.intensity(q,.5,100000.)

    def test_same_date_arithmetic_means(self):
        c = {'2025-01-01':(1,.8),'2025-01-02':(2,.2),'2025-01-03':(3,.4)}
        p = {'2025-01-02':(10,100000.),'2025-01-03':(11,200000.),'2025-01-04':(12,700000.)}
        r = cell.means(c,p)['2025-01']
        self.assertEqual((r['cell_n'],r['salt_n'],r['n']),(3,3,2))
        assert_allclose([r['cell'],r['salt']],[.3,150000.])

    def test_discrete_union_can_refute_convex_overlap(self):
        a = cell.score(dict(early=[0.,2.],late=[1.]))
        self.assertTrue(a['convex_ok'])
        self.assertFalse(a['discrete_ok'])
        self.assertAlmostEqual(a['min_discrete_log'],.5,places=9)
        b = cell.score(dict(early=[0.,.10],late=[.095,.2]))
        self.assertTrue(b['discrete_ok'])
        self.assertEqual(b['exact_count'],1)
        c = cell.score(dict(early=[0.],late=[.07]))
        self.assertFalse(c['convex_ok'])
        self.assertAlmostEqual(c['min_convex_log'],.035,places=12)

    def test_two_engineering_scenarios_have_different_mass_denominators(self):
        spec = cell.plan()['engineering']
        e = cell._engineering_values(spec,[.242568,.248049])
        ng = e['ningguo_design']
        hn = e['hunan_full_cell_spec']
        self.assertAlmostEqual(ng['lfp_g_Wh'],2.336266666666667)
        self.assertAlmostEqual(ng['lfp_g_Ah'],7.476053333333334)
        self.assertAlmostEqual(hn['lfp_g_Ah'],1000./145)
        self.assertAlmostEqual(hn['lfp_g_Wh'],1000./145/3.2)
        self.assertLess(hn['carbonate_sensitivity_kg_kWh'][1],ng['carbonate_sensitivity_kg_kWh'][0])


if __name__ == '__main__':
    main()
