"""Cross-check the data scale and envelope without licensing the private quotes."""
import unittest
from unittest.mock import patch

import numpy as np

from scripts.lc_evidence import emp_costscale as m


class CostScaling(unittest.TestCase):
    def test_settings(self):
        dates = m.months(*m.PLAN['period'])+m.months(*m.PLAN['followup'])
        v = np.linspace(-.3,.4,35)**2
        data = [dict(month=month,sc6_cny_t=5.*(i+1)*np.exp(v[i]),cpi=i+1,
                     cost_spodumene_cny_t=2.*(i+1)*np.exp(v[i]),
                     cost_lepidolite_cny_t=3.*(i+1)*np.exp(v[i]))
                for i,month in enumerate(dates)]
        with patch.object(m.S.cal,'source',return_value=data):
            a,rows = m.scales(None)
        self.assertEqual(len(rows),136)
        w = np.diff(v)+.25*v[:-1]
        w -= w[:17].mean()
        for field in m.PLAN['sources'][1:]:
            self.assertAlmostEqual(a[field]['sigma'],np.linalg.norm(w[:17])/4)
            self.assertAlmostEqual(a[field]['later_rms'],np.linalg.norm(w[17:])/np.sqrt(17))
            np.testing.assert_allclose([r['innovation'] for r in rows if r['field']==field],w,atol=1.e-13)

    def test_reconciliation(self):
        v = m.validate(m.read(m.OUT))
        self.assertEqual(v['failures'],0)
        self.assertEqual(len({(r['incidence'],r['field'],r['index']) for r in v['solutions']}),40)
        for r in v['solutions']:
            self.assertTrue(r['active'] and r['success'])
            self.assertAlmostEqual(r['bound'],abs(r['cost_loading'])+r['remaining'])
            self.assertLessEqual(r['price_sd'],r['bound']+1.e-14)
            self.assertAlmostEqual(sum(r['positions']),0.,places=7)
        self.assertGreater(min(r['min_all'] for r in v['comparison']),7.)
        self.assertEqual(min(r['original']['extended'] for r in v['comparison']),19)

    def test_isolation(self):
        original = m.s.Local(0)
        for name in m.PLAN['scenarios']:
            scenario = m.Stress(0,name,.156)
            self.assertAlmostEqual(scenario.p.shock_scales[1],.156)
            self.assertAlmostEqual(m.s.Local(0).p.shock_scales[1],.01)
            np.testing.assert_allclose(scenario.shock[:,[0,2,3]],original.shock[:,[0,2,3]])
            np.testing.assert_allclose(scenario.shock[:,1],original.shock[:,1]*15.6)
