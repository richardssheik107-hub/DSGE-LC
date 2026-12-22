"""The processing allocation cannot be inferred from a changing customer percentage alone."""
import unittest

import numpy as np

from scripts.lc_evidence import toll_choice_read as t


class Ownership(unittest.TestCase):
    def test_sharp_limits(self):
        new,early = np.array([1.,2.,.7]),np.array([2.,.5,.3])
        total = np.array([2.5,.4,.57])
        low,high = t.bounds(total,new,early)
        np.testing.assert_allclose(low,[1.5,0.,0.])
        np.testing.assert_allclose(high,[2.,.4,.3])
        for h in [low,high,(low+high)*.5]:
            self.assertTrue(np.all((h>=0)&(h<=early)&(total-h>=0)&(total-h<=new)))
            d = t.receipt(total,new,early,h,.1,3.,2.5,.4)
            np.testing.assert_allclose(d,3.*(new+early+.1)-.5*total-.4*early)
        with self.assertRaises(ValueError):
            t.bounds(2.02,1.,1.)

    def test_model(self):
        for key,spec in t.a.tc.CASES.items():
            m = t.a.tc.Choice(spec)
            x = np.tile(m.center,(2,1))
            x[:,1] += [.002,-.005]
            y = np.tile(m.positive_anchor,(2,1))
            y[:,0] *= [.999,1.002]
            z = m.recover(x,y,np.zeros((2,3)))
            data = {k:z[k][:,None] for k in t.FIELDS}
            r = t.audit(m,data)
            self.assertLess(r['error']['cash'],1.e-12)
            self.assertEqual(r['alternatives'] is None,not m.flexible)
            if key=='same_all_free':
                self.assertLess(r['technology_deviation'],1.e-12)
                self.assertLess(r['mix_deviation'],1.e-12)
                self.assertGreater(r['max_fraction']-r['min_fraction'],.001)
            data['client'][0] += .0001
            with self.assertRaises(ValueError):
                t.audit(m,data)

    def test_constant_mix_is_not_a_zero_correlation(self):
        rng = np.random.default_rng(202612231251)
        z = {k:np.exp(rng.normal(size=(3,69))*.015) for k in t.pc.KEYS}
        other, _ = t.stats(z,[53,64],False)
        self.assertIn('relative',other['cor'])
        z['q_mica'] = .875*z['q_sc']
        result,rows = t.stats(z,[53,64],True)
        self.assertNotIn('relative',result['cor'])
        self.assertNotIn('relative_q',rows[0])
        self.assertAlmostEqual(other['cor']['pq'],result['cor']['pq'])
        with self.assertRaises(ValueError):
            t.stats(z,[53,64],False)


if __name__=='__main__':
    unittest.main()
