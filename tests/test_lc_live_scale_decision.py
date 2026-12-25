import unittest
from copy import deepcopy
import numpy as np

from scripts.lc_evidence import live_scale_decision as s


class ScaleTiming(unittest.TestCase):
    def test_earlier_series_only(self):
        q = np.ones((24,3))*np.exp(.02*np.arange(24))[:,None]
        u = .5*np.ones_like(q)
        ix = np.arange(14,24)
        b,w,x = s.trailing(q,u,ix)
        np.testing.assert_allclose(b,.02)
        np.testing.assert_allclose(x,.02)
        self.assertTrue(np.all((w[0]<b)&(w[1]>b)))
        for j,i in enumerate(ix):
            changed = q.copy()
            changed[i-1:] *= 3.
            self.assertEqual(s.trailing(changed,u,ix)[0][j],b[j])

    def test_alternative_assignments(self):
        q = .08
        self.assertEqual(s.assign('capital_plan',q,.1,.03),(.03,q,0.))
        self.assertEqual(s.assign('capital_only',q,.1,.03),(.03,0.,0.))
        self.assertEqual(s.assign('plan_only',q,.1,.03),(0.,q,0.))
        for k in ['fixed_outside','rolling_outside']:
            g,h,f = s.assign(k,q,.1,.03)
            self.assertAlmostEqual(h+f,q)
            self.assertEqual(g,0.)

    def test_target_count(self):
        d = s.validate(s.read(s.OUT))
        bad = deepcopy(d)
        bad['cases'][1]['tests']['capital_only']['checked'] += 1
        with self.assertRaises(ValueError):
            s.validate(bad)
