"""Information restrictions are essential for eliminating the rescheduling date."""
import unittest

import numpy as np

from scripts.lc_evidence import revision_identity as ri


class RevisionIdentityTests(unittest.TestCase):
    def test_report(self):
        rows = ri.validate(ri.read(ri.OUT))['cases']
        full,partial = rows[::2],rows[1::2]
        self.assertEqual([x['index'] for x in full],[116,287,303,305,573,575])
        self.assertEqual(set(x['case']['ratio'] for x in full),{.25,1,4})
        for a,b in zip(full,partial):
            self.assertEqual(b['case'],dict(a['case'],known=[0]))
            self.assertLess(a['position'],1.e-9)
            self.assertGreater(b['position'],1.e-9)
            self.assertGreater(b['goods'],1.e-9)
            self.assertGreater(a['isolated_plan'],1.e-9)
            self.assertGreater(a['level_rule_gap'],1.e-12)
            for r in (a,b):
                for name in ('raw','reduced_raw'):
                    self.assertGreater(r[name]['peak'],1.e-8)
                    self.assertEqual(r[name]['failed'],16)

    def test_square_and_two_envelopes(self):
        rng = np.random.default_rng(5603)
        q,s,r = rng.normal(size=(3,19))
        for h in (.05,.25,1.,4.,9.):
            k = 2.4
            effective = k*h/(1+h)
            a,b,c = ri.breakdown(k,h,q,r,s)
            np.testing.assert_allclose(a-b,c,atol=1.e-13)
            ideal = (q+h*s)/(1+h)
            d,e,f = ri.breakdown(k,h,q,ideal,s)
            np.testing.assert_allclose(d,e,atol=1.e-13)
            np.testing.assert_allclose(f,0.,atol=1.e-13)
            np.testing.assert_allclose(k*(q-ideal),effective*(q-s),atol=1.e-13)
            np.testing.assert_allclose(k*h*(s-ideal),effective*(s-q),atol=1.e-13)

    def test_interim_risk_weights_and_omitted_information(self):
        a,b,c,d = ri.lr.SIGNS.T
        h,k,s = .25,1.7,1.
        q = 1.1+.08*a-.16*b+.02*c
        mu = 1.+.3*b-.1*d
        np.testing.assert_allclose(ri.project(q,s,h,[0,1,2],mu),(q+h*s)/(1+h))
        # Hypothetical binding collateral can feed the omitted fourth sign into output.
        affected = q+.03*d
        r = ri.project(affected,s,h,[0,1,2],mu)
        self.assertGreater(max(abs(r-(affected+h*s)/(1+h))),.01)
        projected = ri.project(q,s,h,[0],mu)
        self.assertGreater(max(abs(projected-ri.project(q,s,h,[0]))),.01)
        for j in (-1.,1.):
            index = (a==j)
            weighted = mu[index]*((1+h)*projected[index]-q[index]-h*s)
            self.assertAlmostEqual(weighted.mean(),0.)
        t = ri.project(q,s,h,[0])
        _,_,extra = ri.breakdown(k,h,q,t,s)
        self.assertAlmostEqual(extra.mean(),k*(.16**2+.02**2)/(2*(1+h)))

    def test_inconsistent_report_is_rejected(self):
        for i,name,x in [(0,'controls',.001),(0,'slack_floor',-.1),(1,'cost_loss',0.)]:
            v = ri.read(ri.OUT)
            v['cases'][i][name] = x
            with self.assertRaises(ValueError):
                ri.validate(v)


if __name__=='__main__':
    unittest.main()
