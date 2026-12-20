"""Contracts for the separate E15 / E16 and activation audit."""
import unittest
import numpy as np

from scripts.lc_evidence import line_review as review


class LineReviewTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.v = review.read(review.OUT)

    def test_report_and_retained_failures(self):
        report = review.validate(self.v)
        self.assertEqual(len(report['cases']),12)
        self.assertEqual(sum(r['failures'] for r in report['cases']),192)
        self.assertTrue(all(c['peak']>1.e-8 for c in report['cases']))
        self.assertEqual(set(c['design']['elasticity'] for c in report['cases']),{.25,.5,.75})
        self.assertEqual({r['design'].get('project') for r in report['cases']},
                         {None,0,.25,1,4})

    def test_static_duality_off_anchor(self):
        for lam in [.25,.5,.75]:
            d = dict(a=.8/(3-lam),nu=2.,l=lam,chi=0.)
            for q,k in [(1.,2.3),(.55,.82)]:
                a = k*(q/k)**lam
                g,mc,entry,rent,change = review.line_partials(d,q,k,a,.8*a)
                self.assertAlmostEqual(g,.8*q**3/(3*k**2))
                self.assertAlmostEqual(mc,.8*(q/k)**2)
                self.assertAlmostEqual(rent,2*g/k)
                self.assertAlmostEqual(entry,0.)
                self.assertEqual(change,0.)
                self.assertLess(g,review.congestion(d,q,k,.99*a,a))

    def test_switch_cost_has_capacity_denominator(self):
        d = dict(a=.32,nu=2.,l=.5,chi=3.)
        point = (.6,1.4,.91,.83)
        q,k,a,old = point
        delta = np.subtract(review.line_partials(d,*point),
                            review.line_partials(dict(d,chi=0.),*point))
        h = d['chi']*(a-old)/k
        np.testing.assert_allclose(delta,[h*(a-old)/2,0.,h,h*(a-old)/(2*k),h],atol=1.e-14)

    def test_project_impulse(self):
        case = list(review.starts.designs())[34]
        m = review.starts.Starts(case)
        self.assertLess(review.commissioning(m,{'holdings':np.zeros(3)}),1.e-10)
        self.assertLess(review.static(m,case)['coefficient'],1.e-12)

    def test_envelope_signs_randomized(self):
        # Unrestricted, off-equilibrium W and nonconstant discount weights.
        rng = np.random.default_rng(521)
        a,b = rng.random(7), rng.random((7,5))
        j0,prev,omega,rho = .14,.15,.05,13.
        j1,j2 = rng.random(7),rng.random((7,5))
        first,last,tail = rng.normal(size=(3,7,5))
        r = rho*(j0-prev)-np.mean(a*last[:,0])
        r1 = last[:,0]+omega*j1-rho*(j1-j0)-np.mean(b*first,axis=1)
        r2 = first+omega*j2-tail
        nested = r+np.mean(a*r1)+np.mean(a[:,None]*b*r2)
        expanded = (rho*(j0-prev)+np.mean(a*(omega*j1-rho*(j1-j0)))
                    +np.mean(a[:,None]*b*(omega*j2-tail)))
        self.assertAlmostEqual(nested,expanded)
        self.assertGreater(abs(np.mean(a*rho*(j1-j0))),1.e-4)

    def test_wrong_envelope_rejected(self):
        changed = review.read(review.OUT)
        changed['cases'][0]['deep']['elimination'] = 1.e-7
        with self.assertRaises(ValueError):
            review.validate(changed)

    def test_lost_term_vs_zero_cost(self):
        for c in self.v['cases']:
            wrong = c['deep']['lost_or_twice']
            if c['design'].get('project',0)>0:
                self.assertGreater(wrong,1.e-6)
            else:
                self.assertEqual(wrong,0.)
            self.assertLess(c['deep']['elimination'],1.e-10)
            self.assertGreater(c['deep']['expanded_E16'],1.e-8)


if __name__=='__main__':
    unittest.main()
