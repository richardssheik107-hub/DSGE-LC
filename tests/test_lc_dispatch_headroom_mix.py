from unittest import TestCase

import numpy as np
from scipy.optimize import linprog

from scripts.lc_evidence import dispatch_headroom_mix as job


def separate_lp(lo, hi, t, u, r, c, w, B, mix):
    """Keep q and a in a four-variable LP and impose the two headrooms separately."""
    eye = np.eye(3)
    production = np.column_stack((eye,-mix))
    A = np.vstack((-production,production,production,
                   np.column_stack((np.zeros((3,3)),mix)),[-1.,-1.,-1.,0.]))
    limits = np.r_[-t,t+u,t+r,w,-B]
    result = linprog([0.,0.,0.,1.],A_ub=A,b_ub=limits,bounds=[*zip(lo,hi,strict=True),(0.,c)],
                     method='highs-ds',options=dict(primal_feasibility_tolerance=1.e-10,
                                                    dual_feasibility_tolerance=1.e-10))
    if result.status==2:
        return None
    if not result.success:
        raise AssertionError(result.message)
    return float(result.x[-1])


class FixedMixTests(TestCase):
    def fixture(self, **updates):
        return dict(dict(lo=[1.,1.,1.],hi=[2.,10.,10.],t=[1.,1.,1.],u=[.9,0.,0.],
                         r=[1.,0.,0.],c=2.,w=[1.,1.,1.],B=4.65,mix=[.5,.3,.2]),**updates)

    def test_route_saturation_changes_the_aggregate_slope(self):
        self.assertAlmostEqual(job.project(**self.fixture()),1.3)
        self.assertEqual(job.project(**self.fixture(B=3.)),0.)
        self.assertIsNone(job.project(**self.fixture(B=5.01)))
        self.assertIsNone(job.project(**self.fixture(c=1.25)))
        self.assertIsNone(job.project(**self.fixture(w=[.6,1.,1.])))

    def test_fixed_mix_and_inverted_output_can_be_infeasible(self):
        self.assertIsNone(job.project(**self.fixture(B=0.,hi=[2.,1.,10.],lo=[2.,1.,1.],
                                                     u=[0.,0.,0.],r=[0.,0.,0.])))
        self.assertIsNone(job.project(**self.fixture(hi=[.99,10.,10.])))
        self.assertIsNone(job.project(**self.fixture(r=[.1,0.,0.],c=1.5)))

    def test_dyadic_boundary_and_one_ulp_infeasibility(self):
        args = self.fixture(t=[1.,1.,1.],mix=[.5,.25,.25],hi=[1.5,1.25,1.25],
                            u=[0.,0.,0.],r=[0.,0.,0.],c=1.,w=[.5,.25,.25],B=4.)
        self.assertEqual(job.project(**args),1.)
        self.assertIsNone(job.project(**dict(args,B=np.nextafter(4.,np.inf))))
        self.assertIsNone(job.project(**dict(args,c=np.nextafter(1.,0.))))

    def test_against_independent_lp_on_synthetic_routes(self):
        rng = np.random.default_rng(709)
        counts = [0,0]
        for _ in range(48):
            t = rng.uniform(.3,1.8,3)
            lo = t+rng.uniform(-.2,.3,3)
            hi = lo+rng.uniform(.2,1.,3)
            u,r = rng.uniform(.05,1.,(2,3))
            w = rng.uniform(.05,1.,3)
            mix = rng.dirichlet([3.,2.,2.])
            c = rng.uniform(.05,2.)
            B = rng.uniform(lo.sum(),hi.sum()+.1)
            args = (lo,hi,t,u,r,c,w,B,mix)
            observed = job.project(*args)
            expected = separate_lp(*args)
            counts[int(expected is not None)] += 1
            if expected is None:
                self.assertIsNone(observed)
            else:
                self.assertAlmostEqual(observed,expected,places=10)
        self.assertTrue(all(n>0 for n in counts))

    def test_invalid_mix_or_native_inputs_are_rejected(self):
        for bad in (dict(mix=[.5,.3,.3]),dict(mix=[.7,.3,0.]),dict(w=[-.01,1.,1.]),dict(B=True),
                    dict(r=[0.,0.,np.inf]),dict(c=[2.])):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                job.project(**self.fixture(**bad))
