from math import exp, log1p
from unittest import TestCase

import numpy as np

from scripts.lc_evidence import dispatch_capacity_joint as job


def _direct(branch, target, stock, ceiling):
    """Probe every interval boundary and interior of the original log tests."""
    def sign(value):
        return int(value>job.EPS)-int(value< -job.EPS)

    points = [0.,ceiling]
    for j,scale in ((1,1.),(2,stock)):
        for level in (target[j]-job.BAND,target[j]+job.BAND,-job.EPS,job.EPS):
            q = scale*(exp(level)-exp(branch[j]))
            if 0.<q<ceiling:
                points.append(q)
    points.sort()
    # Randomized cases avoid classification that depends solely on a shared
    # endpoint. Exact open and closed cases have separate explicit tests.
    points += [(a+b)/2 for a,b in zip(points[:-1],points[1:],strict=True)]
    hits = np.zeros(5,dtype=bool)
    for u in points:
        values = [branch[0],branch[1]+log1p(u/exp(branch[1])),
                  branch[2]+log1p(u/(stock*exp(branch[2]))),branch[3]]
        p,q,i,b = (sign(x)==sign(y) and abs(x-y)<=job.BAND for x,y in zip(values,target,strict=True))
        hits |= [q,i,q and i,p and q and i,p and q and i and b]
    return hits


class CapacityJointTests(TestCase):
    def test_each_independent_margin_can_hit_without_joint_stock(self):
        before = np.zeros((1,4))
        observed = np.array([0.,.10,.10,0.])
        answer = job.support(before,observed,[.4],[np.inf],[False])
        np.testing.assert_array_equal(answer,[[True,True,False,False,False]])

    def test_price_and_basis_are_fixed_and_truth_in_band_is_signed(self):
        before = np.zeros((3,4))
        before[:,0] = [.02,.02,-.001]
        before[:,3] = [.04,.06,.04]
        observed = np.array([.02,log1p(.1),log1p(.1/.5),.04])
        answer = job.support(before,observed,[.5]*3,[.2]*3,[True]*3)
        np.testing.assert_array_equal(answer,[[1,1,1,1,1],[1,1,1,1,0],[1,1,1,0,0]])
        self.assertEqual(answer.dtype,np.dtype(bool))

    def test_closed_upper_endpoint_and_no_addition_baseline(self):
        ceiling = np.expm1(.03-job.BAND)
        observed = np.array([0.,.03,.03,0.])
        answer = job.support(np.zeros((3,4)),observed,[1.]*3,[ceiling,ceiling,np.inf],[True,False,False])
        np.testing.assert_array_equal(answer,[[True]*5,[False]*5,[True]*5])
        observed.fill(0.)
        answer = job.support(np.zeros((2,4)),observed,[1.,1.],[0.,0.],[True,False])
        np.testing.assert_array_equal(answer,[[True]*5,[False]*5])

    def test_sign_boundary_opens_only_for_nonflat_target(self):
        ceiling = np.expm1(job.EPS)
        before = np.zeros((3,4))
        observed = np.array([0.,2*job.EPS,0.,0.])
        answer = job.support(before,observed,[1.,1.,2.],[ceiling,2*ceiling,2*ceiling],[True]*3)
        # For unit prior stock, production must exceed EPS and inventory
        # must stay at most EPS. Doubling prior stock permits a shared u.
        np.testing.assert_array_equal(answer,[[0,1,0,0,0],[1,1,0,0,0],[1,1,1,1,1]])
        before[0,1] = -job.EPS
        observed[1] = -2*job.EPS
        answer = job.support(before[:1],observed,[1.],[np.inf],[True])
        np.testing.assert_array_equal(answer,[[0,1,0,0,0]])

    def test_independent_direct_construction_on_random_short_paths(self):
        rng = np.random.default_rng(662)
        target = np.array([.02,.1,.2,-.01])
        before = rng.normal([.018,.08,.11,-.011],[.01,.025,.06,.009],(81,4))
        old = rng.uniform(.1,.9,len(before))
        cap = rng.uniform(.005,.12,len(before))
        expected = [_direct(row,target,stock,limit) for row,stock,limit in zip(before,old,cap,strict=True)]
        self.assertGreater(sum(e[-1] for e in expected),0)
        np.testing.assert_array_equal(job.support(before,target,old,cap,[True]*len(cap)),expected)

    def test_invalid_opening_caps_and_branch_inputs_are_rejected(self):
        before,truth = np.zeros((2,4)),np.zeros(4)
        for old,ceiling,closed in (([0.,1.],[0.,1.],[True,True]),([1.,1.],[np.nan,1.],[True,True]),
                                   ([1.,1.],[-.01,1.],[False,True]),([1.,1.],[0.,1.],[0,1])):
            with self.subTest(old=old,ceiling=ceiling,closed=closed), self.assertRaises(ValueError):
                job.support(before,truth,old,ceiling,closed)
        with self.assertRaisesRegex(ValueError,'original branch quantities'):
            job.support(before.astype(complex),truth,[1.,1.],[0.,1.],[True,True])
