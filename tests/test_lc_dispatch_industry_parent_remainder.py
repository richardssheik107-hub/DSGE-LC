"""Local arithmetic, no archives or tree solves."""
import unittest

import numpy as np

from scripts.lc_evidence import dispatch_industry_parent_remainder as d


class ParentRemainder(unittest.TestCase):
    def test_rowwise_before_peak(self):
        a = np.array([1.,-1.])
        b = np.array([-1.,1.])
        r = d.stats(a,b,np.array([-4.,3.]),.5)
        self.assertEqual(r,dict(initial=1.,final=1.,change=2.,linear=2.,remainder=.5))
        d.validate_stats(r)
        with self.assertRaises(ValueError):
            d.validate_stats(dict(r,linear=4.))

    def test_half_not_double(self):
        for alpha in d.ALPHAS:
            a = np.array([2.])
            dz = np.array([-2.])
            final = a+alpha*dz+.3*alpha**2
            r = d.stats(a,final,dz,alpha)
            self.assertAlmostEqual(r['remainder'],.3*alpha**2)

    def test_fixed_direction(self):
        def row(a,b):
            return dict(raw=dict(parent=dict(initial=a,linear=b)))
        d.same_direction(row(2.,.25),row(2.,.125))
        for changed in (row(1.,.125),row(2.,.25)):
            with self.assertRaises(ValueError):
                d.same_direction(row(2.,.25),changed)

    def test_stop(self):
        def pair(reduced,large):
            return [dict(alpha=a,metric=dict(reduced=r,remainder_at_least_propagated=g))
                    for a,r,g in zip(d.ALPHAS,reduced,large,strict=True)]
        self.assertEqual(d.decision(pair([True,True],[True,True])),'stop')
        self.assertEqual(d.decision(pair([False,False],[False,False])),'stop')
        a = pair([True,False],[False,True])
        self.assertEqual(d.decision(a),'conditional_child3_only')
        with self.assertRaises(ValueError):
            d.decision(a[::-1])
        self.assertEqual(d.decision([a[0],dict(alpha=.5,error='OverflowError')]),'stop_incomplete')

    def test_volume(self):
        v = np.zeros((2,4))
        step = np.array([[1.,1.,2.,3.],[.1,-.1,1.,2.]])
        raw,z = d.proposal(v,step,1.,False,0,1.)
        projected,edit = d.proposal(v,step,1.,True,0,1.)
        np.testing.assert_array_equal(raw,step)
        self.assertEqual((z['changed'],edit['changed']),(0,1))
        np.testing.assert_array_equal(projected[0],[.5,.5,2.,3.])
        self.assertFalse(v.any())
        with self.assertRaises(ValueError):
            d.proposal(v,step,.25,True,0,1.)

    def test_switches(self):
        x,y = [dict(H_I=np.array(a),stock=np.array([1,0,0])) for a in ([1,0,-1],[-1,1,-1])]
        self.assertEqual(d.changes(x,y),dict(H_I=2))

    def test_fixed_address_and_redundant_ledger(self):
        rows = tuple(np.zeros((n,32)) for n in (1,8,64))
        a = dict(raw=rows,scaled=rows,E38=np.zeros(8))
        other = tuple(x.copy() for x in rows)
        other[0][0,9] = .25
        other[2][27,23] = -.5
        other[2][55,2] = 1.
        b = dict(raw=other,scaled=other,E38=np.ones(8)*5.)
        e = d.summary(a,b,a,.5,2.)
        self.assertEqual(e['raw']['parent_E35']['final'],.25)
        self.assertEqual(e['scaled']['grandchild_33_line23']['final'],.5)
        self.assertEqual(e['E38']['per_output']['final'],2.5)
        self.assertEqual(d.metric(e)['final'],1.)


if __name__=='__main__':
    unittest.main()
