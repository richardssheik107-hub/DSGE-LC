"""#972. Portable algebra and calendar checks without private observations."""
from copy import deepcopy
from itertools import product
from unittest import TestCase

import numpy as np

from scripts.lc_evidence import dispatch_support_endpoints as s


class Endpoints(TestCase):
    def test_cumulative_same_direction(self):
        a = np.array([[.05],[.05],[.05]])
        zero = np.zeros((4,1))
        r,free = s.radius(a,a,zero,zero)
        np.testing.assert_allclose(r,.06)
        np.testing.assert_allclose(free,.02)
        a[1] *= -1.
        np.testing.assert_allclose(s.radius(a,a,zero,zero)[0],.02)

    def test_inner_segment_binds(self):
        z = np.array([[-.05],[.09],[-.05]])
        lo = np.array([[0.],[-.01],[-.02],[0.]])
        hi = np.array([[0.],[.02],[.04],[0.]])
        np.testing.assert_allclose(s.radius(z,z,lo,hi)[0],.015)
        np.testing.assert_allclose(s.radius(-z,-z,-hi,-lo)[0],.015)
        with self.assertRaises(ValueError):
            s.radius(z,z,hi,lo)

    def test_interval_exhaustive_lattice(self):
        # All input endpoints are multiples of .02. Search using .005 increments.
        low = np.array([[-.02],[0.],[-.02]])
        high = np.array([[0.],[.02],[0.]])
        for x,y in product((-.08,0.,.08),repeat=2):
            a = np.array([[x],[y]])
            b = a+.02
            r = s.radius(a,b,low,high)[0].item()
            for e in np.arange(21)*.005:
                grid = [np.arange(l-e,u+e+.001,.005) for l,u in zip(low[:,0],high[:,0])]
                i,j,k = np.meshgrid(*grid,indexing='ij')
                if np.any((j-i>=x-.010001)&(j-i<=x+.030001)&(k-j>=y-.010001)&(k-j<=y+.030001)):
                    self.assertAlmostEqual(e,r)
                    break
            else:
                self.fail('Missing lattice witness')

    def test_q_and_stock_must_share_address(self):
        result = s.minima(np.array([[0.,.06],[.04,0.]]))
        self.assertEqual((result['q'],result['stock'],result['joint'],result['given_q']),(0.,0.,.04,.06))
        self.assertIsNone(s.minima(np.array([.05,0.]))['given_q'])
        with self.assertRaises(ValueError):
            s.nested(result,dict(result,joint=.05))

    def test_gap_terminal_and_depth(self):
        self.assertEqual([sum(s.horizon(d)==k for d in s.DAYS) for k in (1,2,3)],[2,3,17])
        for block in (['2025-03','2025-05'],['2026-03','2026-04','2026-05']):
            with self.assertRaises(ValueError):
                s.positions(block)
        a = s.positions(['2026-03','2026-04'])
        np.testing.assert_array_equal(a[0,1],np.arange(4096))
        np.testing.assert_array_equal(a[1,1],np.arange(4096)%64)
        b = s.positions(['2026-02','2026-03','2026-04'])
        np.testing.assert_array_equal(b[1,1],np.arange(4096)//8)
        np.testing.assert_array_equal(b[1,2],np.arange(4096))

    def test_reset_does_not_return_to_abandoned_tree(self):
        block = ['2024-08','2024-09','2024-10']
        trees = {d:[np.full((8**(2+j),2),10*i+j) for j in range(3-i)]
                 for i,d in enumerate(block)}
        result = s.schedules(block,trees)
        expected = [[0,1,2],[0,1,20],[0,10,11],[0,10,20]]
        np.testing.assert_array_equal(result[:,0,:,0],expected)
        self.assertEqual(result.shape,(4,4096,3,2))

    def test_signed_and_unsigned(self):
        z = np.array([[[[.003,-.003],[.003,-.003]]]]*2)
        zero = np.zeros((3,2))
        a = s.assess(z,np.stack([z[0,0]]*2),np.full((2,2),.003),zero,zero)
        self.assertEqual(a['mixed']['signed'],[True,False,False])
        self.assertEqual(a['mixed']['joint'],0.)

    def test_portable_and_tampered(self):
        receipt = s.read(s.PUBLIC)
        s.verify(receipt)
        other = deepcopy(receipt)
        other['results']['3']['full']['steel']['mixed']['zero'][1] = 17
        other['sha'] = s.canonical({k:v for k,v in other.items() if k!='sha'})
        with self.assertRaises(ValueError):
            s.verify(other)
