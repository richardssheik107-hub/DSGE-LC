"""Portable #786 tests. Synthetic inputs only, no tree solver."""
import itertools
import unittest

import numpy as np

from scripts.lc_evidence import dispatch_spodumene_scope as check


def panel():
    shape = (8,8,3)
    return dict(toll_need=np.full(shape,.06),toll=np.full(shape,.02),
                previous=np.tile([.4,.3,.3],(8,1)),day_ratio=1.,slots=np.full(shape,.33),
                installed=np.full(shape,.5),rates=np.array([[1.2,1.,1.],[1.3,1.,1.]]),
                own=np.full(shape,.4),ore_floor=np.full((8,8,2),.1))


class Scope(unittest.TestCase):
    def test_parent_units(self):
        peaks = dict(route=np.full((8,8),.03),joint=np.full((8,8),.015))
        out = check.rebase(panel(),peaks)
        for k,v in [('gap_vs_parent_line',.10),('joint_gap_vs_parent_line',.05),
                    ('model_regular_relative',1.1),('model_min_installed_share',.72)]:
            np.testing.assert_allclose(out[k],v)
        peaks['route'][2,3] += 1.e-5
        with self.assertRaises(ValueError):
            check.rebase(panel(),peaks)

    def test_partition(self):
        p = panel()
        p['toll'][0,1,0] *= 2.
        x = np.full((8,8),.03)
        with self.assertRaises(ValueError):
            check.rebase(p,dict(route=x,joint=x))

    def test_material(self):
        p = panel()
        self.assertEqual(check.check_ore(p),64)
        # Lower end remains possible, but the upper one is no longer certified.
        p['ore_floor'][7,4,0] = .08
        with self.assertRaises(ValueError):
            check.check_ore(p)

    def test_rounding_corners(self):
        for h in check.WIDTHS:
            result = check.scale(100.,180.,.4,.5,8.,h,np.array([.05,.15]))
            delta,ratio = [],[]
            for i,j,k,l in itertools.product((-1,1),repeat=4):
                a,b = (100.+h*i)/(.4+k*.005),(180.+h*j)/(.5+l*.005)
                delta.append(b-a)
                ratio.append(b/a-1)
            self.assertEqual(result['leaves_uncovered'],1)
            self.assertAlmostEqual(result['min_delta'],min(delta))
            lo,mid,hi = result['conditional_capacity_growth']
            np.testing.assert_allclose([lo,mid,hi],[min(ratio),.44,max(ratio)])

    def test_nonseparation(self):
        with self.assertRaises(ValueError):
            check.scale(100.,115.,.4,.5,8.,.5,np.array([.1]))

    def test_calendar(self):
        self.assertAlmostEqual(check.calendar_line(),12750.*31/365)

    def test_signed_summary(self):
        body = check.read(check.PUBLIC)
        self.assertEqual(check.verify(body),body['fingerprint'])
        self.assertEqual([k['uncovered'] for k in body['comparison'].values()],[48,48])
        body['comparison']['5.0']['uncovered'] = 49
        body['fingerprint'] = check.stamp({k:v for k,v in body.items() if k!='fingerprint'})
        with self.assertRaises(ValueError):
            check.verify(body)


if __name__=='__main__':
    unittest.main()
