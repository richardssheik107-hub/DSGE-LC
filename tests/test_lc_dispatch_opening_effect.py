from itertools import product
import unittest

import numpy as np

from scripts.lc_evidence import dispatch_opening_effect as m


class Geometry(unittest.TestCase):
    def test_common(self):
        a = np.array([[.02,.08,.05,.05,1.],[.08,.02,.05,.05,1.]])
        self.assertEqual(m.common(a,np.full(4,.05)),(True,True))
        self.assertEqual(m.common(a,np.array([.02,.02,.05,.05])),(True,False))

    def test_exact_zero_and_open_face(self):
        y = np.array([0.,.001,.03,.15])
        a = np.array([[0.,0.,.03,.15,1.],[.004,.004,.03,.15,1.]])
        self.assertEqual(m.common(a,y),(False,False))
        a[0,0] = -.004
        self.assertEqual(m.common(a,y),(True,True))

    def test_polygon(self):
        outcomes = np.column_stack((m.BOX,np.ones((4,3))))
        for point in product((-.5,0.,.5),repeat=2):
            self.assertEqual(m.common(outcomes,np.array([*point,1.,1.])),(True,True))
        self.assertEqual(m.common(outcomes,np.array([1.5,.03,1.,1.])),(True,False))

    def test_exact_envelope(self):
        r = np.random.default_rng(779)
        x,y = r.normal(size=(2,5))
        p = r.normal(size=(5,4))
        all_values = [m.covariance(x,y-v) for v in product(*p)]
        np.testing.assert_allclose(m.bound(x,y,p),[min(all_values),max(all_values)],atol=1.e-10)
        self.assertEqual(m.bound(x*0.,y,p),[0.,0.])

    def test_pilot_and_receipt(self):
        body = m.read(m.PUBLIC)
        self.assertTrue(m.verify(body)['pilot']['representative'])
        body['groups']['all']['quote']['cov']=1.e9
        with self.assertRaises(ValueError):
            m.verify(body)

    def test_rare_sign_changes(self):
        mean = np.ones((3,5))
        vertices = np.repeat(mean[:,None],2,axis=1)
        vertices[1,1,3] = -1.
        vertices[2,0,4] = -1.
        changes,turn = m.movement(vertices,mean)
        self.assertEqual(turn.sum(),1)
        self.assertEqual(changes.max(),2.)
