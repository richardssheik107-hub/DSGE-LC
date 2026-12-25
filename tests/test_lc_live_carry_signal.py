import unittest
from copy import deepcopy

import numpy as np

from scripts.lc_evidence import live_carry_signal as a


class Paired(unittest.TestCase):
    def test_original_law_and_measurement(self):
        x = np.tile(np.array([[-1., 1.], [1., -1.]]), (8,1))
        w = a.normalized(np.array([1.,0.]),x,np.ones(2))
        np.testing.assert_allclose(w[0],1./16.)
        np.testing.assert_allclose(w[2],w[0])
        np.testing.assert_allclose(w[1],w[3])
        self.assertGreater(w[1,1],w[1,0])

    def test_signal_order(self):
        y = np.arange(1.,57.).reshape(14,4)
        b = np.zeros((14,4,4))
        b[:,1] = y
        b[:,3] = y
        g = a.gains(y,b)
        np.testing.assert_allclose(g['demand'],1.)
        np.testing.assert_allclose(g['cost'],0.)
        self.assertEqual(g['joint_omit'],14)

    def test_prices_and_stock(self):
        x = a.objective(np.array([[1.,3.,2.,1.]]),np.array([[2.,3.,1.,3.]]))
        np.testing.assert_allclose(x[0],[np.log(2.),0.,np.log(.5),np.log(1.5),1./3])

    def test_must_include_all_groups(self):
        d = deepcopy(a.validate(a.read(a.OUT)))
        d['cases'][0]['groups'].pop()
        with self.assertRaises(ValueError):
            a.validate(d)
