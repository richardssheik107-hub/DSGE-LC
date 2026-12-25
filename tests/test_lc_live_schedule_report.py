import unittest
from copy import deepcopy
import numpy as np
from scripts.lc_evidence import live_schedule_report as a


class Plans(unittest.TestCase):
    def test_inheritance(self):
        y = np.arange(1.,28.)
        z = a.model.inherit(y,1.33)
        self.assertEqual(z[17],1.33*y[4])
        self.assertEqual(np.flatnonzero(y!=z).tolist(),[17])
        with self.assertRaises(ValueError):
            a.model.inherit(y,0.)

    def test_no_signal_basis(self):
        z = np.array([5.,1.,1.,6.,2.,0.])
        x = a.effects(np.tile(z,(2,1)),z)
        np.testing.assert_allclose(x[:,:3],0.)
        np.testing.assert_allclose(x[:,3],np.log(6./5.))

    def test_all_realizations(self):
        r = a.validate(a.read(a.OUT))
        self.assertGreaterEqual(len(r['runs']),4)
        for v in r['runs']:
            self.assertEqual(len(v['rows']),23)
            if v['complete']:
                self.assertEqual(sorted(a['n'] for a in v['scores']),[3,9,13,15,22,22,22,22,23])
                self.assertTrue(all(p['verified'] for p in v['rows']))
        b = deepcopy(r)
        b['runs'][0]['rows'].pop()
        with self.assertRaises(ValueError):
            a.validate(b)
