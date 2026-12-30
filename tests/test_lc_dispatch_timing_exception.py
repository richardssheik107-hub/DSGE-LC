"""#964. Independent timing, address expansion, and financial rejection."""
from copy import deepcopy
from unittest import TestCase
import numpy as np

from scripts.lc_evidence import dispatch_timing_exception as d


class TimingException(TestCase):
    def test_single_installment(self):
        e = np.repeat([-1.,1.],8)
        u = .2*e[1::2]
        state = np.zeros((1,27))
        state[0,[0,23]] = [.6,.4]
        for j in range(4):
            base = np.zeros((8**j,8,27))
            base[:,:,23] = .8*state[:,0,None]
            base[:,:,0] = base[:,:,23]+u
            full = d.trial.transfer(base.copy(),j,u,.5)
            known,actual = d.split(state,.2,e,j)
            np.testing.assert_allclose(full[:,:,0],actual[:,1::2],rtol=0,atol=1e-15)
            np.testing.assert_allclose(full[:,:,23],np.repeat(known[:,None],8,axis=1),rtol=0,atol=1e-15)
            np.testing.assert_array_equal(full[:,:,24],0.)
            np.testing.assert_array_equal(d.trial.transfer(base.copy(),j,u,0.),base)
            if j>=2:
                np.testing.assert_array_equal(full,base)
            state = full.reshape(-1,27)

    def test_preserve_complex_seed_order(self):
        u = np.repeat([-.15,.15],4)
        y = np.full((8*60,8,27),1j*1e-25,dtype=complex)
        out = d.trial.transfer(y.copy(),1,u,.5)
        np.testing.assert_array_equal(out.imag,y.imag)
        np.testing.assert_array_equal(out[:,:,0].real,np.repeat(u,60*8).reshape(-1,8)*.5)
        np.testing.assert_array_equal(out[:,:,23],out[:,:,0])
        np.testing.assert_array_equal(out[:,:,[1,2,24]],y[:,:,[1,2,24]])

    def test_reject_partial_level_or_other_fraction(self):
        y = np.zeros((7,8,27))
        for level,theta in [(1,.5),(0,.2),(4,0.)]:
            with self.assertRaises(ValueError):
                d.trial.transfer(y,level,np.ones(8),theta)

    def test_signed_endpoint(self):
        r = d.read(d.PUBLIC)
        self.assertEqual(d.verify(r),dict(numerical=True,financial=False,decision='stop'))
        r['financial'] = True
        with self.assertRaises(ValueError):
            d.verify(r)

    def test_preserve_failed_support_and_missing_score(self):
        for path,value in [(('scores',),{}),(('trigger',),False),(('raw',),1.1e-8),
                           (('books',1,'layers','opening_two','support'),1),
                           (('books',0,'layers','exit_two','support'),7),
                           (('observations','log_stock','agreement'),7)]:
            r = deepcopy(d.read(d.PUBLIC)['result'])
            loc = r
            for key in path[:-1]:
                loc = loc[key]
            loc[path[-1]] = value
            with self.assertRaises(ValueError):
                d.validate(r)
