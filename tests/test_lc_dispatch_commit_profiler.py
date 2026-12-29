import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from scripts.lc_evidence import dispatch_commit_point_summary as m


class Profile(unittest.TestCase):
    def test_pilot_address(self):
        x = m.job.phase_of(['d_8_0_4','d_8_0_1','d_8_1_0','d_1_7_7','e_1_7_7'])
        self.assertEqual([k for k,f in x.items() if f=='pilot'],['d_8_0_1','d_1_7_7','e_1_7_7'])

    def test_log_direction_and_second_forward(self):
        z = dict(P=1.,Q=1.,stock=1.,held1=np.zeros(8),reserve1=np.zeros(8),
                 held2=np.zeros((8,8)),reserve2=np.zeros((8,8)))
        price = np.ones(9)
        price[5] = 1.1
        q = np.ones(9)
        y = np.zeros((2,4))
        y[1,0] = np.log(1.1)
        y[1,3] = 1.
        def test():
            return m.job.market(z,1,4,q,q,price,1.,y)
        self.assertTrue(test()['exact'])
        y[0,3] = 2.e-10
        self.assertFalse(test()['sign'])
        y[0,3] = 0.
        y[1,0] += .0100000001
        self.assertTrue(test()['sign'])
        self.assertFalse(test()['exact'])

    def test_opposite_replay_cannot_mix_witnesses(self):
        a = dict(witness=True,anchored=False,funded=False,strict=True,controls=True,
                 market=dict(distance=.009,sign=True))
        b = dict(a,strict=False,anchored=True,market=dict(distance=.010000001,sign=True))
        self.assertTrue(m.both(a,b)['sign'])
        self.assertFalse(m.both(a,b)['strict'])
        self.assertFalse(m.both(a,b)['anchored'])
        z = m.union([m.both(a,a),m.both(b,b)])
        self.assertTrue(z['strict'] and z['anchored'])
        self.assertFalse(z['funded'])
        self.assertTrue(z['inside'])

    def test_unknown_retained(self):
        a = dict(valid=False,witness=False,strict=False,anchored=False,funded=False)
        e = m.both(a,a)
        self.assertEqual(m.row(dict(A=e,B=e)),[1,0,0,0,0,0,0,0,1])

    def test_one_solver_call_even_if_capped(self):
        p = m.p
        x = np.r_[np.ones(32),0.,1.]
        empty = dict(linear=np.eye(34))
        result = SimpleNamespace(status=9,success=False,message='cap',nit=120,nfev=212,x=x[:-1])
        with patch.object(p,'residual',return_value=[np.array([-.25])]), \
             patch.object(p,'minimize',return_value=result) as solve:
            y,state = p.optimize(empty,x)
        solve.assert_called_once()
        self.assertEqual(solve.call_args.kwargs['options']['maxiter'],120)
        self.assertFalse(state['success'])
        np.testing.assert_array_equal(x,y)

    def test_envelopes_are_not_validation(self):
        a = dict(witness=True,strict=True,anchored=True,funded=True,controls=True,
                 market=dict(distance=.01,sign=True))
        b = dict(a,strict=False,funded=False,market=dict(distance=.010000000000001,sign=True))
        self.assertTrue(m.flags(a)['strict'])
        self.assertFalse(m.flags(b)['strict'])
        self.assertFalse(m.flags(a)['inside'])
        self.assertTrue(m.flags(b)['witness'])


if __name__=='__main__':
    unittest.main()
