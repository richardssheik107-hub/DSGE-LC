"""Independent net-balance subspace and zero-quantity allocation checks."""
import unittest

import numpy as np
from scipy.linalg import null_space

from scripts.lc_evidence import neutral_routing as nr
from scripts.lc_evidence.record import read

fr = nr.fr


def stacked(a):
    # Start from all five unconstrained one-month messages, imposing
    # conservation only after solving for the five responses.
    m = a.m
    j = fr.derivatives(a)
    b = np.zeros((69,a.width,5))
    b[0,m.ns:] = -j['fd']
    b[1,:m.ns] = j['td']
    u = a.factor(68).solve(b.reshape(-1,5)).reshape(b.shape)
    obs = np.einsum('ij,tjk->tik',j['obs'][:,:a.width],u)
    obs[0] += j['obs'][:,a.width:]
    balance = np.zeros((2,5))
    balance[0,:3] = m.shares
    balance[1,3:] = m.feed0
    kernel = null_space(balance)
    full = obs[:,[0,1,4],:].reshape(-1,5)
    return u,obs,full,kernel


class NeutralCheck(unittest.TestCase):
    def test_scope(self):
        v = nr.validate(read(nr.OUT))
        self.assertEqual(len(v['cases']),16)
        self.assertEqual(sum(x['rank']==2 for x in v['cases'].values()),4)
        for rec in v['cases'].values():
            self.assertLess(rec['errors']['raw'],1.e-9)
            if rec['rank']==2:
                a,b = rec['finite']
                self.assertTrue(3.95 < b['extra_cost_per_unit']/a['extra_cost_per_unit'] < 4.05)

    def test_orthogonal_parameterization(self):
        ref = read(nr.OUT)
        for key in [k for k in fr.CASES if 'peak_4_joint_' in k]:
            rec = ref['cases'][key]
            a = fr.fa.Access(*fr.CASES[key])
            u,obs,full,kernel = stacked(a)
            M = full@kernel
            self.assertEqual(np.linalg.matrix_rank(M,1.e-9),rec['rank'])
            q = np.array(rec['signal'])
            y = obs@q
            np.testing.assert_allclose(y[0],rec['initial'],atol=1.e-10)
            np.testing.assert_allclose(abs(y).max(0),rec['peak'],atol=1.e-10)
            if rec['rank']==2:
                direction = kernel@null_space(M,rcond=1.e-9)
                self.assertEqual(direction.shape,(5,1))
                np.testing.assert_allclose(direction[:,0]/direction[3,0],q,atol=1.e-10)
                np.testing.assert_allclose((u@q)[:,:-2],0.,atol=1.e-10)
                np.testing.assert_allclose(y[1:],0.,atol=1.e-10)

    def test_raw_allocation(self):
        # Impose the *analytic* candidate, not computed control responses.
        # Check both a current surprise and a one-period advance announcement.
        a = fr.fa.Access(*fr.CASES['same_all_peak_4_joint_direct'])
        m = a.m
        signal = nr.mode(a)
        d = signal[3:]
        k = 1.e-24
        controls = np.zeros((1,a.width))
        rates = -d/(m.slopes[:2]/m.kR+1./m.r0)
        controls[0,-2:] = rates/m.r0+d
        current = fr.decode(a,1j*k*controls,1j*k*signal[None])
        normal = fr.decode(a,np.zeros_like(controls,dtype=complex),np.zeros((1,5),dtype=complex))
        for (x,z),(_,f) in [(current,normal),(normal,current)]:
            terms = m.conditions(x,z,{key:value[:,None] for key,value in f.items()},False,np.ones(1))
            np.testing.assert_allclose(terms.imag/k,0.,atol=1.e-11)
            np.testing.assert_allclose(a.transition(x,z).imag/k,0.,atol=1.e-11)
        moved = np.array([current[1]['q_'+tag].imag[0]/k for tag in fr.on.ROUTES])
        self.assertLess(moved[0],0.)
        self.assertAlmostEqual(moved[0],-moved[1],places=12)
        self.assertAlmostEqual(moved[2],0.,places=12)
        np.testing.assert_allclose(current[1]['next_bonds'].imag/k,0.,atol=1.e-11)
        # Original direct decoding should agree with independently formed controls.
        v,y = nr.response(a)
        np.testing.assert_allclose(v[0],controls[0],atol=1.e-10)
        np.testing.assert_allclose(v[1:],0.,atol=1.e-10)
        np.testing.assert_allclose(y[:,[0,1,4]],0.,atol=1.e-10)


if __name__=='__main__':
    unittest.main()
