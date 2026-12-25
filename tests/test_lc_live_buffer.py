import unittest
import numpy as np
from scripts.lc_evidence import live_buffer as b,live_buffer_stats as s


class BufferTests(unittest.TestCase):
    def test_nonzero_fee_budget(self):
        m = b.Buffer(0,'primary',4)
        x,h = m.center[None].copy(),np.zeros((1,3))
        y = m.positive_anchor[None].copy()
        y[:,-1] *= 1.01
        z = m.recover(x,y,h)
        e,slack = b.ledger_check(m,x,z)
        self.assertGreater(z['handling'][0],1e-6)
        self.assertGreater(slack,0.)
        # The raw budget ledger must reconcile even off the equilibrium allocation.
        self.assertLess(np.max(abs(e[:,:-5-4])),1e-11)
        self.assertLess(abs(e[0,-1]),1e-13)
        self.assertGreater(z['ds'][0],z['use'][0])
        np.testing.assert_equal(m.successors(x,z)[0,:,-1],z['down'][0])

    def test_raw_derivative(self):
        m = b.Buffer(0,'total',1)
        x = m.center[None].copy()
        h = np.zeros((1,3))
        y = m.positive_anchor[None].copy()
        y[:,-1] *= 1.02
        z = m.recover(x,y,h)
        after = m.successors(x,z)[:,0]
        v = m.recover(after,m.positive_anchor[None],h)
        f = {k:a[:,None] for k,a in v.items()}
        actual = m.conditions(x,z,f,False,np.ones(1))[-1]
        def loss(shift):
            def flow(a,opening,closing):
                revenue = a['pb']*a['yb']*((a['ds']+opening-closing)/a['use'])**m.p.alpha_s
                return .5*m.K*(closing-opening)**2-revenue*(closing/a['down'])**m.kappa
            return (flow(z,x[:,-1],z['down']+shift)+m.p.beta*
                    flow(v,z['down']+shift,v['down']))[0]
        self.assertAlmostEqual(loss(1j*1e-24).imag/1e-24,actual,places=11)

    def test_variance(self):
        rng = np.random.default_rng(456)
        z = dict(T=np.diag([.2,.9]),W=np.eye(2),M=rng.normal(size=(18,2)))
        a = s.target(z)
        z['M'][17] *= 3.
        self.assertAlmostEqual(s.target(z),3*a,places=10)
        self.assertEqual(s.classify(1.,[.5,2.,3.]),0)

    def test_public(self):
        r = s.validate(s.read(s.OUT))
        self.assertEqual(len(r['ranking']),12)
