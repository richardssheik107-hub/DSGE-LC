"""Check capacity support without using the saved optimizer witnesses."""
import unittest

import numpy as np

from scripts.lc_evidence import feed_routing as rt
from scripts.lc_evidence.record import read


def physical(a, forcing, matrices, decoder, native):
    """Stack dated equations; directly perturb the reported allocation levels."""
    m = a.m
    e = 1.e-24
    count = forcing.shape[1]
    rhs = np.zeros((69,a.width,count))
    if native:
        rhs[0,:3,:3] = np.diag(m.p.shock_scales[:3]/m.scale[:3])
    shocks = forcing.transpose(0,2,1)
    rhs[1:,:m.ns] = matrices['td'] @ shocks[:-1]
    rhs[:-1,m.ns:] = -matrices['fd'] @ shocks[:-1]-matrices['fdp'] @ shocks[1:]
    seq = a.factor(68).solve(rhs.reshape(-1,count)).reshape(rhs.shape).transpose(0,2,1)
    d = 1j*e*forcing.reshape(-1,forcing.shape[2])
    _, z = decoder(a, 1j*e*seq.reshape(-1,a.width), d)
    result = dict(inventory=z['inv'])
    for i, tag in enumerate(rt.ROUTES):
        active = z['a_'+tag]
        available = z['capacity'] * (np.exp(-d[:,i]) if native else 1.)
        # Recover the dedicated share from the anchored processing flow,
        # rather than using the fraction needed in stock this month.
        reserved = a.anchor['toll_'+tag][0]/a.anchor['q_'+tag][0]
        own = z['q_'+tag]-z['toll_'+tag]
        actual = z['feed_'+tag]*reserved
        result['idle_'+tag] = available-active
        result['toll_'+tag] = actual-z['toll_'+tag]
        result['own_'+tag] = z['feed_'+tag]-actual-own
        result['full_toll_'+tag] = actual*available/active-z['toll_'+tag]
    return {k:t.reshape(69,count) for k,t in result.items()}, e


class RoutingCheck(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ref = rt.validate(read(rt.OUT))['cases']
        cls.scale = read(rt.sc.OUT)
        cls.stage = read(rt.st.OUT)
        cls.market, cls.src, _ = rt.ff.sources()

    def test_slacks(self):
        for cell, case in self.ref.items():
            name,w,_ = cell.split('/')
            a = rt.fr.fa.Access(*rt.fr.CASES[name])
            t = case['technology']
            self.assertAlmostEqual(t['usable'], a.m.usable)
            self.assertAlmostEqual(t['dedicated'], a.m.ded)
            np.testing.assert_allclose(t['mix'], a.m.mix)
            old, e = physical(a, np.delete(rt.fr.forcing(),3,axis=1),
                              rt.fr.derivatives(a), rt.fr.decode, True)
            new, _ = physical(a, rt.st.calendar(), rt.st.derivatives(a), rt.st.decode, False)
            hi = rt.sc.qa.PERIODS[w][1]
            for tag, earlier in old.items():
                z = np.column_stack([earlier, new[tag]])
                np.testing.assert_allclose(z.real, t['anchor'][tag], atol=1.e-12, rtol=0.)
                self.assertGreater(z.real.min(), 0.)
                rel = np.imag(z[:hi])/e/z[:hi].real
                bound = np.abs(rel).sum(0)**2
                np.testing.assert_allclose(bound, case['terms'][tag], atol=1.e-11, rtol=1.e-8)

    def test_output_variance_alone(self):
        # Simpler than the full LP: check a single affine minorant against
        # each column. This is a support statement, not a probability.
        self.assertEqual(len(self.ref), 2)
        for cell, case in self.ref.items():
            name,w,label = cell.split('/')
            self.assertEqual((w,label), ('short','0.05'))
            g,t = rt.sc.data(name, w, self.stage, self.market, self.src)
            q = g[:,1]/(g[:,0]*t[1])-1.
            for tag in rt.ROUTES:
                c = self.scale['price_variance'][w]*np.array(case['terms']['toll_'+tag])/g[:,0]
                self.assertEqual(len(c), 99)
                intercept = min(c-2.*q)
                self.assertGreater(intercept, 1.236)
                self.assertGreater(intercept-2.*float(label), 1.)
            self.assertAlmostEqual(case['bounds']['joint']['ratio'], 1.57591097677, places=8)
            for cap, book in case['witnesses'].items():
                self.assertLess(book['inventory'], 1.)
                self.assertGreater(max(book['toll_'+r] for r in rt.ROUTES), 1.)
                self.assertLess(max(book['full_toll_'+r] for r in rt.ROUTES), 1.)


if __name__ == '__main__':
    unittest.main()
