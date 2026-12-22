"""A staged shock remains one innovation. Verify its second installment independently."""
import unittest

import numpy as np

from scripts.lc_evidence import queued_revision as qr

qa,qp = qr.qa,qr.qp


class Release(unittest.TestCase):
    def test_tapes(self):
        rng = np.random.default_rng(401)
        eps = rng.integers(0,16,size=20)
        u = qr.isolated()
        for name in ['same_all_front_all_sum','214_buffer_back_all_energy','214_buffer_equal_locked_energy']:
            spec = qr.CASES[name]
            m = u.Queued(spec)
            x = m.center[None,:].copy()
            w = np.array(qp.mn.ARRIVALS[spec['arrival']],dtype=float)
            w /= w.sum() if spec['norm']=='sum' else np.linalg.norm(w)
            gap = 0.
            lag = 0.
            for k in eps:
                z = m.recover(x,m.positive_anchor[None],np.zeros((1,3)))
                x = m.successors(x,z)[:,k]
                v = m.eps[k,0]*m.primitive[0]
                gap = gap*m.p.shock_persistence[0]+lag*w[1]+v*w[0]
                lag = v
                self.assertAlmostEqual(x[0,0],gap,places=13)
                self.assertAlmostEqual(x[0,0]-x[0,21],v*w[0],places=13)

    def test_full_information_only(self):
        m = qr.isolated().Queued(qr.CASES['same_all_front_all_energy'])
        x = m.center[None]
        sample = dict(q=np.array([.205]))
        target,err = qr.checks(m,x,sample)
        self.assertAlmostEqual(err[0],0.,places=13)
        self.assertEqual(target[0],(x[0,17]+.205)/2)
        self.assertEqual(m.k,.5*m.k_contract)
        self.assertTrue(all(v['revision']!='order' for v in qr.CASES.values()))

    def test_against_queue_schur_and_unreduced_cost(self):
        for mod,key in [(qa,'214_buffer_back_1'),(qr,'same_all_front_all_energy')]:
            e = (qp if mod is qa else qr.isolated()).engine(key)
            e.check_keys(4)
            obj = e.Jets()
            obj.extend()
            obj.extend()
            m = obj.policy
            e.prepare(m)
            x = m.base[None]+np.pad(m.eps*np.array(m.p.shock_scales),((0,0),(0,m.ns-4)))
            f = qp.frozen_class(e)(m,False)
            audit = mod.driver().au.replay().au
            z = list(audit.audit(m,x,f))
            self.assertEqual(len(z),16)
            self.assertLess(max(r['peak'] for r in z),2.e-6)
            for r in z:
                self.assertLess(max(abs(r['raw'][k]) for k in ['known','arrival','innovation']),1.e-12)
                if mod is qr:
                    self.assertLess(r['raw']['revision_next'],1.e-12)
            # A physically impossible stored increment must not pass.
            x[:,21] += .001
            self.assertGreater(max(r['peak'] for r in audit.audit(m,x,f)),1.e-4)
