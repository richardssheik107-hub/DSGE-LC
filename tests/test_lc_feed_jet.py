"""Small public coefficient, frozen-state and rejection checks, without policy files."""
import json
import unittest

import numpy as np

from scripts.lc_evidence import feed_review as f

fj = f.fj


class FeedJet(unittest.TestCase):
    def test_addressing(self):
        for suffix,dim in [('direct',22),('buffer',24)]:
            eng = fj.engine('same_all_peak_4_joint_'+suffix)
            self.assertEqual(eng.js.DIM,dim)
            eng.check_keys(4)
            with self.assertRaises(ValueError):
                eng.check_keys(8)

    def test_tiny_policy(self):
        for k in ('214_buffer_peak_4_joint_direct','same_all_peak_4_joint_buffer'):
            with self.subTest(k=k):
                e = fj.engine(k)
                j = e.Jets()
                self.assertLess(j.extend()['linear_solve_error'],1.e-11)
                m = j.policy
                e.prepare(m)
                z = fj.pq.tm.qp.frozen_class(e)(m,False)
                x = np.tile(m.base,(16,1))
                x[:,:4] += m.p.shock_scales*m.eps
                data = list(f.audit.audit(m,x,z))
                self.assertEqual(len(data),16)
                self.assertLess(max(t['raw']['reduced_crosscheck'] for t in data),1.e-12)
                self.assertGreater(min(t['floor'] for t in data),0.)
                # This low-degree toy must not qualify.
                self.assertGreater(max(t['peak'] for t in data),1.e-8)
                y = m.successors(x,z(x))
                if m.storage:
                    self.assertGreater(abs(y[:,:,25:]).max(),1.e-7)
                    np.testing.assert_allclose(y[:,:,25:],np.repeat(z(x)['raw_end'][:,None],16,1))
                self.assertEqual(y.shape,(16,16,m.ns))

    def test_violations(self):
        def point(path,t,v):
            return dict(raw=json.dumps({f.PRODUCER:v,'raw_reduced':abs(v),'stock_interior':-abs(v)/3}),
                        t=t,path=path,valid=str(abs(v)<=1.e-8),error='')
        a = f.violations([point(0,5,1.e-8),point(0,7,-2.e-8),point(1,3,4.e-8)],dict(limit=1.e-8))
        self.assertEqual(a['first'],(1,3))
        self.assertEqual(a['rows'],2)
        self.assertEqual(a['violations'],{f.PRODUCER:2,'stock_interior':1})
        self.assertIsNone(f.comparison({'accepted':True},{'accepted':False}))

    def test_configuration(self):
        self.assertEqual(len(fj.CASES),4)
        with self.assertRaises(ValueError):
            fj.model(dict(key='same_all_peak_1',storage=True))
        self.assertEqual(f.audit.PLAN['limit'],1.e-8)
        self.assertEqual(f.audit.PLAN['settlement'],1.e-12)
