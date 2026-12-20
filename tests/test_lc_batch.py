"""Portable replication and deliberate timing/accounting errors for batch 46."""
from copy import deepcopy
import unittest

import numpy as np

from scripts.lc_evidence import (batch as b, batch_audit as au, batch_jets as jets,
    batch_grid as grid, batch_news as news, batch_risk as risk)
from scripts.lc_evidence.record import read


class TestBatch(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.m,cls.h,cls.info = b.solve(b.PLAN['chosen'])

    def policy(self,x):
        return self.m.controls(self.h['coefficients'],x)

    def nodes(self):
        x = np.tile(self.m.moving_center(self.h['coefficients']),(2,1))
        x[:,:4] += .01*self.m.eps[[0,15]]
        x[:,19] += [.0004,-.0006]
        return x

    def test_scope_and_limits(self):
        cases = list(b.designs())
        self.assertEqual(len(cases),42)
        self.assertEqual(cases[9],b.PLAN['chosen'])
        self.assertLess(self.info['linear'],1e-10)
        self.assertEqual(self.info['neutral'],3)
        self.assertLess(self.info['anchor'],1e-11)
        with self.assertRaises(ValueError):
            b.Batch(**dict(cases[9],second=1.1))

    def test_receipts_and_accounting(self):
        m,x = self.m,self.nodes()
        z = self.policy(x)
        self.assertGreater(np.min(abs(x[:,5]-x[:,19])),1e-6)
        np.testing.assert_allclose(z['toll'],.5*x[:,19],rtol=0,atol=1e-15)
        np.testing.assert_allclose(z['delivered'],x[:,19]+z['ds'])
        np.testing.assert_allclose(z['open_book'],z['due_next']+.25*z['c'])
        nxt = m.successors(x,z)
        v = self.policy(nxt.reshape(-1,m.ns))
        f = {k:a.reshape(2,16,*a.shape[1:]) for k,a in v.items()}
        r = m.conditions(x,z,f,False).reshape(2,-1)
        raw = list(au.audit(m,x,self.policy,z))
        for k,t in enumerate(raw):
            for j,key in [(3,'E09.production_foc'),(5,'E23.procurement_foc'),
                          (19,'stock_interior'),(20,'due_shadow')]:
                self.assertAlmostEqual(t['raw'][key],r[k,j],places=12)
            for key in ['E03.downstream_technology','E25.LC_market','E33.budget_I',
                        'E33.budget_D','processing_foc','book_transition']:
                self.assertLess(abs(t['raw'][key]),1e-12)
            self.assertGreater(t['floor'],0)
            self.assertGreater(t['peak'],b.PLAN['raw'])

    def test_fee_transfer_error(self):
        x = self.nodes()
        v = self.policy(x)
        v['fee'] += .03
        err = next(au.audit(self.m,x,self.policy,v))['raw']
        self.assertAlmostEqual(err['processing_foc'],.03)
        self.assertAlmostEqual(err['E33.budget_I'],-v['toll'][0]*.03)
        self.assertAlmostEqual(err['E33.budget_D'],v['toll'][0]*.03)
        self.assertAlmostEqual(err['E33.budget_I']+err['E33.budget_D'],0.)

    def test_off_by_one(self):
        x = self.nodes()
        v = self.policy(x)
        v['due_next'] += 1e-4
        err = next(au.audit(self.m,x,self.policy,v))['raw']
        self.assertAlmostEqual(err['due_transition'],1e-4)
        self.assertAlmostEqual(err['book_transition'],1e-4)

    def test_eliminate_shadow(self):
        m,x = self.m,self.nodes()[:1]
        now = next(au.audit(m,x,self.policy))['raw']
        z = self.policy(x)
        y = m.successors(x,z)[0]
        f = self.policy(y)
        w = m.prob*m.p.beta*(f['consumption'][:,2]/z['consumption'][0,2])**-m.p.gamma[2]
        gaps = np.array([r['raw']['due_shadow'] for r in au.audit(m,y,self.policy)])
        direct = au.two_step(m,x,self.policy)
        self.assertAlmostEqual(now['E23.procurement_foc']+.75*now['due_shadow']+
                               .25*(w@gaps),direct[0],places=13)

    def test_support_nibble(self):
        # The degree determines the number of implicit amplitude factors.
        jets.check_keys(4)
        a = jets.js.variables(3)
        q = a[0]*a[-1]*a[-1]+a[15]**3
        self.assertEqual(np.count_nonzero(q.v),2)
        self.assertEqual(q.v.sum(),2.)

    def test_local_recursion(self):
        a = jets.Jets()
        result = a.extend()
        self.assertLess(result['linear_solve_error'],1e-11)
        m = a.policy
        jets.prepare(m)
        f = risk.rat.Frozen(m,False)
        x = m.base.copy()
        x[:4] += .01*m.eps[0]
        r = next(au.audit(m,x[None],f))
        self.assertLess(r['peak'],2e-5)
        self.assertGreater(r['peak'],1e-8)

    def test_pairs(self):
        for j in [0,1]:
            p,q = np.split(risk.excited_tape(self.m,j),2)
            np.testing.assert_array_equal(p[:,1:],q[:,1:])
            self.assertEqual(set(self.m.eps[p[:,0],j]),{1})
            self.assertEqual(set(self.m.eps[q[:,0],j]),{-1})
            self.assertEqual(set(np.bincount(np.r_[p[:,0],q[:,0]])),{2})

    def test_archived_results(self):
        v = grid.validate(read(grid.OUT))
        self.assertEqual(len(v['cases']),42)
        self.assertEqual(len(v['failures']),0)
        r = risk.validate(read(risk.OUT))
        self.assertTrue(r['selected_pass'])
        self.assertEqual(sum(t['n'] for t in r['paths'].values()),2976)
        r['paths']['anchor']['peak'] = 1.
        with self.assertRaises(ValueError):
            risk.validate(r)

    def test_arrivals(self):
        v = news.validate(read(news.OUT))
        self.assertEqual(len(v['cases']),54)
        self.assertEqual(len(v['failures']),0)
        case = dict(advance=0.,scale=1.,norm='sum',schedule='two_batch')
        q = news.queue(self.m,case)
        np.testing.assert_allclose(q['weights'][0],[.75,.25])
        case['norm'] = 'energy'
        self.assertAlmostEqual(np.linalg.norm(news.queue(self.m,case)['weights'][0]),1.)

    def test_no_erased_case(self):
        v = deepcopy(read(grid.OUT))
        v['cases'].pop(9)
        with self.assertRaises(ValueError):
            grid.validate(v)
