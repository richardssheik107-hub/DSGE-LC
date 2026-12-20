"""Independent KKT checks, linear support, risk coverage and nonlinear branch exclusions."""
import unittest

import numpy as np

from scripts.lc_evidence import (reserved_switch as sw, reserved_lookahead as horizon, reserved_grid as rg,
    reserved_risk as rr, reserved_jets as rj, reserved_guard as guard, batch_risk as br)
from scripts.lc_evidence.record import read


class TestReservedPolicy(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tree = sw.Tree()

    def test_local_gate(self):
        cases = rg.validate(read(rg.OUT))['cases']
        self.assertEqual(len(cases),90)
        self.assertEqual(sum(t['branch']=='corner' for t in cases),36)
        refusal = [t['id'] for t in cases if not t['check']['status']]
        self.assertEqual(refusal,[13])
        self.assertLess(cases[13]['check']['hedge'],1e-7)
        self.assertGreater(cases[44]['support']['crossed'],0)
        self.assertLess(cases[44]['support']['lower']['free'],0)
        self.assertGreater(cases[26]['support']['min_relevant'],0)
        self.assertEqual(cases[26]['design'],guard.choose())

    def test_isolated_sensitivity(self):
        alt = guard.engine()
        self.assertEqual(alt.CASE['advance'],.25)
        self.assertEqual(rj.CASE['advance'],.5)
        self.assertNotEqual(alt.FILES,rj.FILES)
        for variant in (rj,alt):
            obj = variant.Jets()
            info = obj.extend()
            self.assertLess(info['linear_solve_error'],1e-11)
            m = obj.policy
            variant.prepare(m)
            f = br.rat.Frozen(m,False)
            point = m.base.copy()
            point[:4] += m.eps[0]*.01
            r = next(rr.au.audit(m,point[None],f))
            self.assertLess(r['peak'],2e-5)
            self.assertGreater(r['peak'],1e-8)

    def test_compressed_kernel(self):
        tree = self.tree
        x = tree.signs[0]
        y = tree.solve(x,1)['y']
        mean = tree.d['tx']@x+tree.Y@y
        a = np.array([tree.solve(mean+s,1)['y'] for s in tree.signs])
        b = np.array([tree.solve(mean+s,1)['y'] for s in tree.eps])
        np.testing.assert_allclose(a.mean(axis=0),b.mean(axis=0),atol=1e-12)
        c,H = tree.metrics
        low = np.min(np.column_stack((mean+tree.signs,a))@H.T+c,axis=0)
        compressed = np.min(np.column_stack((mean+tree.eps,b))@H.T+c,axis=0)
        np.testing.assert_allclose(low,compressed-abs(H[:,3])*tree.collateral_radius,atol=1e-12)

    def test_unconstrained_limit(self):
        tree = self.tree
        root = tree.signs[2]
        res = tree.solve(root,1)
        self.assertFalse(res['active'])
        np.testing.assert_allclose(res['y'],tree.G@root,atol=1e-12)
        self.assertLess(res['peak'],1e-10)

    def test_one_step_binding(self):
        # Solve a single constrained node by a different Schur complement.
        tree = self.tree
        g = tree.G[17]
        x = -2*tree.I0*g/(g@g)
        unconstrained = tree.G@x
        response = np.linalg.solve(tree.B,np.eye(len(tree.G))[:,17])
        dual = -(tree.I0+unconstrained[17])/response[17]
        self.assertGreater(dual,0.)
        v = tree.solve(x,1)
        self.assertTrue(v['active'])
        np.testing.assert_allclose(v['y'],unconstrained+dual*response,atol=1e-11)
        self.assertAlmostEqual(v['gap'],dual,places=10)
        self.assertGreater(abs(v['y'][4]-unconstrained[4]),1e-8)

    def test_two_step_conditional_residual(self):
        tree = self.tree
        g = tree.G[17]
        x = -2*tree.I0*g/(g@g)
        v = tree.solve(x,2)
        err,_ = tree.rolling(x,v['y'],1)
        self.assertLess(err,1e-10)

    def test_state_support(self):
        groups = rr.fixed_tapes()
        self.assertEqual(groups[-1][2].shape,(17,69))
        for _,_,tape in groups[1:4]:
            np.testing.assert_array_equal(tape,groups[1][2])
        self.assertFalse(np.array_equal(groups[0][2],groups[1][2]))
        self.assertTrue(np.all(groups[-1][2][-8:,:]==np.arange(1,16,2)[:,None]))

    def test_tree_check_and_tail(self):
        v = sw.validate(read(sw.OUT))
        self.assertEqual(len(v['results']),4)
        h = horizon.validate(read(horizon.OUT))
        self.assertEqual(h['results'][-1]['n'],93)
        self.assertGreater(h['results'][-1]['renewed_failed'],0)
        self.assertLess(h['results'][-1]['renewed_peak'],h['results'][0]['renewed_peak'])

    def test_hard_stop(self):
        t = dict(path=0,t=0,valid=False,peak=None,binding='domain',error='child stock')
        r = rr.summarize([t],1,5)
        self.assertEqual((r['after_stop'],r['audited'],r['domain_stops']),(4,0,1))
        self.assertNotIn('descriptive',r)

    def test_aggregate_certificates(self):
        results = rr.combine(**read(rr.OUT))
        self.assertFalse(results['original']['joint_pass'])
        self.assertGreater(results['original']['paths']['stress']['failed_rows'],0)
        item = results['original']
        item['joint_pass'] = True
        with self.assertRaises(ValueError):
            rr.validate(item)
