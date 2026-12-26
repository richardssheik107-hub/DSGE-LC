"""#591. Synthetic five-transition worker, timing and aggregation checks."""
import unittest

import numpy as np

from scripts.lc_evidence import delivery_worker_fifth_verify as fifth
from tests.test_lc_delivery_worker_verify import anchor
from tests.test_lc_delivery_memory_verify import fixture,states,COVER,RATIO,K


def population():
    margins = []
    blocks = []
    for j in range(6):
        n = 8**j
        margins.append(dict(month=j,n=n,nonpositive=0,over=0))
        # Split both the last dynamic and the terminal level to exercise reductions.
        for size in ((n,) if j<4 else (n-1,1)):
            counts = dict(worker_nodes=size,worker_kind='absorption' if j==5 else 'multiplier',
                          worker_binding=int(j>=4 and size==1),worker_over=0,worker_old_over=0,
                          worker_negative=0,worker_positive=0,worker_min_slack=float(size>1),
                          worker_min_gap=0.,worker_max_gap=float(size==1))
            checks = (dict(leaf_raw=0.,leaf_scaled=0.,worker_leaf_error=0.) if j==5 else
                      dict(raw=0.,scaled=0.,worker_dynamic_error=0.,transition=0.))
            blocks.append((j,counts,checks,dict(strict=1.),0.))
    return margins,blocks


class LongerTree(unittest.TestCase):
    def test_same_high_and_low_openings_on_six_layers(self):
        t,v = fixture()
        v.append(np.broadcast_to(v[-1][0],(8**5,32)))
        history = fifth.old.memory.bounds(t)
        history[1] *= -1.
        original = t.s
        root = fifth.old.memory.root(t,COVER,K,RATIO,history)
        x = states(t,v,root)
        signs = []
        for ctx,replay,sign,actual in fifth._replay(t,x,v,COVER,K,RATIO,history):
            signs.append(sign)
            self.assertIsNot(ctx,t)
            self.assertIs(t.s,original)
            self.assertEqual(len(replay),6)
            np.testing.assert_array_equal(actual,history)
            diff = x[-1][:,3]-replay[-1][:,3]
            gap = 2.*t.m.p.shock_scales[3]*t.m.p.shock_persistence[3]**5
            np.testing.assert_allclose(diff,gap if sign!=K else 0.,rtol=0.,atol=1.e-14)
        self.assertEqual(signs,[K,K-1])
        self.assertIs(t.s,original)
        self.assertEqual(fifth.old.H,4)
        self.assertEqual(fifth.signed.H,5)

    def test_bad_shape_bounds_and_last_transition(self):
        t,v = fixture()
        v.append(np.broadcast_to(v[-1][0],(8**5,32)))
        history = fifth.old.memory.bounds(t)
        x = states(t,v,fifth.old.memory.root(t,COVER,K,RATIO,history))
        for a,b,k,d in [(x[:-1],v[:-1],K,history),(x,[*v[:-1],v[-1][:-1]],K,history),
                        (x,v,K-1,history),(x,v,K,history*1.01)]:
            with self.assertRaises(ValueError):
                fifth.verify(t,a,b,COVER,k,RATIO,d)
        original = t.s
        x[-1][-1,17] += .01
        with self.assertRaises((ValueError,AssertionError)):
            fifth.verify(t,x,v,COVER,K,RATIO,history)
        self.assertIs(t.s,original)

    def test_final_dynamic_row_still_uses_sixteen_children(self):
        for mode in ('near','free'):
            t,x,v = anchor(mode)
            z = t.allocation(x,v)
            child = t.m.successors(x,z)[:,1::2].reshape(8,27)
            policy = np.repeat(v,8,axis=0)
            j,counts,errors,low,plan = fifth._block(t,4,x,v,child,policy)
            self.assertEqual((j,counts['worker_kind'],counts['worker_nodes']),(4,'multiplier',1))
            self.assertEqual(plan,0.)
            self.assertIn('strict',low)
            for key in ('worker_e35_raw','worker_e35_scaled','fold_raw','fold_scaled','leaf_match'):
                self.assertLess(errors[key],1.e-12)
            self.assertIn('worker_leaf_error',errors)
            earlier = fifth._block(t,3,x,v,child,policy)
            self.assertNotIn('worker_leaf_error',earlier[2])
            child[-1,17] += .01
            policy[-1,7] -= .01
            _,bad,e,_,plan = fifth._block(t,4,x,v,child,policy)
            self.assertGreater(plan,.009)
            self.assertGreater(e['transition'],.009)
            self.assertGreater(e['worker_labor'],1.e-5)
            self.assertEqual(bad['worker_negative'],1)
            with self.assertRaises(ValueError):
                fifth._block(t,4,x,v,child[:-1],policy[:-1])

    def test_level_five_has_only_terminal_absorption(self):
        t,x,v = anchor()
        z = t.allocation(x,v)
        cost = (z['bond_price']*fifth.old.worker.slack(t.m,z)).item()
        x[:,11] -= cost
        t.policy[10,11] = .05*t.m.scale[11]/cost
        _,counts,errors,low,_ = fifth._block(t,5,x,v,None,None)
        self.assertEqual((counts['worker_kind'],counts['worker_binding']),('absorption',1))
        self.assertAlmostEqual(counts['worker_min_gap'],.05)
        self.assertLess(max(errors.values()),1.e-12)
        self.assertGreater(low['strict'],0.)
        self.assertNotIn('worker_dynamic_error',errors)
        t.policy[10,11] *= -1
        _,counts,errors,_,_ = fifth._block(t,5,x,v,None,None)
        self.assertEqual(counts['worker_negative'],1)
        self.assertGreater(errors['worker_leaf_error'],.049)
        with self.assertRaises(ValueError):
            fifth._block(t,5,x,v,x,v)

    def test_full_counts_and_missing_blocks(self):
        margins,blocks = population()
        r = fifth._report(K,0.,margins,blocks)
        self.assertTrue(r['passed'])
        self.assertEqual(r['scan']['branches'],74896)
        self.assertEqual(r['scan']['worker_dynamic_binding'],1)
        self.assertEqual(r['scan']['worker_leaf_binding'],1)
        self.assertEqual(r['margins'][-1]['worker_nodes'],32768)
        self.assertEqual(r['margins'][-2]['worker_min_slack'],0.)
        self.assertEqual(r['margins'][-2]['worker_max_gap'],1.)
        for i in (-1,-3):
            with self.assertRaises(ValueError):
                fifth._report(K,0.,margins,[b for b in blocks if b is not blocks[i]])
        blocks[-3][1]['worker_kind'] = 'absorption'
        with self.assertRaises(ValueError):
            fifth._report(K,0.,margins,blocks)

    def test_original_gates_and_worker_failures_at_both_depths(self):
        for idx,key,value in [(-3,'raw',1.e-7),(-3,'scaled',1.e-7),
                              (-3,'transition',1.e-10),(-3,'worker_dynamic_error',1.e-7),
                              (-1,'leaf_raw',1.e-7),(-1,'leaf_scaled',1.e-7),
                              (-1,'settlement',1.e-11),(-1,'worker_leaf_error',1.e-7)]:
            margins,blocks = population()
            blocks[idx][2][key] = value
            r = fifth._report(K-1,0.,margins,blocks)
            self.assertFalse(r['passed'],key)
            self.assertIn(key,r['scan']['failed'])
        for idx in (-1,-3):
            for key in ('worker_over','worker_old_over','worker_negative'):
                margins,blocks = population()
                blocks[idx][1][key] = 1
                self.assertFalse(fifth._report(K,0.,margins,blocks)['passed'])
            margins,blocks = population()
            blocks[idx][3]['strict'] = 0.
            self.assertFalse(fifth._report(K,0.,margins,blocks)['passed'])
        for key in ('over','nonpositive'):
            margins,blocks = population()
            margins[-1][key] = 1
            self.assertFalse(fifth._report(K,0.,margins,blocks)['passed'])
        self.assertFalse(fifth._report(K,1.e-9,*population())['passed'])


if __name__=='__main__':
    unittest.main()
