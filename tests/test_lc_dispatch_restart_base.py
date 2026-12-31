"""Synthetic controls for same-root production and realization accounting."""
from copy import deepcopy
import unittest
import numpy as np

from scripts.lc_evidence import dispatch_restart_base as d


class TestRestartBase(unittest.TestCase):
    def setUp(self):
        self.x = np.column_stack([np.log(np.linspace(.94,1.02,8)),np.zeros(8)])
        self.y = np.column_stack([np.log(np.linspace(.92,1.1,64)),
                                  np.log(np.linspace(.92,1.1,8)).repeat(8)])

    def test_no_new_middle_level(self):
        a,b,c,h = d.branch(self.x,self.y)
        np.testing.assert_allclose(c-self.y[:,0],a.repeat(8))
        np.testing.assert_allclose(h-self.y[::8,1],a)
        self.assertFalse(np.allclose(h-self.y[::8,1],b))
        with self.assertRaises(ValueError):
            d.branch(self.x,self.y[:-1])
        self.y[8,1] += .01
        with self.assertRaises(ValueError):
            d.branch(self.x,self.y)

    def test_one_march_plan_per_february_parent(self):
        feb = np.tile(self.x,(8,1))
        mar = np.tile(self.y,(8,1))
        book = [(10.,.01),(9.,.01),(10.,.01),(11.,.01),(12.,.01)]
        r = d.actual_chain(feb,mar,book)
        self.assertEqual(r['mar_q']['n'],512)
        for k in ('mar_h','plan_signal','plan_change'):
            self.assertEqual(r[k]['n'],64)
            self.assertTrue(all(sum(x)==64 for x in r[k]['counts'].values()))
        mar[-1,1] += .001
        with self.assertRaises(ValueError):
            d.actual_chain(feb,mar,book)

    def test_display_and_cumulative(self):
        box = d.interval((100.,.1),(100.,.1))
        v = d.classes(np.array([-.018,0.,.018]),box,2)
        self.assertEqual(d.counts(v)['display_band'],[1,1,1])
        self.assertEqual(d.counts(v)['compound'],[0,3,0])
        with self.assertRaises(ValueError):
            d.interval((.1,.1),(1.,0.))

    def test_closed_sum_is_not_a_monthly_match(self):
        zero = (100.,0.)
        q2 = np.log(np.array([1.25,1.01]))
        q3 = np.log(np.array([.75,1.02]))
        flags = d.total_output(q2,q3,zero,zero,zero)
        self.assertEqual(d.counts(flags)['display'],[0,1,1])
        self.assertEqual(d.counts(flags)['compound'],[0,2,0])
        self.assertEqual(d.counts(flags)['center_band'],[0,1,1])
        np.testing.assert_array_equal(d.side(np.array([-1.e-12,0.,1.e-12]),0.,0.),[-1,0,1])

    def test_plan_and_execution(self):
        book = [(10.,.01),(9.,.01),(10.,.01),(11.,.01),(12.,.01)]
        r = d.actual_chain(self.x,self.y,book,True)
        self.assertEqual(set(r['split_signs']),{'both_negative','plan_above_three_quarters'})
        self.assertNotIn('mean_errors',r)
        self.assertEqual(r['feb_q']['n'],8)
        self.assertEqual(r['mar_q']['n'],64)
        self.assertEqual(r['plan_signal']['n'],8)
        self.assertEqual(r['mar_h']['n'],8)
        self.assertNotIn('split_signs',d.actual_chain(self.x,self.y,book))

    def test_old_february_does_not_change_expanded_comparison(self):
        old = [(100.,1.),(98.,.5),(110.,.5)]
        new = [(123.,.5),(130.,.5),(141.,.5)]
        a = d.split_scope(self.x,self.y,*old,*new)
        old[1] = (15.,.5)
        b = d.split_scope(self.x,self.y,*old,*new)
        self.assertNotEqual(a['feb_old'],b['feb_old'])
        for key in ('plan_expanded','rebound_scale_only'):
            self.assertEqual(a[key],b[key])

    def test_receipt_and_impossible_reclassification(self):
        r = d.read(d.PUBLIC)
        self.assertTrue(d.verify(r))
        for key in ('february','march'):
            x = deepcopy(r)
            x[key]['mar_q']['counts']['display'][0] += 1
            x['seal'] = d.SEAL({k:v for k,v in x.items() if k!='seal'})
            with self.assertRaises(ValueError):
                d.verify(x)
        r['editions'] = 1
        with self.assertRaises(ValueError):
            d.verify(r)

    def test_no_unrounded_value_or_private_fingerprint(self):
        sample = d.read(d.PUBLIC)
        self.assertNotIn('inputs',sample)
        for key in ('february','march'):
            self.assertNotIn('daily',sample[key]['feb_q'])
        for loc,k,v in [((), 'inputs','a'*64),
                        (('march','split_signs'),'both_negative',False),
                        (('march','mar_h'),'n',512),
                        (('split','feb_old'),'daily',[1.,2.,3.])]:
            x = deepcopy(sample)
            target = x
            for step in loc:
                target = target[step]
            target[k] = v
            x['seal'] = d.SEAL({k:v for k,v in x.items() if k!='seal'})
            with self.assertRaises(ValueError):
                d.verify(x)


if __name__=='__main__':
    unittest.main()
