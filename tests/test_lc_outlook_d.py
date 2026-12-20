"""Portable checks for aligned release dates and information sets on the frozen D policy."""
import copy
from itertools import product
import unittest

import numpy as np

from scripts.lc_evidence import outlook_d_report as report


class TestOutlookD(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.record = report.validate(report.read(report.OUT))

    def test_public_calendar_matches_target_changes(self):
        whole = self.record['support']['all']
        subset = self.record['support']['split']
        self.assertEqual(whole['dates'][0],'2022-11')
        self.assertEqual(whole['dates'][-1],'2025-03')
        self.assertEqual(whole['indices'],list(range(29)))
        self.assertEqual([whole['dates'][j] for j in subset['indices']],subset['dates'])
        self.assertEqual(subset['dates'][-1],'2024-11')
        self.assertEqual(subset['dates'],report.read(report.endpoints.clock.OUT)['cases'][0]['dates'])
        self.assertEqual(np.arange(3,69)[report.INNOVATIONS].tolist(),list(range(34,63)))
        for panel in (whole,subset):
            self.assertAlmostEqual(panel['actual'],panel['plan']+panel['news'])

    def test_information_partition(self):
        signs = np.array(list(product([-1,1],repeat=4)),dtype=float)
        ops,labels = report.work.projections(signs)
        self.assertEqual(labels,self.record['labels'])
        np.testing.assert_array_equal(ops[0],np.full((16,16),1/16))
        np.testing.assert_array_equal(ops[15],np.eye(16))
        for k,projection in enumerate(ops):
            self.assertEqual(np.count_nonzero(projection[1]),2**(4-k.bit_count()))
            np.testing.assert_array_equal(projection@projection,projection)
            for j in range(4):
                np.testing.assert_array_equal(projection@signs[:,j],signs[:,j] if k>>j&1 else np.zeros(16))

    def test_mask_before_centering_and_keep_monthly_differences(self):
        # A noncontiguous mask must drop the intervening changes, not bridge them.
        x = np.array([[3.,100.,1.,22.,-2.]])
        y = np.array([[7.,-4.,-4.,-5.,2.]])
        pred = np.repeat(y[:,None,:],16,axis=1)
        pred[:,[0,8],:] = 0.25*y[:,None,:]
        chosen = [0,2,4]
        g,t,h = report.summarize(0,x,y,pred,chosen)
        rho = np.corrcoef(x[0,chosen],y[0,chosen])[0,1]
        self.assertAlmostEqual(g['mean'],rho)
        self.assertAlmostEqual(t[0]['forecast'],.25*rho)
        self.assertAlmostEqual(h[0]['rest'],.75*rho)
        for bad in ([0,0,4],[1,0,4],[-1,2,4],[0,2,5]):
            with self.assertRaisesRegex(ValueError,'indices'):
                report.summarize(0,x,y,pred,bad)

    def test_full_revelation_and_collateral_zero(self):
        for panel in (self.record,self.record['split']):
            for row in panel['table']:
                if row['mask'] in (7,15):
                    self.assertIsNone(row['pos_deviation'])
                    self.assertLess(row['max_abs_deviation'],report.ZERO)
                else:
                    self.assertIsInstance(row['pos_deviation'],int)
                self.assertAlmostEqual(row['forecast']+row['deviation'],panel['arms'][row['arm']]['mean'])
        x = np.array([[1.,-2.,3.]])
        pred = np.repeat(x[:,None,:],16,axis=1)
        pred[:,7,:] *= .9
        with self.assertRaisesRegex(ValueError,'Collateral'):
            report.summarize(0,x,x,pred,[0,1,2])

    def test_same_paths_different_windows(self):
        for k in range(7):
            a,b = self.record['arms'][k], self.record['split']['arms'][k]
            self.assertEqual((a['n'],a['changes'],a['positive']),(256,29,0))
            self.assertEqual((b['n'],b['changes'],b['positive']),(256,25,1))
            self.assertLess(a['high'],0)
            self.assertGreater(b['high'],0)
            self.assertAlmostEqual(a['collateral'],0)

    def test_reject_mislabeled_month_sign_and_spurious_count(self):
        r = copy.deepcopy(self.record)
        r['support']['split']['indices'][-1] += 1
        with self.assertRaisesRegex(ValueError,'Date'):
            report.validate(r)
        r = copy.deepcopy(self.record)
        r['labels'][2] = 'build'
        with self.assertRaisesRegex(ValueError,'information'):
            report.validate(r)
        r = copy.deepcopy(self.record)
        r['split']['table'][7]['pos_deviation'] = 144
        with self.assertRaisesRegex(ValueError,'residual'):
            report.validate(r)


if __name__=='__main__':
    unittest.main()
