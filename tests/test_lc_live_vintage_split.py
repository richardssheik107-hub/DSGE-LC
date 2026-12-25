import unittest

import numpy as np

from scripts.lc_evidence import live_vintage_split as t


class VintageSplit(unittest.TestCase):
    def test_old_cohort_does_not_switch_at_cutoff(self):
        flow = np.arange(1.,25.)[:,None]
        index = np.array([14,15,16])
        q = np.full(3,55.)
        data = q,q,q,flow,flow,index
        A,b,limits,count = t.design(data,.2,2,'common','joint')
        self.assertEqual(count,0)
        self.assertEqual(len(limits),5)
        np.testing.assert_array_equal(A[:3],[[15,14,0,0,0],[0,15,16,0,0],[0,0,17,16,0]])
        # October observes September goods at September's age-1 rate.
        np.testing.assert_array_equal(A[:3]@np.array([1.,.5,.25,0.,0.]),[22.,11.5,4.25])

    def test_window_only_removes_stock_levels(self):
        flow = np.ones((24,4))
        idx = np.delete(np.arange(1,24),8)
        q = np.full(len(idx),100.)
        data = q,q,q,flow,flow,idx
        for step,n in zip(t.STEPS,[22,13,9,22],strict=True):
            selected = t.sample(data,step)
            self.assertIs(selected[3],flow)
            self.assertEqual(len(selected[-1]),n)
            count = t.design(selected,.2,6,'routes',step)[-1]
            self.assertEqual(count,0 if step=='late' else 4)

    def test_public_counts(self):
        r = t.validate(t.read(t.OUT))
        for mode,sizes in [('common',[0,0,32,0]),('routes',[0,31,32,31])]:
            cases = [a for a in r['cases'] if a['mode']==mode]
            self.assertEqual([sum(a['status'][i]=='possible' for a in cases) for i in range(4)],sizes)
            for a in cases:
                if a['h']==2 and mode=='routes':
                    self.assertEqual(a['status'][3],'possible')
        r['checks'] -= 1
        with self.assertRaises(ValueError):
            t.validate(r)
