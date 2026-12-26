import unittest
from types import SimpleNamespace

import numpy as np
from scripts.lc_evidence import delivery_lag_calendar as c


class CommonMonthEnd(unittest.TestCase):
    def test_calendar_rollover(self):
        self.assertEqual(c.links(['2024-12','2025-01','2025-03','2025-04']).tolist(),
                         [False,True,False,True])
        for dates in ([],['2024-12','2024-12'],['2024-13'],['2025-01','2024-12']):
            with self.assertRaises(ValueError):
                c.links(dates)

    def test_branch_normalization(self):
        def data(i):
            prior = np.full(8,1.+i)
            q = prior*.85
            return dict(output=q,log_output=np.log(q/prior),opening=prior,
                        closing=prior-.05,due=.5*prior,ds=q-.5*prior,loss=np.full(8,.05),
                        due_next=.35*prior,protected=-.15*prior*.5,flexible=.075*prior-.05)
        pairs = {i:{'544':dict(values=data(i))} for i in range(8)}
        t = SimpleNamespace(m=SimpleNamespace(e=.475,loss=.95))
        survey = dict(steel=0.,stock=0.,cover=1.)
        z = c.transition(t,pairs,'544',1,survey)
        np.testing.assert_allclose(z,[-.05*np.mean(1./np.arange(1,9)),.25,.175,0.],atol=1.e-12)
        pairs[1]['544']['values']['due_next'][1] += .2
        with self.assertRaises(ValueError):
            c.transition(t,pairs,'544',1,survey)

    def test_no_partial_or_in_tree_data(self):
        with self.assertRaises(ValueError):
            c.summarize(np.ones((21,4)))
        with self.assertRaises(ValueError):
            c.release(c.ROOT)
