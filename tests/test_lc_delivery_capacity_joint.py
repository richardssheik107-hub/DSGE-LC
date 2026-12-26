import unittest
import numpy as np
from scripts.lc_evidence import delivery_capacity_joint as j
from tests.lc_live_highs import setUpModule


class Tests(unittest.TestCase):
    def test_mean_is_not_path(self):
        x = np.array([[-1.,1.],[1.,-1.]])
        means = dict(raw=x.mean(0),prior=x[0],kernel=x[1])
        b = dict(q=(0.,0.),c=(0.,0.),v_marginal=(0.,0.))
        z = j.test_band(x,means,b)
        self.assertEqual(z['branches']['status'],'separated')
        self.assertEqual(z['weighted']['raw'],'compatible')
        self.assertEqual(z['weighted']['prior'],'separated')
        self.assertEqual(z['hull']['status'],'compatible')

    def test_gap_in_calendar(self):
        self.assertEqual([len(t) for t in j.breaks(j.DATES)],[8,2])
        self.assertEqual(j.news.market.PRIOR['2025-05'],'2025-04')

    def test_different_branch_mixture(self):
        u = np.array([[0.,1.],[1.,0.]])
        b = dict(q=(0.,0.),c=(0.,0.),v_marginal=(0.,0.))
        z = j.test_band(u,dict(raw=u.mean(0),prior=u[0],kernel=u[1]),b)
        levels = {d:dict(q=(0.,0.),c=(0.,0.)) for d in ['2024-07','2024-08']}
        q = j.report_band({'2024-08':u},{'2024-08':z},levels)
        for k in ('q','c','v'):
            self.assertEqual(q['counts'][k]['compatible'],1)
        self.assertEqual(q['calendar'][0]['joint']['status'],'separated')
        self.assertAlmostEqual(q['calendar'][0]['joint']['hi'],.5)
        self.assertEqual(q['counts']['hull']['separated'],1)
