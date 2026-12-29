import unittest

import numpy as np
from scripts.lc_evidence import dispatch_industry_stock_prices as p


class StockTiming(unittest.TestCase):
    def test_natural_month(self):
        self.assertEqual(p.offset('2024-01',-2),'2023-11')
        self.assertEqual(p.offset('2025-12',1),'2026-01')

    def test_issue_time_vs_observation_time(self):
        a = dict(sha256='x',cover='2024-01-10',catalogue_or_path_date='2024-02-11')
        b = dict(refinery_t=5,downstream_t=4,prints=[a])
        x,c = p.indicators({'2023-11':b,'2023-12':b},'2024-02','2024-02-11')
        self.assertEqual(x,[0.]*3)
        self.assertFalse(c['dated_pair'])
        self.assertTrue(c['cover_pair'])

    def test_no_training_leakage(self):
        rng = np.random.default_rng(897)
        a = {str(i):dict(x=rng.normal(size=3),m=rng.normal(),y=rng.normal()) for i in range(22)}
        p0 = p.fit(a,12)
        a['16']['y'] += 70.
        p1 = p.fit(a,12)
        self.assertEqual(p0['16'],p1['16'])
        self.assertNotEqual(p0['17'],p1['17'])

    def test_holdout_scoring(self):
        x = {str(i):dict(y=0.,clock={'x':True}) for i in range(4)}
        q = {str(i):dict(prediction={k:float(k!='both') for k in p.METHODS}) for i in range(4)}
        z = p.score(x,q,0,4)
        self.assertTrue(z['dominates'])
        self.assertEqual(z['comparisons']['mean']['deleted_wins'],[4,4])
