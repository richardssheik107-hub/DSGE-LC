"""Portable volume accounting and tests of monthly inventory-flow envelopes."""
from copy import deepcopy
import unittest

from scripts.lc_evidence import plant_event as study
from scripts.lc_evidence.record import read


class PlantTests(unittest.TestCase):
    def test_inventory_must_survive(self):
        # No sales until last quarter. Place all sales in its first month.
        a = [dict(opening=100,closing=0,produced=0,sold=100)]
        q = [dict(production=0,sales=100*(j==3)) for j in range(4)]
        for alpha in (1.,.995,.9):
            v,path = study.balance(a,q,alpha,0.)
            self.assertAlmostEqual(v['minimum_inflow_t'],100*(1-alpha**10))
            self.assertEqual(len(path),12)

    def test_late_production(self):
        # Production can be placed at the end of Q1 and sales at the beginning of Q2.
        a = [dict(opening=0,closing=0,produced=50,sold=50)]
        q = [dict(production=50*(j==0),sales=50*(j==1)) for j in range(4)]
        self.assertAlmostEqual(study.balance(a,q,.99,0)[0]['minimum_inflow_t'],.5)

    def test_price_audit(self):
        self.assertEqual(study.revenue_check(100,1000,100000),0.)
        self.assertIsNone(study.revenue_check(0,0,None))
        self.assertGreater(study.revenue_check(60,210,34070.80),33000)
        with self.assertRaises(ValueError):
            study.revenue_check(0,0,0)

    def test_portable(self):
        v = study.validate(read(study.OUT))
        self.assertEqual(len(v['flows']),20)
        self.assertEqual(sum(r['price'] is not None for r in v['flows']),19)
        self.assertEqual([r['period'] for r in v['flows'] if r['arithmetic_gap_yuan']],['2020Q2','2021Q4'])
        self.assertEqual([r['closed_end'] for r in v['flows'][-4:]],[10,80,0,32])
        self.assertTrue(v['lp'][2]['minimum_inflow_t']>v['lp'][3]['minimum_inflow_t']>38.)
        for group,field in [('flows','closed_end'),('years','sold'),('lp','minimum_inflow_t'),('market','n')]:
            y=deepcopy(v)
            y[group][0][field]+=1
            with self.assertRaises(ValueError):
                study.validate(y)

    def test_2025_missing_is_not_zero(self):
        x=read(study.OUT)['source']
        x['quarters'][20]['production']=0
        with self.assertRaises(ValueError):
            study.accounts(x)
