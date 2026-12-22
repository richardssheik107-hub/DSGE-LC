"""Source timing, route contradictions and portable receipt checks."""
from datetime import date,timedelta
import unittest

import numpy as np

from scripts.lc_evidence import stock_cutoff as sc


def level(days):
    return np.array([2.,3.,5.,1.,11.])*days


class Cutoff(unittest.TestCase):
    def setUp(self):
        self.ms = {f'2025-{m:02}':level(n) for m,n in ((4,30),(5,31),(6,30),(7,31))}
        self.ws = {sc.t0:level(7),sc.t1:level(6),sc.t2:level(8)}
        self.ws.update({sc.t2+timedelta(days=7*j):level(7) for j in range(1,13)})

    def test_exact_partition(self):
        self.assertEqual(sc.t2+timedelta(days=84),date(2025,7,31))
        exact = sc.aligned(self.ms,self.ws)
        self.assertEqual(exact['days'],8+12*7)
        self.assertEqual(max(map(abs,exact['relative'].values())),0.)
        self.assertEqual(sc.scan(self.ms,self.ws),[])
        self.assertAlmostEqual(sc.bridge(self.ms,self.ws,holiday='both')[0],0.)
        self.ws.pop(sc.t2+timedelta(days=42))
        with self.assertRaises(ValueError):
            sc.aligned(self.ms,self.ws)

    def test_hidden_offsetting_routes(self):
        for t in self.ws:
            self.ws[t] += np.array([0.,8.,-8.,0.,0.])
        self.assertAlmostEqual(sc.bridge(self.ms,self.ws,which='total',holiday='both')[0],0.)
        result = sc.aligned(self.ms,self.ws)
        self.assertGreater(result['transfer_floor'],0.)
        self.assertGreater(result['relative']['mica'],0.)
        self.assertLess(result['relative']['spodumene'],0.)
        violations = sc.scan(self.ms,self.ws)
        self.assertTrue(any(v['source']=='mica' and v['left']==v['right']=='2025-07'
                            for v in violations))
        self.assertGreater(sc.bridge(self.ms,self.ws,holiday='both')[0],0.)

    def test_free_ratio(self):
        bigger = {t:v*1.2 for t,v in self.ws.items()}
        self.assertGreater(sc.bridge(self.ms,bigger,holiday='both')[0],0.)
        self.assertAlmostEqual(sc.bridge(self.ms,bigger,holiday='both',constants=True)[0],0.)

    def test_first_issue_excludes_overlap(self):
        with self.assertRaises(ValueError):
            sc.bridge(self.ms,self.ws,shift=-1,holiday='both')
        with self.assertRaises(ValueError):
            sc.bridge(self.ms,self.ws,holiday='revised')

    def test_rounded_public_receipt(self):
        v = sc.validate(sc.read(sc.OUT))
        self.assertGreater(v['closed']['transfer_floor'],.02)
        self.assertLess(v['closed']['relative']['total'],.004)
        self.assertGreater(v['stocks'][1]['monthly'][0],.015)
        self.assertLess(v['stocks'][0]['monthly'][0],1.e-9)
        self.assertEqual(v['source_checks']['stock_labels_equal'],[True,False])
        v['closed']['relative']['total'] += .001
        with self.assertRaises(ValueError):
            sc.validate(v)


if __name__=='__main__':
    unittest.main()
