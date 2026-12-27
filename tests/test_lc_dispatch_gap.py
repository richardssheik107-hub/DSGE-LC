"""Offline fixtures for #615. Synthetic quantities only."""
import unittest
from decimal import Decimal as D
from itertools import product

from scripts.lc_evidence import dispatch_gap as g


def interval(a,b):
    return D(a),D(b)


class MaterialTest(unittest.TestCase):
    def test_same_positive_gap_can_shrink_under_wrong_timing(self):
        b = interval(100,110)
        alt = interval(80,90)
        current = interval(115,120)
        for n in [alt,current]:
            self.assertGreater(g.advantage(b,interval(0,0),n)[0],0)
        self.assertEqual(g.old.classify(g.advantage(b,alt,current)),'crosses_zero')

    def test_shared_term_avoids_false_indeterminacy(self):
        b = interval(100,500)
        self.assertEqual(g.advantage(b,interval(10,15),interval(20,25)),interval(5,15))

    def test_kinks_match_exhaustive_half_grid(self):
        def grid(x):
            return [D(i)/2 for i in range(int(x[0]*2),int(x[1]*2)+1)]
        bands = [interval(0,0),interval(0,1),interval(-2,3),interval(1,3)]
        for b,l,n in product(bands,repeat=3):
            values = [abs(x-y)-abs(x-z) for x,y,z in product(grid(b),grid(l),grid(n))]
            self.assertEqual(g.advantage(b,l,n),(min(values),max(values)))

    def test_conflict_is_not_smoothed(self):
        point = dict(main=800,main_half=1,check=900,check_half=10,conflict=True)
        self.assertEqual(g.bounds(point,1,'outer'),interval(799,910))
        self.assertEqual(g.bounds(point,4,'outer'),interval(796,940))
        self.assertEqual(g.bounds(point,4,'main'),interval(796,804))

    def test_no_circular_neighbor(self):
        months = g.catalog.months(2025,4)
        flows = {d:dict(main=100,main_half=1,conflict=False) for d in months}
        stock = {d:dict(q=(D(90),D(1)),i=(D(50),D(1)),i0=(D(55),D(1)),report='q')
                 for d in months}
        use = {d:dict(value=175,half=.5,strict=True,url='u') for d in months}
        r = g.comparison(stock,use,flows,1,'main')
        self.assertNotIn('lag',r[months[0]])
        self.assertNotIn('lead',r[months[-1]])
        self.assertEqual(r[months[1]]['remaining'],'negative')
        self.assertEqual(r[months[1]]['gain'],'positive')

    def test_leave_conflict_out_of_neighbors(self):
        days = g.catalog.months(2025,14)
        rows = {d:dict(clean=i!=6,clean_neighbors=abs(i-6)>1,
                       before=interval(10,12),net=interval(10,12),lag=interval(0,0),
                       lead=interval(0,0),gap='positive',remaining='crosses_zero',
                       gain='positive',lag_gain='positive',lead_gain='positive')
                for i,d in enumerate(days)}
        r = g.broader(rows,True)
        self.assertEqual((r['n'],r['neighbors']),(13,11))
        self.assertEqual(sum(r['consecutive'].values()),11)
