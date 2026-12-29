"""Synthetic tests for the common endpoint stock bridge."""
import itertools
import unittest

from scripts.lc_evidence import dispatch_stock_bridge as bridge


class StockBridge(unittest.TestCase):
    def test_midway_shortage_despite_positive_net(self):
        stock = [(20,20)]*4
        flow = [(1,1), (-5,-5), (9,9)]
        row, raw = bridge.evaluate(list('abcd'), stock, flow, 100)
        self.assertEqual(row['initial'], dict(ppm=[40000,40000], binding=['a','c',-1]))
        self.assertEqual(row['capacity'], dict(ppm=[90000,90000], binding=['c','d',1]))
        self.assertEqual(raw['proof']['W'], [4,5,0,9])
        self.assertTrue(row['free_terminal'])
        self.assertFalse(row['closed'])

    def test_pairwise_zero_is_insufficient(self):
        stock = [(10,10), (10,12), (12,12)]
        row, _ = bridge.evaluate(list('abc'), stock, [(0,0)]*2, 100)
        self.assertEqual(row['monthly'], [0,0,2])
        self.assertFalse(row['closed'])
        self.assertEqual(row['initial']['ppm'], [20000,20000])

    def test_exhaustive_integer_boxes(self):
        stock = [(5,6), (6,7), (3,4), (5,6)]
        for signs in itertools.product((-1,1), repeat=3):
            flow = [(n-1,n+1) for n in signs]
            extreme = []
            for levels in itertools.product(*[range(l,u+1) for l,u in stock]):
                for amounts in itertools.product(*[range(l,u+1) for l,u in flow]):
                    change = [levels[0]+sum(amounts[:j])-levels[j] for j in range(4)]
                    extreme.append((-min(change), max(change)-min(change)))
            row, _ = bridge.evaluate(list('abcd'), stock, flow, 1_000_000)
            for key, values in zip(('initial','capacity'), zip(*extreme)):
                self.assertEqual(row[key]['ppm'], [min(values),max(values)])

    def test_closed_and_tied_dates(self):
        row, raw = bridge.evaluate(list('abc'), [(5,6)]*3, [(-1,1)]*2, 100)
        self.assertTrue(row['closed'])
        self.assertEqual(row['capacity']['binding'], [])
        self.assertEqual(raw['proof']['W'], [0,0,0])

    def test_outward_signed_rounding(self):
        self.assertEqual(bridge.ppm((-1,2), 3), [-333334,666667])
        with self.assertRaises(ValueError):
            bridge.feasible([(1,2)], [(1,2)], 0, 1)


if __name__ == '__main__':
    unittest.main()
