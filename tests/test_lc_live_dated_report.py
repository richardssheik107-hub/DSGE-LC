import unittest
from copy import deepcopy

import numpy as np

from scripts.lc_evidence import live_dated_report as audit


class DatedInventory(unittest.TestCase):
    def test_last_feasible_state(self):
        grid = [(0.2, 'a', []), (0.7, 'b', []), (1.3, 'c', [])]
        self.assertEqual(audit.src.seed(grid, .7)[1], 'b')
        self.assertEqual(audit.src.seed(grid, 1.1)[1], 'b')
        go = audit.src.follow
        self.assertIsNone(go(.7, .7, []))
        self.assertEqual(go(.5, 1., []), 1.)
        self.assertEqual(go(.5, 1., [(1., False)]), .75)
        self.assertEqual(go(.5, 1., [(1., False), (.75, True)]), 1.)
        self.assertIsNone(go(.5, .51, [(.51, False)]))
        with self.assertRaises(ValueError):
            go(.5, 1., [(.75, True)])

    def test_same_transfer_date(self):
        monthly = [dict(U=10.+i, q=5.) for i in range(17)]
        previous = [dict(smelter_t=9.+i, primary_t=5.) for i in range(14)]
        drop, marketed, turnover = audit.observe(monthly, previous, 1.)
        np.testing.assert_allclose(drop, -.2)
        np.testing.assert_allclose(marketed, .8)
        np.testing.assert_allclose(turnover, 4./np.arange(12.,26.))

    def test_matching_loss_and_oracle_bound(self):
        mask = np.array([True, False])
        actual = np.array([[1., 2., -3., 4.], [1., 2., 3., 4.]])
        b = np.zeros((2,8))
        b[1] = np.nan
        x = audit.compare(dict(actual=actual, cover=np.ones(2)), [np.ones(2)]*3, b, mask)
        self.assertFalse(x['complete'])
        self.assertEqual(x['joint'], 1.)
        self.assertAlmostEqual(x['optimistic_full'], np.sqrt(.5))
        self.assertNotIn('build', x['turnover'])
        with self.assertRaises(ValueError):
            audit.lower_bound(actual, b[:,:4], ~mask)

    def test_public_record(self):
        record = audit.validate(audit.read(audit.OUT))
        self.assertFalse(record['missing'])
        for c in record['runs']:
            self.assertEqual(c['matched'], sum(v['ok'] for v in c['records']))
            self.assertEqual(c['records'][0]['attempts'], 0)
        damaged = deepcopy(record)
        damaged['runs'][0]['scores'][0]['n'] += 1
        with self.assertRaises(ValueError):
            audit.validate(damaged)
