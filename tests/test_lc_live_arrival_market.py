import unittest
from copy import deepcopy

from scripts.lc_evidence import live_arrival_market as x


class ArrivalMarket(unittest.TestCase):
    def test_eligible(self):
        r = x.validate(x.read(x.OUT))
        self.assertTrue(r['extension'])
        z = deepcopy(r)
        z['cases'][0]['stats']['parents'] += 1
        with self.assertRaises(ValueError):
            x.validate(z)

    def test_no_omissions(self):
        z = deepcopy(x.validate(x.read(x.OUT)))
        z['cases'].pop()
        with self.assertRaises(ValueError):
            x.validate(z)

    def test_market_score(self):
        z = deepcopy(x.validate(x.read(x.OUT)))
        z['cases'][0]['panels']['spot_close_early']['scores']['notice_price']['joint'] += .1
        with self.assertRaises(AssertionError):
            x.validate(z)
