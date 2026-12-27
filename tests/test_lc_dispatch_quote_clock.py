import unittest
from scripts.lc_evidence.dispatch_quote_clock import match


class QuoteClockTest(unittest.TestCase):
    def test_missing(self):
        self.assertIsNone(match(None,(1,2))['overlap'])
        self.assertFalse(match({},(1,2))['intraday'])

    def test_interval(self):
        raw=dict(v='30',l='10',o='12',h='15',c='13',s='14')
        self.assertTrue(match(raw,(10,15))['contains'])
        self.assertTrue(match(raw,(15,17))['overlap'])
        self.assertFalse(match(raw,(15,17))['contains'])
        self.assertIsNone(match(raw,None)['overlap'])
        self.assertIsNone(match(dict(raw,v='0'),(10,15))['overlap'])
        self.assertFalse(match(dict(raw,s='21'),(12,15))['settlement_inside'])
