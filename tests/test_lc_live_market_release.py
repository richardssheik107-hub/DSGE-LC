import unittest

from scripts.lc_evidence import live_market_release as r


class MarketPublication(unittest.TestCase):
    def test_public_bundle(self):
        outcome = r.validate()
        self.assertEqual(outcome['sections'],25)
        self.assertGreater(outcome['inputs'],1000)
        self.assertEqual(outcome['private'],'not requested')

    def test_no_self_confirmation(self):
        with self.assertRaises(ValueError):
            r.private_projection(449,dict(replicas=['A','B']))
        with self.assertRaises(ValueError):
            r.safe_path(r.VERIFY,'../README.md')

    def test_aggregate_scope(self):
        self.assertEqual(r.private_projection(450,{'a':[.123456789]}),{'a':[.12346],'digits':5})
        self.assertEqual(r.private_projection(448,{'a':[.123456789]}),{'a':[.123456789]})
