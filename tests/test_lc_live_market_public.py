import unittest

from scripts.lc_evidence import live_market_public as guard


class PublicMetrics(unittest.TestCase):
    def test_no_monthly_levels(self):
        guard.audit()

    def test_original_kept(self):
        old = dict(relative=[.2],joint=.2,rmse=[.3],mae=[.3],agreement=[1],cover=.5)
        r = dict(cases=[dict(scenarios=[dict(months=1,matched=old)])])
        out = guard.public('roll',r)
        p = out['cases'][0]['scenarios'][0]['matched']
        self.assertEqual(set(p),{'relative','joint'})
        self.assertEqual(r['cases'][0]['scenarios'][0]['matched']['rmse'],[.3])
