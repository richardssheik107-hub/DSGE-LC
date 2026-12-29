"""Paired decision flags are intersections, never a count of favourable variants."""
from unittest import TestCase
from scripts.lc_evidence import dispatch_industry_review as review


def case(a,b):
    return {'lags':{'1':{'ok':True,'slope':[a,b]}},
            'window':{'ok':True,'vs':{k:{'improved':True} for k in ('ore','demand','base','zero')}},
            'stability':{k:{'stable':True} for k in ('demand','ore')}}


class HistoricalGate(TestCase):
    def test_omitted_feature(self):
        x,y = case(1,-1),case(1,-1)
        y['window']['vs']['ore']['improved'] = False
        self.assertFalse(review.classify(x,y,'demand')['transfer'])
        self.assertTrue(review.classify(x,y,'ore')['transfer'])

    def test_cross_sign(self):
        x,y = case(1,-1),case(-1,-1)
        self.assertFalse(review.classify(x,y,'demand')['stable'])
        y['window']['ok'] = False
        self.assertFalse(review.classify(x,y,'ore')['transfer'])

    def test_lost_level(self):
        x,y = case(1,-1),case(1,-1)
        x['stability']['ore']['stable'] = False
        self.assertFalse(review.classify(x,y,'ore')['transfer'])
        x['lags']['1'] = {'ok':False}
        self.assertFalse(review.classify(x,y,'demand')['transfer'])
