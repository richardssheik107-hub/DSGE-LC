"""A signed total cannot compensate for a missing interior audit layer."""
from unittest import TestCase
from scripts.lc_evidence import dispatch_booking_release as rel


def example():
    maxima={k:0. for k in ('raw','scaled','leaf_raw','leaf_scaled','booking_raw','booking_scaled')}
    minima={'booking_quantity':.5}
    rows=[dict(month=i,n=8**i,nonpositive=0,over=0) for i in range(5)]
    sign=dict(margins=rows,maxima=maxima,minima=minima,passed=True,bad={},failed={},limit=0.)
    return dict(signs=[sign],maxima=maxima,minima=minima,failed=[],bad=[])


class SignedLayers(TestCase):
    def test_ok(self):
        rel.verify_layers(example())

    def test_missing(self):
        for key in ('n','month','over','nonpositive'):
            v=example()
            v['signs'][0]['margins'][2][key]+=1
            with self.assertRaises(ValueError):
                rel.verify_layers(v)
        v=example()
        v['signs'][0]['margins']=[]
        with self.assertRaises(ValueError):
            rel.verify_layers(v)

    def test_hidden_failure(self):
        v=example()
        v['signs'][0]['maxima']['booking_raw']=.05
        with self.assertRaises(ValueError):
            rel.verify_layers(v)
