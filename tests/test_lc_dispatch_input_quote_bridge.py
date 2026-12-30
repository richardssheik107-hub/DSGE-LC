"""Public checks for monthly payment factors and unchanged market scaling."""
from copy import deepcopy
import unittest

from scripts.lc_evidence import dispatch_input_quote_bridge as b


class ValuationTests(unittest.TestCase):
    def test_same_unit(self):
        anchor=101.
        original,current,base,growth=b.bridge(.99,.91)
        self.assertEqual(original,1.)
        self.assertAlmostEqual(anchor*.91*growth,anchor*current)
        self.assertNotAlmostEqual(anchor*growth,anchor*current)
        self.assertAlmostEqual(base*current,growth)

    def test_no_current_change(self):
        original,current,base,growth=b.bridge(1.,.8)
        self.assertEqual(original,current)
        self.assertEqual(base,growth)
        self.assertGreater(growth,1.)

    def test_incomplete(self):
        series={'a':2.,'b':4.,'d':20.}
        self.assertIsNone(b.window(series,['a','b','c'],2.))
        self.assertEqual(b.window(series,['a','b'],2.),(1.5,2.))
        with self.assertRaises(ValueError):
            b.window(series,['a','a'],2.)

    def test_increments(self):
        desired,mean=1.05,1.08
        weight=(desired-1.)/(mean-1.)
        self.assertAlmostEqual((1.-weight)+weight*mean,desired)
        self.assertNotAlmostEqual(weight*b.log(mean),b.log(desired))

    def test_certificate(self):
        raw=b.read(b.PUBLIC)
        self.assertTrue(b.verify(raw))
        for key in ('same_addresses','cells','mean'):
            item=deepcopy(raw)
            item['summary']['steel']['prefix']['february'][key]=dict(same_addresses=False,
                        cells=[[0,1,2,3]],mean=1)[key]
            item['seal']=b.old.seal({k:v for k,v in item.items() if k!='seal'})
            with self.assertRaises(ValueError):
                b.verify(item)

    def test_each_stage(self):
        raw=b.read(b.PUBLIC)
        z=raw['summary']['steel']['cross']['february']
        self.assertEqual(z['counts'],[16,12,8])
        self.assertEqual(z['counts'][-1],z['mean'])
        z['counts']=[8,8,8]
        raw['seal']=b.old.seal({k:v for k,v in raw.items() if k!='seal'})
        with self.assertRaises(ValueError):
            b.verify(raw)
