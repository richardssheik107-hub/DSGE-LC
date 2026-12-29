"""#758. Pure synthetic checks of scale, dates, inventory carry and sibling layout."""
import unittest

import numpy as np

from scripts.lc_evidence import dispatch_pair_inputs as p


def sample(n=8):
    def layer(shape,prev,free):
        def value(x):
            return np.full(shape,x,dtype=float)
        return dict(w=value(1/8),q=value(1),flex=value(.6),picked=value(.1),
                    batch=value(.2),toll=value(.1),free=value(free),prev_stock=value(prev),
                    stock=value(.99*prev+.3),free_floor=value(.2),
                    own=np.full(shape+(3,),.3),slots=np.full(shape+(3,),.5),
                    installed=np.full(shape+(3,),.7),ore=np.full(shape+(2,),.4),
                    ore_floor=np.full(shape+(2,),.12))
    first = layer((n,8),1.,.5)
    second = layer((n,8,8),1.29,.695)
    first['free_floor'] /= .99
    return dict(first=first,second=second)


class PairTests(unittest.TestCase):
    def test_calendar(self):
        self.assertEqual(len(p.DAYS),20)
        self.assertNotIn('2025-03',p.DAYS)
        self.assertNotIn('2026-06',p.DAYS)
        self.assertEqual(sum(64 if d=='2026-03' else 8 for d in p.DAYS),216)
        self.assertEqual(len(p.signature()),64)

    def test_normal_and_delayed_shapes(self):
        for n in (1,8,64):
            data=sample(n)
            self.assertIs(p.validate(data,n),data)
            self.assertEqual(len(p.flat(data)),30)
            self.assertEqual(data['second']['own'].shape,(n,8,8,3))
            self.assertEqual(data['first']['ore'].shape,(n,8,2))

    def test_single_descendant_protects_entire_history(self):
        data=sample()
        k=(3,5,7)
        data['second']['free_floor'][k]=.01
        with self.assertRaises(AssertionError):
            p.validate(data,8)
        data['first']['free_floor'][3,5]=.01/.99
        data['second']['ore_floor'][k+(1,)]=.05
        with self.assertRaises(AssertionError):
            p.validate(data,8)
        data['first']['ore_floor'][3,5,1]=.05
        p.validate(data,8)

    def test_wrong_sibling_weights_and_negative_inputs(self):
        for key in ('w','slots','installed','free','ore_floor'):
            data=sample()
            data['second'][key].flat[0]=0.
            with self.subTest(field=key),self.assertRaises((ValueError,AssertionError)):
                p.validate(data,8)

    def test_reset_and_shape_errors(self):
        data=sample()
        data['second']['prev_stock'][:]=1.
        data['second']['stock'][:]=1.29
        with self.assertRaises(AssertionError):
            p.validate(data,8)
        data=sample()
        data['second']['ore']=data['second']['ore'][...,0]
        with self.assertRaises(ValueError):
            p.validate(data,8)

    def test_reference_limits_match_first_period(self):
        a=sample()['first']
        day='2025-08'
        ref=dict(day=np.full(8,day),q_base=a['q'],w=a['w'],h_base=np.ones(8),
                 low=a['q']-a['free_floor'],
                 high=np.tile(np.array([1.44,1.64,1.60,2.20])[None,:,None],(8,1,8)))
        p.link755(a,ref,day)
        ref['high'][2,3,6]-=.1
        with self.assertRaises(AssertionError):
            p.link755(a,ref,day)

    def test_manifest_and_edition_guard(self):
        digests={d:'1'*64 for d in p.DAYS}
        expected=p.summary('source',digests)['fingerprint']
        changed=dict(digests)
        changed[p.DAYS[3]]='2'*64
        self.assertNotEqual(expected,p.summary('source',changed)['fingerprint'])
        with self.assertRaises(ValueError):
            p.summary('source',dict(reversed(list(digests.items()))))
        with self.assertRaises(ValueError):
            p.directory(p.ROOT,'A')
        with self.assertRaises(ValueError):
            p.directory(p.ROOT.parent,'C')


if __name__ == '__main__':
    unittest.main()
