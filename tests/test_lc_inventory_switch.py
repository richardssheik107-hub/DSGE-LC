import unittest

from scipy.optimize import brentq

from scripts.lc_evidence import inventory_switch as s


class StockChoice(unittest.TestCase):
    def test_scalar_against_complementarity(self):
        r = dict(a=.96,beta=.97,d=.3,u=1.1,fixed=.02,convex=.08)
        a,b,d = r['a'],r['beta'],r['d']
        for q in [.1,.35,.85]:
            for price in [.6,.95]:
                for pre in [0.,q/2,q,1.2*q]:
                    def gap(i):
                        U = r['u']*max(d*(q-(1-a)*i-pre)-a*i,0.)
                        net = price-d*U
                        return net+r['fixed']+r['convex']*i-a*b*(net+U)
                    I = brentq(gap,0.,q) if gap(0)<0 else 0.
                    z = s.invert(r,price,q,pre)
                    self.assertAlmostEqual(z['free'],I/q,10)
                    self.assertAlmostEqual(z['gap'],gap(I),10)
                    self.assertEqual(z['limit']>pre/q,I>0)

    def test_zero_is_economic(self):
        r = s.read(s.OUT)['technology']
        v = s.invert(r,.56,.21,0.)
        x = .21*v['limit']
        self.assertGreater(x,0)
        self.assertGreater(s.invert(r,.56,.21,x-.001)['free'],0)
        self.assertAlmostEqual(s.invert(r,.56,.21,x)['free'],0)
        self.assertGreater(s.invert(r,.56,.21,x+.001)['gap'],0)

    def test_old_lot_is_not_reprocessed(self):
        v = s.read(s.OUT)
        r = v['technology']
        for key,z in v['pairs'].items():
            t,c = z['inventory'],z['case']
            self.assertAlmostEqual(t['old'],c['early_second']*c['second']*t['order']/r['a']/t['q'])
            self.assertAlmostEqual(t['total'],t['new']+t['old']+t['free'])
            self.assertAlmostEqual(t['total'],t['reserved']+t['client']+t['free'])
            self.assertAlmostEqual(t[key],v['target'][key])
            self.assertGreater(t['free'],0)

    def test_grid_and_witnesses(self):
        v = s.validate(s.read(s.OUT))
        self.assertEqual([z['zero'] for z in v['grid']],[36,8])
        self.assertEqual(v['target']['free'],0)
        for r in v['pairs'].values():
            self.assertEqual(r['raw']['failed'],16)
            self.assertLess(r['minimum'],0.)
        for r in v['brackets']:
            self.assertLess(r['left']['new'],r['left']['limit'])
            self.assertGreater(r['right']['new'],r['right']['limit'])

    def test_invalid_support(self):
        with self.assertRaises(ValueError):
            s.invert(s.read(s.OUT)['technology'],.56,.2,-.1)
