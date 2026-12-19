import unittest
from itertools import product

import numpy as np

from scripts.lc_evidence import region_effects as e,price_clock as c


class TestFactorial(unittest.TestCase):
    def test_coefficients(self):
        s=np.array(list(product([-1,1],repeat=4)))
        w=e.walsh(s)
        y=np.zeros((4,16,3,2))
        y[:,:,:,0]=np.arange(4)[:,None,None]+2*s[None,:,0,None]+3*s[None,:,0,None]*s[None,:,1,None]
        a,_=e.transform(y,w)
        self.assertTrue((a[:,1,:,0]==2).all())
        self.assertTrue((a[:,5,:,0]==3).all())
        self.assertTrue((e.comparison(a)[:,0,:,0]==5).all())
        with self.assertRaises(ValueError):
            e.walsh(np.ones_like(s))

    def test_full_calendar(self):
        for months in (69,42):
            m=e.Batch()
            m.push(np.zeros((2,16,months,len(e.FIELDS))))
            grid=list(e.result_lines(m,e.LABELS,'anchor'))
            self.assertEqual(len(grid),4*months*29)
            self.assertEqual({(r['shock'],r['h'],r['variable']) for r in grid},
                             set(product(e.LABELS,range(months),e.FIELDS)))
            with self.assertRaises(ValueError):
                list(e.result_lines(m,e.LABELS,'anchor',[months]))

    def test_se(self):
        v=np.random.default_rng(2715).normal(size=(128,8,4))
        m=e.Batch()
        for batch in np.split(v,[8,44,67,112]):
            m.push(batch)
        np.testing.assert_allclose(m.mu,v.mean(axis=0),atol=1e-14)
        np.testing.assert_allclose(m.se(),v.std(axis=0,ddof=1)/np.sqrt(128.),atol=1e-14)

    def test_receipts(self):
        from scripts.lc_evidence import region_comparison as v
        facts=v.validate(v.read(v.OUT))
        self.assertTrue(facts['passed'])
        self.assertEqual(len(facts['matched']),16)
        self.assertEqual(len(facts['examples']),16)
        self.assertLess(max(x['max_gap'] for x in facts['premium']),3.e-11)
        main=e.validate(e.read(e.OUT))
        hist=e.validate(e.read(e.HOUT),True)
        self.assertEqual(main['weights'],hist['weights'])
        self.assertEqual(main['totals']['n'],main['n']*16*e.rp.T)
        self.assertEqual(hist['totals']['n'],hist['n']*16*e.H['H']*len(hist['prefixes']))
        for k in ('z_omega','z_m'):
            quantity=next(x for x in facts['matched'] if x['shock']==k and x['variable']=='Q')
            if k=='z_omega':
                self.assertGreater(quantity['minimum'],0)
            else:
                self.assertLess(quantity['maximum'],0)

    def test_replay(self):
        from scripts.lc_evidence import region_repeat as repeat
        receipt=repeat.validate(repeat.read(repeat.OUT))
        self.assertEqual(sum(x['blocks'] for x in receipt.values()),336)
        x=dict(t0='a',t1='b',workers=10,plan='v1',parts={'a':'1'})
        self.assertEqual(repeat.signature(x),repeat.signature(dict(x,t0='f',t1='g',workers=3)))
        self.assertNotEqual(repeat.signature(x),repeat.signature(dict(x,parts={'a':'2'})))
        self.assertNotEqual(repeat.signature(x),repeat.signature(dict(x,plan='v2')))

    def test_time_rule(self):
        s=[np.array([10.,16.]),np.array([12.,15.,17.]),np.array([14.,18.])]
        g=np.array([-.3,.2])
        r,_=c.examine(s,np.ones(3),g,'test',1)
        self.assertEqual(r['ranks'],4)
        ratios=[np.cov(np.diff(np.log(a)),g)[0,1]/np.var(g,ddof=1) for a in product(*s)]
        self.assertAlmostEqual(min(ratios),r['lo_independent'])
        self.assertAlmostEqual(max(ratios),r['hi_independent'])

    def test_calendar(self):
        r=c.validate(c.read(c.OUT))
        self.assertEqual(r['nonempty'],1396)
        self.assertEqual(r['cases'][0]['ranks'],150)
        self.assertLess(r['max_gap'],1e-6)
