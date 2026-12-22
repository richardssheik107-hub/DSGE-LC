import copy
import unittest

import numpy as np

from scripts.lc_evidence import ore_index_check as ck
from scripts.lc_evidence import short_chain_check as verify
from scripts.lc_evidence import lag_invoice as lag

paths = ck.indexed
cr = lag.cr
sc = verify.sc


class InvoiceTest(unittest.TestCase):
    def test_account(self):
        for reference in ['spot','forward']:
            m = paths.oi.Linked(reference,1.)
            x = m.center[None]
            y = m.positive_anchor[None].copy()
            y[0,4] *= 1.02
            y[0,5] *= .99
            h = np.zeros((1,3))
            a = m.recover(x,y,h)
            base = paths.oi.jets.sr.Starts.recover(m,x,y,h)
            amt = (.02 if reference=='spot' else -.01)*m.p.m_bar
            self.assertAlmostEqual(a['index_fee'][0],amt)
            diff = (a['next_bonds']-base['next_bonds'])*a['bond_price'][0]
            np.testing.assert_allclose(diff[0],a['q'][0]*amt*np.array([1,-1,0,0]),atol=1e-13)
            for key in ('cq','fee','toll','extra','raw_bond_sum'):
                np.testing.assert_array_equal(a[key],base[key])
            f = {k:r[:,None] for k,r in a.items()}
            eq = m.conditions(x,a,f,False,np.ones(1))
            orig = paths.oi.jets.sr.Starts.conditions(m,x,a,f,False,np.ones(1))
            expected = np.zeros(m.nu)
            expected[3] = -amt
            np.testing.assert_allclose(eq-orig,expected,atol=1e-13)

    def test_paths(self):
        a = paths.validate(paths.read(paths.OUT))
        b = ck.validate(ck.read(ck.OUT))
        self.assertTrue(all(r['accepted'] for r in a['cases'].values()))
        self.assertEqual(sum(s['count'] for case in b['cases'].values() for s in case.values()),8328)
        bad = copy.deepcopy(b)
        bad['policies'][1] = bad['policies'][0]
        with self.assertRaises(ValueError):
            ck.validate(bad)
        for case in b['cases'].values():
            self.assertTrue(all(row['minimum_net']>0 for row in case.values()))

    def test_lags(self):
        m = lag.Invoice('prior_pair',4.)
        x = m.center[None].copy()
        x[0,21:] *= np.array([1.1,.98])
        y = m.positive_anchor[None]
        z = m.recover(x,y,np.zeros((1,3)))
        self.assertAlmostEqual(z['unit'][0],m.p.m_bar*.04)
        xp = m.successors(x,z)[0]
        np.testing.assert_allclose(xp[:,21],z['spot'][0])
        np.testing.assert_allclose(xp[:,22],x[0,21])
        self.assertEqual(len(np.unique(xp,axis=0)),16)

    def test_restrictions(self):
        a = cr.validate(cr.read(cr.OUT))
        b = lag.validate(lag.read(lag.OUT))
        self.assertEqual(sum(x['support'] for x in b['results']),21)
        self.assertTrue(all('chain' in r for r in a['groups']['index']))
        self.assertEqual(sum(x['support'] for x in a['groups']['delivery']),63)
        r = a['market']['real_close']
        self.assertLess(max(x['chain']['error_width'] for x in b['results']),r['omit_range'])
        bad = copy.deepcopy(b)
        bad['results'][-1]['sources'][1] += 1e-5
        with self.assertRaises(ValueError):
            lag.validate(bad)


class MonthlyTest(unittest.TestCase):
    def test_futures_price(self):
        a = np.zeros((69,5,4))
        a[:,0,0] = .8**np.arange(69)
        a[:,4,0] = .8*a[:,0,0]
        info = cr.chain(a)
        self.assertAlmostEqual(info['error_width'],2.)
        self.assertAlmostEqual(info['surprise'],1.)
        a[5,4,0] += .003
        with self.assertRaises(ValueError):
            cr.chain(a)

    def test_trajectory(self):
        signs = np.random.default_rng(1234).choice([-1.,1.],(32,69,4))
        a = np.zeros((69,5,4))
        a[:,0] = np.power([.2,.5,.8,.98],np.arange(69)[:,None])
        a[:-1,4] = a[1:,0]
        raw = (signs.reshape(32,-1)@sc.build(a).T).reshape(-1,3,20)
        np.testing.assert_allclose(raw[:,2]-raw[:,1],signs[:,49:]@a[0,0],atol=1e-12)
        v = sc.measure(raw)
        np.testing.assert_allclose(verify.trial(a,signs),[v['now'],v['future']],atol=1e-12)

    def test_independent_check(self):
        v = sc.validate(sc.read(sc.OUT))
        u = verify.validate(verify.read(verify.OUT))
        self.assertEqual(len(u['results']),42)
        self.assertTrue(all(z['count']['surprise']==z['count']['spread']==0 for z in v['cases']))
        self.assertEqual(sum(z['count']['joint']>0 for z in v['cases']),1)
        bad = copy.deepcopy(u)
        bad['results'][0]['joint']['tenth_close'] += 1
        with self.assertRaises(ValueError):
            verify.validate(bad)
