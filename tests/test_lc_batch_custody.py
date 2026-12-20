import unittest
import numpy as np

from scripts.lc_evidence import batch_custody as bc
from scripts.lc_evidence import custody_matching as cm


class BatchCustodyTests(unittest.TestCase):
    def test_public(self):
        v = bc.validate(bc.read(bc.OUT))
        self.assertEqual(len(v['cases']),45)
        self.assertEqual(sum(r['support']['minimum']>0 for r in v['cases']),16)
        self.assertEqual(sum(r['raw']['failed'] for r in v['cases']),720)
        self.assertTrue(all(abs(r['raw']['ledger'])<1e-12 for r in v['cases']))
        self.assertGreater(sum(not r['interior'] for r in v['cases']),0)
        v['cases'][4]['raw']['derivative'] = 1.
        with self.assertRaises(ValueError):
            bc.validate(v)

    def test_follow_one_order(self):
        for j in [0,18,41,44]:
            c = list(bc.designs())[j]
            m = bc.Custody(**c)
            a,e,l,w = m.loss,m.e,m.late,m.two
            u = m.physical(0,0,1.)
            v = m.physical(u[0],1.,0)
            z = m.physical(v[0],0.,0.)
            self.assertAlmostEqual(u[1],0.)
            self.assertAlmostEqual(v[4],a*u[3])
            self.assertAlmostEqual(v[1]+a*u[2],1-l)
            self.assertAlmostEqual(z[1]+a*v[2]+a**2*u[3],l)
            self.assertAlmostEqual(u[3],w/a**2)
            self.assertAlmostEqual(v[2],(l-w)*e/a)
            self.assertAlmostEqual(v[0],l)
            self.assertAlmostEqual(z[0],0.)

    def test_stationary_shadow_and_payment(self):
        for j in [0,13,19,29,44]:
            m = bc.Custody(**list(bc.designs())[j])
            x = m.center[None]
            z = m.recover(x,m.positive_anchor[None],np.zeros((1,3)))
            f = {k:v[:,None] for k,v in z.items()}
            r = m.conditions(x,z,f,False,np.ones(1))
            self.assertLess(max(abs(r)),1e-10)
            bill = m.charge_store*(z['one']+z['two']+z['kept'])
            resources = z['consumption'].sum(1)+bill+sum(z[k] for k in ('cq','cj','storage','ac','extra'))
            np.testing.assert_allclose(z['output'],resources,atol=1e-12)
            self.assertAlmostEqual(z['physical'][0],z['inv'][0]+z['one'][0]+z['two'][0]+z['kept'][0])

    def test_local_unknowns(self):
        v = cm.validate(cm.read(cm.OUT))
        good = [z for z in v['cases'] if z['supported']]
        self.assertEqual(len(good),16)
        self.assertGreater(min(z['weekly_last']['all']['uncapped']['value'] for z in good),.5)
        self.assertGreater(min(z['monthly']['all']['bounded']['value'] for z in good),.5)
        self.assertAlmostEqual(min(z['monthly']['all']['uncapped']['value'] for z in good),0.)
        v['cases'][4]['monthly']['all']['bounded']['dual'] = 1.
        with self.assertRaises(ValueError):
            cm.validate(v)

    def test_constant_quantity_solution(self):
        sol = bc.read(bc.OUT)['cases'][4]
        base = sol['anchor']
        q = np.ones(9)
        for title,r in [('all',1.),('seller',.5)]:
            y = q*(base['free']+r*(base['customer']+base['reserved']))
            score,x = cm.match(sol,q,q*0,y,title,'bounded')
            self.assertAlmostEqual(score['value'],0.,places=7)
            np.testing.assert_allclose(x['stock'],y,atol=1e-8)

    def test_routes_on_a_random_history(self):
        m = bc.Custody(**list(bc.designs())[18])
        n = 9
        g = cm.program(list(bc.designs())[18],n,1.)
        v = np.random.default_rng(54).uniform(.1,.3,3*n+4)
        C = v[:n+2]
        L = (1-m.late)*C[1:-1]+m.late*C[:-2]
        _,D,U,V,H = m.physical(L,C[1:-1],C[2:])
        for k,data in [('ordinary',D),('one',U),('two',V),('old',H)]:
            np.testing.assert_allclose(g[k]@v,data,atol=1e-14)
        stock = g['stock']@v
        q = g['q']@v
        np.testing.assert_allclose((g['flex']@v+L)[1:],(q-stock)[1:]+m.loss*stock[:-1],atol=1e-14)
