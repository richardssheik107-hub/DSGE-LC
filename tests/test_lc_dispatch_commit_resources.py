"""Small synthetic tests for #793. No private archive is required."""
from unittest import TestCase, main

import numpy as np
from scipy.optimize import brentq

from scripts.lc_evidence import dispatch_commit_resources as case


def static_example():
    r = dict(lag=np.ones(2),alpha_n=np.array([.30,.32]),alpha_s=np.array([.35,.34]),
             alpha_c=np.array([.25,.26]),A=np.array([1.05,.91]),a0=np.array([.87,1.01]),
             al=np.array([1.,1.1]),epsilon=np.array([1.7,2.2]),chi=np.ones(2),
             eta=np.ones(2),gamma=np.ones((2,4)),flex_k=np.array([.15,.2]),
             flex_star=np.array([.9,1.05]))
    u = np.linspace(.6,1.5,16).reshape(2,8)
    for s,shape in (('1',(2,8)),('2',(2,8,8))):
        val = u if s=='1' else np.broadcast_to(u[...,None],shape)
        for k,y in dict(P=1.+.1*val,Q=.8+.1*val,picked=.7+.1*val,omega=.4+.11*val).items():
            r[k+s] = y
    return r


def budget_example():
    shape = (1,8)
    r = dict(lag=np.array([1.]),al=np.ones(1),volume=np.ones(1),debt_floors=-np.ones((1,3)))
    for k,y in dict(P=2.,flex=.75,q_point=.2,q_advance=.2,point=1.,advance=1.,wage=1.,
                    nw=3.,Q=1.,pb=1.5,yb=2.,nd=1.,bond=.95,old_F=2.,dispatch_bill=.125,
                    ac=.125,real_cost=.5,output=4.,collateral=.2,collateral_lo=.1,
                    collateral_hi=.2,collateral_room_lo=0.,collateral_room_hi=0.).items():
        r[k+'1'] = np.full(shape,y)
    for k,y in dict(old_bonds=(-.6,0.,.4,.2),next_bonds=(0.,0.,0.,0.),
                    old_h=(-.3,.3,0.),h=(-.3,.3,0.),cons=(2.4,.65,.25,.2)).items():
        r[k+'1'] = np.broadcast_to(y,(*shape,len(y))).copy()
    return r


class CommitResourcesTest(TestCase):
    def test_static_vector_matches_independent_price_index(self):
        r = static_example()
        f = np.linspace(.8,1.3,128).reshape(2,8,8)
        result = case.static_at(r,f,suffix='2')
        self.assertEqual(result['wage'].shape,(2,8,8))
        for i in np.ndindex(f.shape):
            row = i[0]
            P,L,Q,omega = (r[k+'2'][i] for k in ('P','picked','Q','omega'))
            a0,al,A,ell,fs,fc,eps,k,star = (r[x][row] for x in
                ('a0','al','A','alpha_n','alpha_s','alpha_c','epsilon','flex_k','flex_star'))
            R = (P+k*max(f[i]-star,0.))*f[i]/fs
            def index(w):
                production = A*(ell*R/w)**ell*f[i]**fs*L**fc
                return (1.-omega)*(w/a0)**(1.-eps)+omega*(R/production)**(1.-eps)-1.
            w = brentq(index,1.e-6,100.)
            self.assertAlmostEqual(result['wage'][i],w,places=11)
            N = result['nd'][i]+result['y0'][i]/a0+Q/al
            self.assertAlmostEqual(result['consumption_W'][i],w/N,places=11)
        one = {k:r[k][1] for k in r}
        np.testing.assert_allclose(case.static_at(one,f[1],suffix='2')['output'],result['output'][1])

    def test_physical_zero_is_not_an_interior_static_input(self):
        r = static_example()
        with self.assertRaisesRegex(ValueError,'CES supports'):
            case.static_at(r,np.zeros((2,8)))

    def test_budgets_and_financial_signs(self):
        r = budget_example()
        case._budget(r,'1')
        r['cons1'][0,4,2] += .03
        with self.assertRaisesRegex(ValueError,'E33'):
            case._budget(r,'1')
        r = budget_example()
        r['collateral_lo1'][0,4] = .3
        with self.assertRaisesRegex(ValueError,'Distinct'):
            case._budget(r,'1')

    def test_signed_roster_contract(self):
        h = 'a'*64
        self.assertEqual(len(case.signature()),64)
        good = {day:h for day in case.DAYS}
        self.assertEqual(case._manifest(h,{'768':h,'789':h},good)['counts']['second'],13824)
        with self.assertRaisesRegex(ValueError,'dependency roster'):
            case._manifest(h,{'768':h,'789':h},dict(reversed(tuple(good.items()))))


if __name__=='__main__':
    main()

