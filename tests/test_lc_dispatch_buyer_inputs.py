"""Independent toy accounts for the signed #768 input contract."""
import hashlib
import tempfile
import unittest
from pathlib import Path

import numpy as np

from scripts.lc_evidence import dispatch_buyer_inputs as o


def fixture(day):
    n = o.base.size(day)
    a, due, H, I = .99,.4,.0375,.1
    advance = .25*due/a
    batch = .75*due+advance
    r = dict(a=a,Cprev=due,C=due,due=due,due_next=due,q_point=.75*due,q_advance=advance,
             reserve=advance,batch=batch,held=H,picked=due-H+a*H,free=I,free0=I,
             storage_linear=.01,flex=.6,flex_star=.5,flex_k=.5,share=.25,u=1.5,tau=.5,
             P=.9,old_F=.9,F=.9,old_position=0.,charge=.12,fee=.7,adjustment=.01,
             old_bond=.05,debt_floor=-.5,next_bond=.05,bond=.98,alpha_n=.5,alpha_s=.25,
             alpha_c=.15,phi=.1,fixed_factor=1.,wage=1.,a0=1.,al=4.,epsilon=2.,omega=.8,
             old_bond_W=.05,next_bond_W=.05,debt_floor_W=-.5,gamma_W=1.5,eta=2.,
             collateral_rate=.2,collateral_room=.098,fin_next_bond=.1,volume=1.,unit=.1,
             beta=.98,material=.2,storage_quadratic=.4,k_stock=2.)
    r['Q'] = batch+r['flex']+(1.-a)*I
    r['U'] = o.urgency(r,r['flex'])
    r['held_fee'] = r['storage_linear']*H
    r['storage_advance'] = r['storage_linear']*advance
    r['advance_U_slope'] = -advance*r['share']
    r.update(o.price_terms(r,r['flex'],r['U']))
    rev = r['flex_price']*r['flex']/r['alpha_s']
    nd = r['alpha_n']*rev/r['wage']
    r['A'] = r['ab'] = rev/(nd**r['alpha_n']*r['flex']**r['alpha_s']*r['picked']**r['alpha_c'])
    levels = o.static_at(r,r['flex'])
    levels.pop('ces')
    r.update(levels)
    r['consumption_W'] = r['old_bond_W']+r['wage']*r['nw']-r['bond']*r['next_bond_W']
    r['chi'] = r['wage']/(r['nw']**r['eta']*r['consumption_W']**r['gamma_W'])
    r['capacity'] = o.capacity_at(r,r['flex'],r['U'])
    r['consumption'] = r['capacity']-r['bond']*(r['next_bond']-r['debt_floor'])
    c = np.array([1.,r['consumption'],.8])
    r.update(position=np.zeros(3),position_lo=-np.ones(3),position_hi=np.ones(3),
             mass=np.full(3,r['beta']),value=np.full(3,r['F']),wedge=np.zeros(3),side=np.zeros(3),
             gamma=np.array([1.,1.5,2.]),owner_consumption=c,M=np.full((8,3),r['beta']),
             weight=np.full((8,3),.125),p_next=np.full(8,r['F']),c_next=np.broadcast_to(c,(8,3)))
    out = dict(pair=np.repeat(np.arange(8,dtype=float),n//8),
               parent=np.tile(np.arange(n//8,dtype=float),8),lag=np.full(n,o.base.lag(day),dtype=float))
    for suffix,shape in (('',(n,)),('2',(n,8))):
        for k in o.NODE+o.OWNER+o.KERNEL:
            out[k+suffix] = np.broadcast_to(r[k],shape+np.shape(r[k])).copy()
    return out


def anchors(r):
    fields = 'P Q free held reserve batch picked flex U'.split()
    extras = 'F bond share u storage_linear storage_quadratic free0'.split()
    earlier = {k:r[k] for k in fields+extras+o.ADDRESS+['a']}
    later = {k:r[k+'2'].ravel() for k in fields+extras}
    for k,key in (('M','M'),('w','weight'),('position','position')):
        earlier[k] = r[key][...,0]
        y = r[key+'2'][...,0]
        later[k] = y.reshape(-1,*y.shape[2:])
    earlier['k'] = r['k_stock']
    later['k'] = r['k_stock2'].ravel()
    later['P2'] = r['p_next2'].reshape(-1,8).copy()
    return earlier,later


class BuyerInputs(unittest.TestCase):
    def test_static_foc_costs_and_buyer_cap(self):
        r = fixture('2024-08')
        r = {k:v[0] for k,v in r.items()}
        r['old_position'] = .2
        f,P,w = .7,1.02,1.08
        U = o.urgency(r,f)
        bill = o.price_terms(r,f,U,spot=P)
        self.assertAlmostEqual(bill['point'],P+.5*r['charge'])
        self.assertAlmostEqual(bill['advance'],P+.5*r['charge']-.25*U+.01)
        self.assertAlmostEqual(bill['receiving'],.5*.5*(f-.5)**2)
        self.assertAlmostEqual(bill['dispatch_bill'],bill['receiving']+.01*r['held'])
        static = o.static_at(r,f,spot=P,wage=w)
        B = static['pb']*static['yb']
        self.assertAlmostEqual(r['alpha_s']*B,f*bill['flex_price'])
        self.assertAlmostEqual(r['alpha_n']*B,w*static['nd'])
        self.assertAlmostEqual(static['nw'],static['nd']+static['y0']/r['a0']+r['Q']/r['al'])
        self.assertNotAlmostEqual(static['ces'],0.)
        self.assertAlmostEqual(bill['settlement'],.2*(P-r['old_F']))
        cash = (r['old_bond']+.2*(P-r['old_F'])+B-w*static['nd']-.97*r['debt_floor']-P*f-bill['invoice_point']
                -bill['invoice_advance']-r['adjustment']-bill['dispatch_bill'])
        self.assertAlmostEqual(o.capacity_at(r,f,U,spot=P,bond=.97),cash)

    def test_only_advance_invoice_responds_to_urgency(self):
        r = {k:v[0] for k,v in fixture('2024-08').items()}
        f,U = r['flex'],r['U']
        b0 = o.price_terms(r,f,U)
        b1 = o.price_terms(r,f,U+.2)
        self.assertAlmostEqual(b1['invoice_advance']-b0['invoice_advance'],.2*r['advance_U_slope'])
        self.assertEqual(b1['invoice_point'],b0['invoice_point'])
        self.assertEqual(b1['dispatch_bill'],b0['dispatch_bill'])
        self.assertAlmostEqual(o.capacity_at(r,f,U+.2)-o.capacity_at(r,f,U),-.2*r['advance_U_slope'])
        self.assertEqual(o.urgency(r,f,free_open=100.),0.)
        with self.assertRaises(ValueError):
            o.static_at(r,0.)

    def test_order_clocks_and_signatures(self):
        self.assertEqual(len(o.signature()),64)
        for day,n in (('2024-08',8),('2026-03',64)):
            r = fixture(day)
            self.assertIs(o.validate(r,day),r)
            expected = (n,8,8,3)
            self.assertEqual(r['weight2'].shape,expected)
            self.assertTrue(np.allclose(r['weight2'].sum(2),1.))
            earlier,later = anchors(r)
            o.link(r,earlier,later)
            later['P2'][-1,-1] += .1
            with self.assertRaises(AssertionError):
                o.link(r,earlier,later)

    def test_cash_technology_finance_and_worker_tampering(self):
        day = '2024-08'
        names = ('advance_U_slope','dispatch_bill','capacity','capacity2','consumption_W2','wage',
                 'old_F2','held_fee2','omega2','M','weight2','position_hi2','old_position2','nw2')
        for key in names:
            with self.subTest(key=key):
                r = fixture(day)
                r[key].flat[-1] += .1
                with self.assertRaises((ValueError,AssertionError)):
                    o.validate(r,day)

    def test_private_name_and_manifest_coverage(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(o.directory(tmp,'A'),Path(tmp).resolve()/'buyer768'/'A')
        with self.assertRaises(ValueError):
            o.directory(o.ROOT,'A')
        yes = hashlib.sha256(b'input').hexdigest()
        inputs = {'760':yes,'764':yes}
        files = dict.fromkeys(o.DAYS,yes)
        self.assertEqual(o.summary(yes,inputs,files)['counts'],o.COUNTS)
        for bad in ({},dict.fromkeys(reversed(o.DAYS),yes),dict(files,**{o.DAYS[0]:'g'*64})):
            with self.assertRaises(ValueError):
                o.summary(yes,inputs,bad)


if __name__ == '__main__':
    unittest.main()
