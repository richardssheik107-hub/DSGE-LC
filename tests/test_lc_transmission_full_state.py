"""Portable checks for the independent T6 replay, without archived simulations."""
from itertools import chain,combinations_with_replacement
from math import comb
from types import SimpleNamespace
import unittest

import numpy as np

from scripts.lc_evidence import transmission_full_state as fs


def sparse(d):
    """Ordinary T6 polynomial, evaluated independently as explicit monomials."""
    ns = d+3
    m = SimpleNamespace(dim=d,nu=24 if ns==23 else 22,ns=ns,real=[None]*6,
                        hedges=[None]*5,findex=16,p=SimpleNamespace(ramp_weights=(.3,.6)),
                        k0=1.,base=np.zeros(ns),widths=np.ones(ns))
    m.npositive = m.nu-2
    m.positive_anchor = np.ones(m.npositive)
    m.base[6] = 1.
    m.base[14:17] = [-.15,.1,.9]
    m.c0 = SimpleNamespace(spot=.9)
    m.positive_anchor[4] = m.c0.spot
    w = comb(d+5,6)
    keys = np.fromiter(chain.from_iterable(combinations_with_replacement(range(d),6)),
                       np.int32,count=w*6).reshape(w,6)
    rng = np.random.default_rng(120+d)
    choose = np.unique(np.r_[rng.choice(w,200),np.flatnonzero(np.sum(keys==d-1,axis=1)>=4),
                             np.flatnonzero(np.sum((keys==11)|(keys==12),axis=1)>=5)])
    m.prepared = np.zeros((m.nu,w))
    m.prepared[:,choose] = rng.normal(size=(m.nu,len(choose)))*.01
    x = m.base+rng.uniform(-.22,.22,size=(5,ns))
    def direct():
        z = (x-m.base)/m.widths
        K = x[:,6]+x[:,9:11]@m.p.ramp_weights
        z[:,6] = (1-1/K)
        p = x[:,16]
        for _ in range(4):
            settlement = (x[:,14:16]*(p-x[:,16])[:,None]+m.base[14:16]*(.9-p)[:,None])
            z[:,12:14] = x[:,12:14]+settlement
            k = [0,1,2,*range(4,14),*range(17,m.ns)]
            idx = np.column_stack([z[:,k],np.ones(len(x))])
            vals = np.prod(idx[:,keys[choose]],axis=2)@m.prepared[:,choose].T
            controls = m.positive_anchor*(1+vals[:,:m.npositive])
            p = controls[:,4]
        h = m.base[14:16]+vals[:,m.npositive:]
        return controls,np.column_stack([h,-h.sum(1)])
    return m,x,direct


def raw(m,x):
    y = np.tile(m.positive_anchor,(len(x),1))
    y[:,2] *= 1.001
    y[:,17] += .00001
    if m.ns==23:
        y[:,20] *= .998
        y[:,21] *= 1.002
    z = m.recover(x,y,np.tile([-.2,.07,.13],(len(x),1)))
    z['settlement_error'] = np.zeros(len(x))
    return z


class FullTransmission(unittest.TestCase):
    def test_all_dimensions_and_wealth_powers(self):
        for d in (18,19,20):
            m,x,direct = sparse(d)
            ref,pos = direct()
            y,h,_ = fs.Polynomial(m).solve(x)
            np.testing.assert_allclose(y,ref,atol=3.e-14,rtol=0)
            np.testing.assert_allclose(h,pos,atol=3.e-14,rtol=0)

    def test_all_owners_and_lags(self):
        for label in ['common','active_buffer','equal','energy_update']:
            m = fs.tr.model(label)
            x = np.tile(m.center,(16,1))
            x[:,:4] += fs.kernel(m)
            x[:,11:14] += [.001,-.003,.002]
            x[:,14:17] += [.2,-.07,.001]
            x[:,17] += .002
            x[:,19] *= .999
            z = raw(m,x)
            b = fs.budgets(m,x,z)
            np.testing.assert_allclose(b[:,:3],z['next_bonds'][:,:3],atol=1.e-14,rtol=0)
            np.testing.assert_allclose(b.sum(1),z['raw_bond_sum'],atol=1.e-14,rtol=0)
            expected = fs.state_law(m,x,z,b)
            full = np.repeat(expected[:,None],16,axis=1)
            full[:,:,:4] += fs.kernel(m)
            np.testing.assert_allclose(full,m.successors(x,z),atol=1.e-14,rtol=0)

    def test_corrupt_wealth_construction_and_holdings(self):
        model = fs.tr.model('active_buffer')
        tape = fs.tp.tapes()
        x = np.tile(model.center,(256,1))
        def rule(a):
            return raw(model,a)
        draw = np.repeat(tape[0,:,1],16)
        y = model.successors(x,rule(x))[np.arange(256),draw]
        obs = np.zeros((256,fs.tr.L))
        obs[:,[fs.tr.J[k] for k in fs.KEYS]] = fs.current_fields(model,y,rule(y),draw)
        def drift(z):
            data = dict(states=z[None],data=obs[None])
            return fs.block(model,rule,dict(x1=x),data,tape,0,True)[0]
        self.assertLess(max(drift(y)),1.e-13)
        bad = y.copy()
        for j in (6,11,14,16,17,21,22):
            bad[j,j] += .02
        gaps = drift(bad)
        for j in (6,11,14,16,17,21,22):
            self.assertAlmostEqual(gaps[j],.02)

    def test_grid_and_count(self):
        self.assertEqual(len(fs.PARTS),9)
        self.assertEqual(fs.tr.POINTS,272+8*35*256)
        for k in range(8):
            for t in fs.PLAN['grid']:
                a,b = fs.grid(k,t)
                self.assertEqual(a//16,b//16)
                self.assertIn(a^b,(4,8))
                self.assertTrue(0<=min(a,b)<max(a,b)<256)
