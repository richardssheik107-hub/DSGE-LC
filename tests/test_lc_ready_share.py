"""Portable checks; --local replays every 223 state, adverse sequence and quote window."""
import sys
import unittest
from copy import deepcopy
from pathlib import Path

import numpy as np

from scripts.lc_evidence import ready_share as rs
from scripts.lc_evidence.record import digest,read,require


class TestReadyShare(unittest.TestCase):
    def test_anchors_and_shadow_price(self):
        v = rs.validate(read(rs.OUT))
        for e,r in v['cases'].items():
            a,t = r['anchor'],r['technology']
            prepaid = float(e)*a['c']/.99
            rush = .25*(a['q']-.01*a['inv']-prepaid)-.99*a['inv']
            self.assertAlmostEqual(a['hurry'],rush)
            self.assertAlmostEqual(a['dual'],a['spot']*(1-.99**2)+.02+.05*a['inv']-
                                   t['urgency']*rush*(.25+.75*.99**2))
            self.assertEqual(r['binding'],float(e)>.55)
            self.assertLess(a['months']['physical'],v['surveys']['monthly']['mean'])
            for w in r['windows'].values():
                self.assertEqual(w['half']['concurrent']['inside'],0)
                self.assertEqual(w['half']['timing']['counts']['post_joint']['previous'],0)
        for key,n,count in [('0.7',1,2301),('0.85',9,0)]:
            s = v['cases'][key]['support']
            self.assertEqual(s['witness']['step'],n)
            self.assertEqual(s['failures'],count)
            self.assertFalse(s['support_holds'])

    def test_only_advance_changes(self):
        a,b = rs.Branch(.1),rs.Branch(.85)
        for name in ('p','late','share','kI','kR','kB','ded','u','tau'):
            self.assertEqual(getattr(a,name),getattr(b,name))
        self.assertEqual(a.raw.c0.commitment,b.raw.c0.commitment)
        self.assertEqual(a.e,.1)
        self.assertEqual(b.e,.85)
        self.assertEqual(rs.Branch(.25).e,.25)
        with self.assertRaises(ValueError):
            rs.Branch(.33)

    def test_inconsistent_claims(self):
        v = read(rs.OUT)
        for label,k,val in [('quality','neutral',1),('technology','late',.5),
                            ('support','witness',None),('support','failures',0)]:
            u = deepcopy(v)
            u['cases']['0.7'][label][k] = val
            with self.assertRaises(ValueError):
                rs.validate(u)


def moments(y,j):
    p,q,i = np.diff(y[:,[0,1,j]],axis=0).T
    b = y[2:,8]-y[2:,0]
    x = np.column_stack([p[1:],q[1:],b])
    z = np.column_stack([i[1:],i[:-1],y[1:-1,j]])
    R = np.corrcoef(np.column_stack((z,x)).T)[:3,3:]
    data = np.column_stack((z,b))
    design = np.column_stack((np.ones(14),p[1:],q[1:]))
    res = data-design@np.linalg.lstsq(design,data,rcond=None)[0]
    return np.column_stack((R,np.corrcoef(res.T)[:3,3]))


def independent(base,out):
    v = rs.validate(read(out/'audit.json'))
    require(v==read(rs.OUT),'Released and local records')
    x = rs.mj.observations(base,base/'夜间推进_20261223')[0][[9,11,33,35],:15]
    raw = np.zeros((4,16,9))
    raw[:,1:,:3] = np.cumsum(x[:,:,:3],axis=1)
    raw[:,1:,8] = raw[:,1:,0]+x[:,:,3]
    np.testing.assert_allclose([moments(y,2) for y in raw],v['observed'],atol=1.e-10,rtol=0.)
    require(rs.fc.scale(base)==v['surveys'],'Survey scale')
    tape = np.concatenate([read(rs.cl.lm.lr.OUT)[k]['tape'] for k in ('paired','fresh','additional')])
    for e,r in v['cases'].items():
        path = out/(e+'.npz')
        require(digest(path)==r['archive'],'Archive hash')
        with np.load(path) as archive:
            d = dict(archive)
        m = rs.Branch(float(e))
        require(np.array_equal(d['tape'],tape),'Draw sequence')
        shock = np.array(m.p.shock_scales)
        state = np.zeros((48,120,27))
        for t in range(1,120):
            state[:,t] = state[:,t-1]@d['transition'].T
            state[:,t,:4] += shock*m.eps[tape[:,t-1]]/m.scale[:4]
        np.testing.assert_allclose(state,d['states'],atol=1.e-12,rtol=0.)
        # Independent central difference of physical ledgers, with direct
        # producer discounting in the omitted inventory Euler equation.
        def evaluate(u):
            x = d['center']+m.scale*u
            y = d['anchor']*np.exp(u@d['policy'].T)
            z = m.recover(x,y,np.tile(d['holdings'],(len(x),1)))
            return x,z

        def observations(u):
            x,z = evaluate(u)
            xf,f = evaluate(u@d['transition'].T)
            sdf = .99*(f['consumption'][:,1]/z['consumption'][:,1])**(-m.p.gamma[1])
            cur = z['spot']-.25*z['U']+.02+.05*z['inv']+m.kI*(z['inv']-x[:,18])
            future = .99*(f['spot']+.75*f['U'])+m.kI*(f['inv']-xf[:,18])
            columns = [z[k] if k=='inv' and r['binding'] else np.log(z[k]) for k in rs.cl.NAMES[:9]]
            return np.column_stack(columns+[np.log(z['forward']/z['spot']),
                                   np.log(z['inv']+z['earmarked']),cur-sdf*future])

        h = 1.e-4
        a = np.eye(27)*h
        diff = 8*(observations(a)-observations(-a))-observations(2*a)+observations(-2*a)
        J = diff.T/(12*h)
        np.testing.assert_allclose(J,d['jacobian'],atol=5.e-10,rtol=0.)
        step = 2.e-3
        def directional(v):
            dx = step*v
            return (8*(observations(dx)-observations(-dx))-
                    observations(2*dx)+observations(-2*dx))/(12*step)
        panels = np.stack([directional(u) for u in state])
        np.testing.assert_allclose(d['opening'][:,1:],.99*r['anchor']['half']*
                                   (1+panels[:,:-1,10]),atol=1.e-11,rtol=0.)
        np.testing.assert_allclose(panels,d['panels'],atol=2.e-10,rtol=0.)
        if r['binding']:
            slack = r['anchor']['dual']+panels[:,:,11]
            trace = r['support']['witness']
            u = np.zeros(27)
            for seq,tgt in zip(trace['signs'],trace['slack'][1:],strict=True):
                u = d['transition']@u
                u[:4] += shock*seq/m.scale[:4]
                require(abs(r['anchor']['dual']+J[11]@u-tgt)<1.e-10,'Adverse path')
            np.testing.assert_allclose(d['center']+m.scale*u,trace['trigger'],atol=1.e-12,rtol=0.)
        else:
            slack = r['anchor']['inv']*(1+panels[:,:,2])
        np.testing.assert_allclose(slack,d['slack'],atol=2.e-10,rtol=0.)
        require(np.array_equal(slack < -1.e-10,d['bad']),'Every failed state')
        for tag,starts in [('early',[20,36]),('late',[60,76,92])]:
            for k,j in [('inv',2),('half',10),('physical',5)]:
                if r['binding'] and k=='inv':
                    continue
                stats = np.array([moments(y[t:t+16],j) for t in starts for y in panels])
                np.testing.assert_allclose(stats,d[tag+'_'+k],atol=2.e-7,rtol=0.)
                summary = r['windows'][tag][k]['timing']
                np.testing.assert_allclose(np.median(stats,axis=0),summary['median'],atol=2.e-7,rtol=0.)
                require(rs.counts(stats,np.array(v['observed']))==summary['counts'],'Quote counts')
        print(e,'5760 states, multiplier, opening inventories and all timing windows verified')


if __name__=='__main__':
    if sys.argv[1:2]==['--local']:
        independent(Path(sys.argv[2]),Path(sys.argv[3]))
    else:
        unittest.main()
