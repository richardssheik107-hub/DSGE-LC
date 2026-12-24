"""232. Reconcile signs, cash and fee bounds directly from the primitive private branches."""
import sys
import unittest
from copy import deepcopy
from pathlib import Path

import numpy as np

from scripts.lc_evidence import call_off_margin as cm
from scripts.lc_evidence.record import digest,read,require


class TestCallOffMargin(unittest.TestCase):
    def test_direction(self):
        g = cm.margin(np.array([3.,1.,2.]),np.ones(3),np.full((3,2),2.),
                      np.ones((3,2)),np.array([[.2,.8]]*3))
        np.testing.assert_allclose(g,[1.,-1.,0.])
        np.testing.assert_allclose(cm.fees(g),[[0,1,0],[1,0,0],[1,1,0]])

    def test_complete(self):
        v = cm.validate(read(cm.OUT))
        for c in v['cases']:
            self.assertEqual(c['stock_failures'],0)
            self.assertEqual(c['full']['switching'],16)
            self.assertEqual(c['cost_check']['opposite'],1920)
            self.assertEqual(c['full']['flat'],0)
            self.assertEqual(c['full']['advance'],932)
            self.assertEqual(c['full']['postpone'],988)
            self.assertGreater(c['cost_check']['min_use'],0.)
            for _,_,lo,hi in c['cost_check']['initial']:
                self.assertGreater(lo,0.)
                self.assertLess(hi,0.)

    def test_no_lost_states(self):
        v = read(cm.OUT)
        for k in ('advance','positive','n'):
            w = deepcopy(v)
            w['cases'][0]['full'][k] -= 1
            with self.assertRaises(ValueError):
                cm.validate(w)


def local(src,out):
    prior = read(src/'audit.json')
    result = cm.validate(read(out/'audit.json'))
    require(result==read(cm.OUT) and prior==read(cm.op.OUT),'Archive version')
    for r in result['cases']:
        s = str(r['factor'])
        f,h = src/s/'branches.npz',out/(s+'.npz')
        require(r['input']==digest(f) and r['output']==digest(h),'File identity')
        with np.load(f) as a,np.load(h) as b:
            raw,data = dict(a),dict(b)
        x = raw['x']
        lo,hi = -.1875*x[:,:,5],.5625*x[:,:,5]
        np.testing.assert_allclose(lo,-data['last'],atol=1.e-14,rtol=0.)
        np.testing.assert_allclose(hi,data['first'],atol=1.e-14,rtol=0.)
        # Independent central derivative in d at fixed old prices, discount
        # factors, technology and all other quantities. This is a private
        # buyer's deviation, not a market-clearing alternative allocation.
        P = raw['now_spot']+.5*raw['now_charge']
        F = raw['next_spot']+.5*raw['next_charge']
        R = raw['now_pb']*raw['now_yb']
        S = raw['next_pb']*raw['next_yb']
        w = .99*(raw['now_consumption'][:,:,None]/raw['next_consumption'])**2
        L = x[:,:,19]
        LF = .75*raw['now_c']+.25*x[:,:,5]
        def gain(d):
            curr = R*np.expm1(.1*np.log1p(-d/L))+d*P
            later = S*np.expm1(.1*np.log1p(d/LF)[:,:,None])-d[:,:,None]*F
            return curr+(later*w).mean(-1)
        step = 1.e-5*np.minimum(-lo,hi)
        g = (gain(-step)-gain(step))/(2*step)
        np.testing.assert_allclose(g,data['gap'],atol=1.e-10,rtol=0.)
        require((g>1.e-8).sum()==r['full']['advance'] and
                (g<-1.e-8).sum()==r['full']['postpone'],'Directions')
        indicator = (g*raw['eps'][raw['tape'].T,1]) < -1.e-8
        require(indicator.sum()==r['cost_check']['opposite'],'Shock labels')
        for i,j,a,b in r['cost_check']['initial']:
            np.testing.assert_allclose([g[0,i],g[0,j]],[a,b],rtol=0.,atol=1.e-10)
            # Pair only the initial period; other shocks and states must agree.
            np.testing.assert_allclose(np.delete(x[0,i],1),np.delete(x[0,j],1),atol=1.e-12,rtol=0.)
            require(x[0,i,1]<0.<x[0,j,1],'Material sign reversal')
        # No manufactured inventory change: moving part of this order reverses
        # at the next date. Do not put a physical survival factor on the order.
        for d in (lo,hi):
            fresh = .75*L-d
            future = .75*LF+d
            np.testing.assert_allclose(fresh+future,.75*(L+LF),atol=1.e-14,rtol=0.)
            require(min(fresh.min(),future.min())>0.,'Fresh tonnage')
        for k,denom in [('unit',1.),('point_bp',P/10000.),('spot_bp',raw['now_spot']/10000.)]:
            target = g/denom
            for idx,(name,u) in enumerate([('postpone',(-target).clip(0)),
                                          ('advance',target.clip(0)),('either',abs(target))]):
                np.testing.assert_allclose(u,data[k][idx],atol=2.e-6,rtol=0.)
                stats = r['thresholds'][name][k]
                np.testing.assert_allclose(np.percentile(u,[0,50,95,100]),stats['levels'],
                                           atol=2.e-6,rtol=0.)
                require(list(np.unravel_index(u.argmax(),u.shape))==stats['peak_at'],'Fee trigger')
        print(s,'1920 buyer deviations, 8 cost pairs, 9 fee distributions verified')


if __name__=='__main__':
    if sys.argv[1:2]==['--local']:
        local(Path(sys.argv[2]),Path(sys.argv[3]))
    else:
        unittest.main()
