"""#509 synthetic physical ledgers. No private records or solver calls."""
import unittest
from types import SimpleNamespace

import numpy as np

from scripts.lc_evidence import delivery_capacity_branches as routes


def artificial(n=2):
    p = SimpleNamespace(inventory_survival=.95,ramp_weights=(.45,.8))
    c0 = SimpleNamespace(q=.4,commitment=.125,spot=.6)
    m = SimpleNamespace(p=p,c0=c0,link=0.,e=.25,tau=.5,late=.25,usable=.8,
                        A=.8,kR=.6,expo=np.ones(3),slopes=np.ones(3),
                        shares=np.array([.45,.35,.2]),mix=np.array([.6,.2,.2]))
    m.ded = m.tau*c0.commitment*(1.-m.e+m.e/p.inventory_survival)/c0.q
    m.other = m.shares-m.ded*m.mix
    m.positive_anchor = np.ones(24)
    m.positive_anchor[[0,2,19,20,21]] = [.4,.125,.8,.75,.7]
    x,v = np.zeros((n,27)),np.zeros((n,32))
    x[:,0] = np.arange(n)
    x[:,[5,6,19]] = [.125,1.5,.125]

    def allocation(state,controls):
        y = m.positive_anchor*np.exp(controls[:,:24])
        Q,C,a = y[:,0],y[:,2],y[:,19:22]
        due = C*.75+state[:,5]*.25
        reserved = .25*due/.95
        batch = .75*state[:,19]+reserved
        T = .5*batch
        toll = T[:,None]*m.mix
        # Equal slopes and no input wedge give the same rate on each own line.
        share = a*m.other
        rate = (Q-T)/share.sum(1)
        own = share*rate[:,None]
        slots = a*m.shares*.8
        slack = np.column_stack((share*.8-own,a*m.ded*m.mix*.8-toll))
        z = dict(q=Q,c=C,due_next=due,batch_new=batch,client=.5*reserved,earmarked=.5*reserved,
                 toll=T,own=Q-T,active=a@m.shares,raw_rate=np.tile(rate[:,None],(1,3)),
                 space=slack,mult=np.zeros_like(slack))
        for j,k in enumerate(routes.ROUTES):
            z['a_'+k],z['feed_'+k] = a[:,j],slots[:,j]
            z['q_'+k],z['toll_'+k] = own[:,j]+toll[:,j],toll[:,j]
        return z

    def successors(state,z):
        y = np.repeat(state[:,None,:],16,axis=1)
        y[:,:,3] = np.arange(16)[None]
        return y

    m.successors = successors
    t = SimpleNamespace(m=m,allocation=allocation,extra=False)
    child = successors(x,None)[:,1::2].reshape(-1,27)
    u = np.repeat(v,8,axis=0)
    u[:,19] = np.linspace(-.05,.05,len(u))
    u[:,20] = -.5*u[:,19]
    return t,x,v,child,u


class CapacityBranchesTests(unittest.TestCase):
    def test_all_three_routes_conserve_tonnage_and_separate_dedicated_slots(self):
        t,x,v,_,_ = artificial()
        x[1,5]=.17
        out=routes.levels(t,x,v)
        self.assertEqual(set(out),{'q','capacity','owned','toll'})
        for series in out.values():
            self.assertEqual(series.shape,(2,3))
        np.testing.assert_allclose(out['q'],out['owned']+out['toll'])
        np.testing.assert_allclose(out['q'].sum(1),.4)
        np.testing.assert_allclose(out['capacity'][0],[.288,.21,.112])
        expected=.5*(.75*.125+.25*(.75*.125+.25*.17)/.95)
        np.testing.assert_allclose(out['toll'][1],expected*t.m.mix)
        self.assertNotAlmostEqual(out['toll'][1,0],out['toll'][0,0])

    def test_relative_levels_first_then_adjacent_changes(self):
        t,x,v,y,u=artificial()
        v[1,19]=.02
        result=routes.changes(t,x,v,y,u)
        self.assertEqual(result.shape,(2,8,2))
        before,after=t.allocation(x,v),t.allocation(y,u)
        for j in range(2):
            for k in range(8):
                i=8*j+k
                qratio=after['q_sc'][i]*before['q_mica'][j]/(after['q_mica'][i]*before['q_sc'][j])
                self.assertAlmostEqual(result[j,k,0],np.log(qratio))
                self.assertAlmostEqual(result[j,k,1],u[i,19]-u[i,20]-v[j,19]+v[j,20])
        self.assertGreater(np.max(abs(result[:,:,0]-result[:,:,1])),1.e-4)

    def test_dedicated_overload_despite_sufficient_total_capacity(self):
        t,x,v,_,_=artificial()
        t.m.positive_anchor[19:22]=.5
        # Both cells can bind at the same time, even with zero multipliers.
        out=routes.levels(t,x,v)
        np.testing.assert_allclose(out['q'],out['capacity'])
        t.m.positive_anchor[19:22]=.52
        x[:,19]=.18
        self.assertGreater(.52*.8,.4)
        with self.assertRaisesRegex(ValueError,'Six separate'):
            routes.levels(t,x,v)

    def test_broken_composition_and_hidden_route_cancellation(self):
        t,x,v,_,_=artificial()
        t.m.ded+=.01
        with self.assertRaises(ValueError):
            routes.levels(t,x,v)
        t,x,v,_,_=artificial()
        original=t.allocation
        def altered(x,v):
            z=original(x,v)
            z['q_sc']+=.002
            z['q_salt']-=.002
            return z
        t.allocation=altered
        with self.assertRaisesRegex(ValueError,'Own plus toll'):
            routes.levels(t,x,v)

    def test_bad_order_pair_and_nonfinite_values_are_rejected(self):
        t,x,v,y,u=artificial()
        for a,b in [(y[:-1],u[:-1]),(y[::-1],u[::-1]),(y.reshape(2,8,-1)[::-1].reshape(-1,27),u)]:
            with self.assertRaises(ValueError):
                routes.changes(t,x,v,a,b)
        for a,b in [(x[:,:26],v),(x,v[:,:31]),(x[:0],v[:0])]:
            with self.assertRaises(ValueError):
                routes.levels(t,a,b)
        v[0,0]=np.nan
        with self.assertRaises(ValueError):
            routes.levels(t,x,v)


if __name__=='__main__':
    unittest.main()
