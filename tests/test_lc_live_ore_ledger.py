"""#409. Finite-difference real costs, household cash and the original two root families."""
import argparse
from pathlib import Path
import unittest

import numpy as np

from scripts.lc_evidence import live_ore_ledger as books, live_ore_event as event
from scripts.lc_evidence.record import require
from tests.test_lc_live_cap_book import anchor


def close(a,b,tol=1.e-12):
    np.testing.assert_allclose(a,b,atol=tol,rtol=0.)


def quantities(z, key):
    return np.column_stack([z[key+'_'+k] for k in ('sc','mica','salt')])


def targets(m,x,z,w):
    """Take actual route costs back to the common unconstrained own rate."""
    a, toll = quantities(z,'a'), quantities(z,'toll')
    y = quantities(z,'q')-toll
    cap = a*m.other
    h = cap/m.slopes
    bare = (z['q']-z['toll']-cap.sum(1)*m.c0.q/m.A)/h.sum(1)
    benchmark = m.c0.q/m.A+bare[:,None]/m.slopes
    marginal = w+z['mult'][:,:3]+np.c_[z['raw_rho'],np.zeros(len(x))]
    recovered = y/cap+(marginal-z['raw_raise'][:,None])/m.slopes
    close(recovered,benchmark)
    close(.5*((y-benchmark*cap)**2/h).sum(1), z['raw_dispatch'])
    close((y*w).sum(1),z['ore_extra'])
    close(z['raw_end'],x[:,25:27]+z['raw_buy']-y[:,:2]/m.feed0)
    return y,toll,a


def numerical(m,x,z,w):
    """Perturb physical controls on each node separately, holding end-feed stocks fixed."""
    y,t,a = targets(m,x,z,w)
    p = m.p
    K = (x[:,6]+x[:,9:11]@p.ramp_weights)[:,None]
    r = m.c0.q/m.A
    u = p.alpha_q*r**m.b
    material = p.m_bar*np.exp(x[:,1])
    lam, psi = np.split(z['mult'],2,axis=1)

    def primal(own,toll,active):
        # The common bar material is priced on both blocks. Vary ingoing
        # feed one for one with own use, preserving the end inventory.
        end = z['raw_end']
        arrivals = own[:,:2]/m.feed0 + end - x[:,25:27]
        cost = .5*((m.kR*(arrivals-1.)**2+m.kB*end**2)@m.feed0)
        cost += (own*w).sum(1)+material*(own+toll).sum(1)
        for qty,cap,k,rent in ((own,active*m.other,m.slopes,lam),
                                (toll,active*m.ded*m.mix,m.b*u/r,psi)):
            d = qty-r*cap
            cost += (u*r*cap/(1+m.b)+u*d+.5*k*d**2/cap+rent*(qty-m.usable*cap)).sum(1)
        running = m.cscale*K*(active/K)**m.eta/m.eta
        return cost+(running+.5*m.chi*(active-x[:,20:23])**2/K)@m.shares

    step = 2.e-6
    for i in range(3):
        axis = np.eye(3)[i]*step
        # One additional self-produced tonne. Strip out the physical
        # production adjustment penalty, which is outside line cost.
        total = (primal(y+axis,t,a)-primal(y-axis,t,a))/(2*step)
        mc = z['delta_MC']+p.alpha_q*(z['q']/K[:,0])**p.nu_q
        close(total, material+mc, 2.e-9)
        # One additional customer tonne displaces one own tonne.
        seg = (primal(y-axis,t+step*m.mix,a)-primal(y+axis,t-step*m.mix,a))/(2*step)
        close(seg,z['seg_fee'],2.e-9)
        # Holding physical volumes fixed excludes any direct ore rent.
        entry = (primal(y,t,a+axis)-primal(y,t,a-axis))/(2*step*m.shares[i])
        close(entry,quantities(z,'entry')[:,i],2.e-9)


class OreLedger(unittest.TestCase):
    def test_nested(self):
        t,x,z = anchor(False,2)
        z['mult'] = np.zeros((2,6))
        previous = books.base.detail(t,x,z)
        d = books.detail(t,x,z,np.zeros((2,3)))
        self.assertEqual(d.keys(),previous.keys())
        self.assertLess(max(d['acc']),1.e-13)
        for k in ('slack','dual','floor','settle'):
            close(d[k],previous[k])
        for bad in [np.ones((2,3)),np.zeros((2,2)),np.full((2,3),np.nan),np.zeros((2,3),complex)]:
            with self.assertRaises(ValueError):
                books.detail(t,x,z,bad)
        with self.assertRaises(ValueError):
            books.detail(t,x,z,np.tile([.01,0.,0.],(2,1)))

    def test_bill_and_cash(self):
        t,x,z = anchor(False,5)
        m = t.m
        w = np.array([[0.,0.,0.],[.03,-.01,0.],[-.015,.005,0.],[-.008,-.012,0.],[.03,.01,0.]])
        bonds = z['next_bonds'].copy()
        cq = z['cq'].copy()
        fee = z['fee'].copy()
        z = event.dispatch(m,z,np.zeros((5,6)),w[:,:2])
        own,toll,a = targets(m,x,z,w)
        cost = z['cq']-cq
        close(cost,z['raw_dispatch']+z['raw_cost']+z['ore_extra'])
        close(z['fee']-fee,-z['raw_raise'])
        self.assertGreater(np.max(abs((w*toll).sum(1))),1.e-6)
        self.assertTrue(min(cost)<0.<max(cost))
        # Check every household. Extra input goes to resource costs only.
        revenue = (z['fee']-fee)*z['toll']
        close((z['next_bonds']-bonds)*z['bond_price'][:,None],
              np.c_[np.zeros(len(x)),revenue-cost,-revenue,cost])
        d = books.detail(t,x,z,w)
        close(d['errors']['E33.budget_F'],cost)
        close(d['errors']['E38.final_resources_redundant_audit'],-cost)
        # Balance the off-equilibrium test payment with final consumption
        # only for this static audit. This is not an equilibrium solution.
        z['consumption'][:,3] -= cost
        z['raw_bond_sum'][:] = 0.
        self.assertLess(books.detail(t,x,z,w)['acc'].max(),1.e-13)

    def test_primal_derivatives_and_faults(self):
        t,x,z = anchor(False,3)
        m = t.m
        x[:,1] += [-.06,.01,.05]
        y = np.tile(m.positive_anchor,(3,1))
        y[:,19:22] *= np.array([1.02,.98,.97])
        y[:,22:24] *= [1.01,.99]
        z = m.recover(x,y,np.zeros((3,3)))
        w = np.array([[.012,-.01,0.],[-.015,.02,0.],[.009,.001,0.]])
        dual = np.array([[.001,0.,0.,0.,.001,0.],[.002,.001,0.,0.,.003,.002],[0.]*6])
        z = event.dispatch(m,z,dual,w[:,:2])
        numerical(m,x,z,w)
        d = books.detail(t,x,z,w)
        # Off-equilibrium positive multipliers must be caught even when
        # all cost gradients and volumes agree.
        self.assertGreater(d['errors']['product_own_sc'][0],1.e-8)
        for k in ['ledger_fee','entry_sc','entry_mica','ledger_raw_raise','ledger_activation',
                  'ledger_ore_extra','ore_resource_shift','ledger_line_expense','ledger_dispatch_cost',
                  'E33.budget_I','E33.budget_D','ledger_cq','invoice','raw_cost_equal','bond_ledger']:
            close(d['errors'][k],0.)
        z['ore_extra'][0] += (w[0]*quantities(z,'toll')[0]).sum()
        z['entry_mica'][1] -= m.usable*m.other[1]*w[1,1]/m.shares[1]
        z['fee'][2] += .5*w[2,0]
        z['next_bonds'][2,1] += .01
        d = books.detail(t,x,z,w)
        for i,field in enumerate(('ledger_ore_extra','entry_mica','ledger_fee','E33.budget_I')):
            self.assertGreater(abs(d['errors'][field][min(i,2)]),1.e-7)



def local(study):
    """Zero-cost original roots plus frozen controls under all dated cost and plan scenarios."""
    entries = event.signals(study,'A')
    require(len(entries)==14, 'Repricing calendar')
    for index in range(len(event.P['cases'])):
        t,v = event.build(study,index,'A')
        original = t.original
        states = t.state(v)
        count, worst = 0,0.
        for level,(x,row) in enumerate(zip(states,v,strict=True)):
            z = t.allocation(x,row)
            d = books.detail(original,x[:,:27],z,np.zeros((len(x),3)))
            prior = books.base.detail(original,x[:,:27],z)
            close(d['acc'],prior['acc'],1.e-11)
            close(d['floor'],prior['floor'],1.e-11)
            require(np.max(d['acc'])<=1.e-8 and np.max(d['settle'])<=1.e-12, 'Original tree')
            count += len(x)
        # Reuse the supplied root controls. The changed cost at these
        # controls induces the original resource and financial residuals.
        data = [event.initial(t,k,item,1.) for k in event.P['designs'] for item in entries]
        x = np.stack(data)
        z = t.allocation(x,np.repeat(v[0],len(x),axis=0))
        w = np.c_[x[:,27:29],np.zeros(len(x))]
        close(w[:,:2]@t.m.feed0,0.)
        numerical(t.m,x[:,:27],z,w)
        d = books.detail(original,x[:,:27],z,w)
        gap = z['bond_price']*z['raw_bond_sum']
        for k,err in d['errors'].items():
            if k=='E33.budget_F':
                err = err+gap
            elif k=='E38.final_resources_redundant_audit':
                err = err-gap
            elif k.startswith(('product_','min_','primal_negative_','dual_negative_')):
                continue
            worst = max(worst,float(np.max(abs(err))))
            require(worst<1.e-10,'Price-only replay: '+k)
        require(np.max(abs(gap))>1.e-7,'Frozen controls must not be classified as solutions')
        y = t.move(x,z)
        require(y.shape==(len(x),8,29) and not np.any(y[:,:,27:]),'No relative price persistence')
        print(index,count,'original nodes,',len(x),'frozen-control revaluations, account difference',worst)


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--local',type=Path)
    args,rest = cli.parse_known_args()
    if args.local:
        local(args.local)
    else:
        unittest.main(argv=[__file__,*rest])
