"""Audit component production costs and cash flows without the reduced resource formula."""
import argparse
import importlib.util
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from . import contract_pool_audit as ca, marginal_routes as mr
from .record import close, digest, read, require

FILES = list(dict.fromkeys([*ca.FILES,*mr.FILES,Path(__file__).resolve()]))
PLAN = dict(ca.dp.PLAN,designs={k:mr.design(k) for k in mr.MAIN},second_seed=202612230103)
# First 32 common paths use the same signs as section 97. Independent batch uses new draws.


def detail(m,x,z):
    p = m.p
    a = z['active']
    q = z['q']
    dm = p.m_bar*np.expm1(x[:,1])
    X = (1-m.e)*x[:,19]+m.e*((1-m.late)*z['c']+m.late*x[:,5])/m.loss
    T = m.tau*X
    v = np.column_stack([z['toll_'+k] for k in mr.rd.ROUTES])
    f = np.column_stack([z['q_'+k] for k in mr.rd.ROUTES])-v
    feeds = np.column_stack([z['feed_'+k] for k in mr.rd.ROUTES])
    d = m.tau*(1-m.e+m.e/m.loss)*m.c0.commitment/m.c0.q
    tollcap = a[:,None]*d*m.mix
    owncap = a[:,None]*m.shares-tollcap
    r0 = m.c0.q/m.A
    mc0 = p.alpha_q*r0**m.b
    cost0 = mc0*r0/(1+m.b)
    # Independently add spend in each of the six plants. Use physical throughput
    # to calculate dG/dA at fixed tonnages rather than aggregate homogeneity.
    def group(units,cap,k,exposure):
        r = units/cap
        gap = r-r0
        marginal = mc0+k*gap
        per = cost0+mc0*gap+.5*k*gap**2
        outlay = cap*per+units*dm[:,None]*exposure
        return ((marginal+dm[:,None]*exposure),outlay.sum(1),
                ((per-r*marginal)*cap).sum(1)/a)
    mt,bill_t,act_t = group(v,tollcap,m.b*mc0/r0,1.)
    mo,bill_o,act_o = group(f,owncap,m.slopes,m.expo)
    reference = p.alpha_q*(q/a)**m.b
    cost = bill_t+bill_o-q*(dm+reference/(1+m.b))
    inc = mo[:,0]-reference-dm
    derivative = mt[:,0]-mo[:,0]
    entry = act_o+act_t+m.b*q*reference/(a*(1+m.b))
    nominal = m.xi*(T-m.theta*q)
    point = z['spot']+m.tau*(derivative+nominal)
    prepaid = point-m.share*z['U']+m.charge_store
    ordinary = (1-m.e)*x[:,19]
    early = z['earmarked']+z['client']
    seller = (z['spot']*(1-m.tau)*ordinary+z['fee']*m.tau*ordinary+
              (z['spot']-m.share*z['U'])*z['earmarked']+
              (z['fee']-m.share*z['U'])*z['client'])
    err = np.maximum.reduce([
        np.ptp(mt,axis=1),np.ptp(mo,axis=1),
        abs(v-T[:,None]*m.mix).max(1),abs(f.sum(1)+T-q),
        abs(z['fee']+.5*z['m']-z['spot']-nominal-derivative),
        abs(z['charge']-nominal-derivative),abs(z['seg_fee']-derivative),
        abs(z['point_price']-point),abs(z['advance_price']-prepaid),
        abs(seller+.5*z['m']*T+m.charge_store*early-point*ordinary-prepaid*early),
        abs(z['dispatch_cost']-cost),abs(z['dispatch_mc']-inc),
        abs(feeds-m.usable*(owncap+tollcap)).max(1),abs(z['batch_new']-X),
        abs(z['committed_own']+T-X),abs(z['unassigned']+X-q),
        abs(z['physical_delivery']-z['ds']-x[:,19])])
    floor = np.minimum.reduce([v.min(1),f.min(1),(tollcap*m.usable-v).min(1),
                               (owncap*m.usable-f).min(1),z['fee']-m.share*z['U'],
                               (p.m_bar+dm[:,None]*m.expo).min(1),z['unassigned']])
    return dict(error=err,floor=floor,cost=cost,mc=inc,entry=entry,charge=derivative,T=T)


def original(name):
    return 'same_all' if name.endswith('_all') else name


def frozen(name,root,old=None):
    """The all-pass-through cases have identical aggregate equations at every interior state."""
    key = original(name)
    path = root/key/'order6.npz'
    m = mr.engine(key).load(path)
    require(len(m.real)==6 and read(path.with_suffix('.json'))['order']==6,'Degree')
    if name!=key:
        obj = mr.engine(name)
        check = obj.Jets()
        for _ in range(2):
            check.extend()
        u = check.policy
        for a,b in [(u.base,m.base),*zip(u.real,m.real),*zip(u.hedges,m.hedges)]:
            close(abs(a-b).max(),0.,1.e-11)
        require(u.dispersion<1e-25 and m.dispersion<1e-25,'Common exposure')
        for k in ['H','load','mean_load']:
            close(getattr(u,k),getattr(m,k),1.e-13)
        u.real,u.hedges,u.prepared = m.real,m.hedges,m.prepared
        m = u
    return m,path,digest(path)


def driver():
    # Only replace the calculation of the six plant-level cells. All original
    # budgets, transitions, next-state conditions and two-period pricing tests remain.
    spec = importlib.util.spec_from_file_location(__package__+'._marginal_audit',ca.__file__)
    audit = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(audit)
    audit.detail = detail
    mod = audit.driver()
    mod.rd = SimpleNamespace(CASES=PLAN['designs'])
    mod.frozen,mod.PLAN,mod.FILES = frozen,PLAN,FILES
    return mod


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--root',type=Path,required=True)
    cli.add_argument('--name',choices=mr.MAIN,required=True)
    cli.add_argument('--out',type=Path,required=True)
    arg = cli.parse_args()
    driver().replay(arg.name,arg.root,None,arg.out)
