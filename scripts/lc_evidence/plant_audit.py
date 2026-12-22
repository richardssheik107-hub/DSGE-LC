"""Independent plant cost, toll settlement, envelope and dated inventory checks."""
import argparse
from copy import copy
import importlib.util
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from . import plant_jet as pj, marginal_audit as ma, queued_policy as qp
from .record import digest,require

pd,ca = pj.pd,ma.ca
parent = ca.parent
FILES = list(dict.fromkeys([*pj.FILES,*ma.FILES,Path(qp.__file__).resolve(),Path(__file__).resolve()]))
PLAN = dict(ma.PLAN,designs={k:dict(name=k,technology=pd.mr.design(k),plants=pd.LABELS)
                            for k in pd.NAMES})


def compact(m,x):
    # The reference energy bill uses a fictitious fleet with the weighted hours.
    y = x[:,:21].copy()
    y[:,20] = x[:,20:23]@m.shares
    return y


def detail(m,x,z):
    q,t = z['q'],z['toll']
    K = x[:,6]+x[:,9:11]@m.p.ramp_weights
    dm = m.p.m_bar*np.expm1(x[:,1])
    def col(key):
        return np.column_stack([z[key+'_'+i] for i in pd.LABELS])
    v,units,a = col('toll'),col('q'),col('a')
    own = units-v
    at = m.ded*m.mix*a
    ao = (m.shares-m.ded*m.mix)*a
    C = m.shares*K[:,None]
    op = m.shares*a
    last = m.shares*x[:,20:23]
    rise = op-last
    r0 = m.c0.q/m.A
    mc0 = m.p.alpha_q*r0**m.b
    def expense(tonnage,cap,slope,load):
        drift = tonnage/cap-r0
        price = mc0+slope*drift+dm[:,None]*load
        value = ((mc0*r0/(1+m.b)+mc0*drift+.5*slope*drift**2)*cap+
                 tonnage*dm[:,None]*load)
        return value,price,(value-price*tonnage)/cap
    bo,po,go = expense(own,ao,m.slopes,m.expo)
    bt,pt,gt = expense(v,at,mc0*m.b/r0,1.)
    operating = m.cscale*C*(op/C)**m.eta/m.eta
    adjust = m.chi*rise**2/(2*C)
    bill = (bo+bt+operating+adjust).sum(1)
    rent = (((m.eta-1)*operating+adjust)/C)@m.shares
    change = m.chi*rise/C
    entry = (ao*go+at*gt+m.eta*operating)/op+change
    fee = pt@m.mix-po[:,0]
    base = parent.op.au.cost(m,compact(m,x),z)
    ref = m.p.alpha_q*(q/K)**m.p.nu_q
    gap = bill-dm*q-ref*q/(1+m.p.nu_q)-base['extra']+.5*m.change*(z['j']-x[:,8])**2
    dr = rent-base['rent']-m.p.nu_q/(1+m.p.nu_q)*ref*q/K
    dc = po[:,0]-dm-ref-base['marginal']
    # Independently check increments relative to the first plant used in recover().
    first = parent.op.au.cost(m,x[:,:21],dict(z,active=a[:,0]))
    extra = gap+base['extra']-first['extra']
    X = (1-m.e)*x[:,19]+m.e*((1-m.late)*z['c']+m.late*x[:,5])/m.loss
    early = z['earmarked']+z['client']
    ordinary = (1-m.e)*x[:,19]
    point = z['spot']+m.tau*(m.xi*(t-m.theta*q)+fee)
    prepaid = point-m.share*z['U']+m.charge_store
    seller = (z['spot']*(1-m.tau)*ordinary+z['fee']*m.tau*ordinary+
              (z['spot']-m.share*z['U'])*z['earmarked']+
              (z['fee']-m.share*z['U'])*z['client'])
    def peak(mtx):
        return np.max(abs(mtx),axis=1)
    err = np.maximum.reduce([abs(a@m.shares-z['active']),abs(units.sum(1)-q),abs(t-m.tau*X),
                peak(v-t[:,None]*m.mix),peak(col('feed')-m.usable*op),np.ptp(po,axis=1),
                peak(col('entry')-entry),peak(col('change')-change),abs(z['seg_fee']-fee),
                abs(z['fee']+.5*z['m']-z['spot']-z['charge']),abs(z['point_price']-point),
                abs(z['advance_price']-prepaid),abs(z['dispatch_cost']-extra),
                abs(z['dispatch_rent']-dr-base['rent']+first['rent']),
                abs(z['dispatch_mc']-dc-base['marginal']+first['marginal']),
                abs(seller+.5*z['m']*t+m.charge_store*early-point*ordinary-prepaid*early),
                abs(z['unassigned']+X-q),abs(z['committed_own']+t-X),abs(z['batch_new']-X),
                abs(z['physical_delivery']-z['ds']-x[:,19])])
    floor = np.minimum.reduce([v.min(1),own.min(1),(m.usable*ao-own).min(1),
                (m.usable*at-v).min(1),z['unassigned'],(C-op).min(1),z['fee']-m.share*z['U'],
                (m.p.m_bar+m.expo*dm[:,None]).min(1)])
    return dict(entry=entry,change=change,base=base,charge=fee,T=t,error=err,floor=floor,
                cost=gap,mc=dc,rent=dr,active=a)


def audit(m,x,policy,today=None):
    x = np.atleast_2d(x)
    z = policy(x) if today is None else today
    y = m.successors(x,z)
    flat = y.reshape(-1,m.ns)
    f = policy(flat)
    a,b = detail(m,x,z),detail(m,flat,f)
    n = len(m.prob)
    controls = {k:v.reshape(len(x),n,*v.shape[1:]) for k,v in f.items()}
    system = m.conditions(x,z,controls,False).reshape(len(x),m.nu)
    def part(v,h):
        return dict(v,charge=v['charge']-h,fee=v['fee']-h)
    short = copy(m)
    short.ns,short.nu,short.npositive = 21,22,20
    history,projected = compact(m,x),compact(m,flat)
    def step(points,unused):
        require(np.array_equal(points,history),'Present')
        return projected.reshape(len(x),n,21)
    short.successors = step
    def reuse(points):
        require(np.array_equal(points,projected),'Transition')
        return part(f,b['charge'])
    def sdf(i):
        return m.p.beta*m.prob*(f['consumption'][:,i].reshape(-1,n)/z['consumption'][:,i,None])**(-m.p.gamma[i])
    extra = m.tau*(m.e/m.loss*a['charge']+(1-m.e)*np.sum(sdf(2)*b['charge'].reshape(-1,n),axis=1))
    wi = sdf(1)
    for i,item in enumerate(parent.audit(short,history,reuse,part(z,a['charge']))):
        sl = slice(i*n,(i+1)*n)
        r = item['raw'].copy()
        r['E09.production_foc'] -= a['mc'][i]
        r['E14.mature_envelope'] -= a['rent'][i]
        for j,c in enumerate(m.p.ramp_weights):
            r[f'E14.ramp_envelope_{j}'] -= c*a['rent'][i]
        for key,out in [('marginal','mc'),('rent','rent')]:
            r['current_'+key] -= a[out][i]
            r['next_'+key] = max(abs(f['delta_'+('MC' if key=='marginal' else key)][sl]-
                                  b['base'][key][sl]-b[out][sl]))
        entry = a['entry'][i]-wi[i]@b['change'][sl]
        ref = a['base']['effort'][i]+a['base']['adjust'][i]-wi[i]@b['base']['adjust'][sl]
        r['activation'] += entry@m.shares-ref
        for j,k in enumerate(pd.LABELS):
            r['activation_'+k] = entry[j]
            r['history_'+k] = max(abs(y[i,:,20+j]-a['active'][i,j]))
        cash = a['charge'][i]*a['T'][i]
        r['E33.budget_I'] += a['cost'][i]-cash
        r['E33.budget_D'] += cash
        r['E38.final_resources_redundant_audit'] -= a['cost'][i]
        r['due_shadow'] += extra[i]
        r['six_cells'] = a['error'][i]
        r['six_cells_next'] = max(b['error'][sl])
        r['raw_reduced'] = max(abs(system[i]))
        floor = min(item['floor'],a['floor'][i],min(b['floor'][sl]))
        require(np.isfinite([*r.values(),floor]).all(),'Nonfinite')
        key = max(r,key=lambda k:abs(r[k]))
        price = float(m.prob@f['spot'][sl])
        yield dict(item,raw={k:float(v) for k,v in r.items()},peak=float(abs(r[key])),
                   binding=key,forecast=price,premium=float(price-z['forward'][i]),
                   basis=float(z['forward'][i]-z['spot'][i]),floor=float(floor),
                   resource=float(r['E38.final_resources_redundant_audit']))


def driver():
    spec = importlib.util.spec_from_file_location(__package__+'._separate_plants',ca.__file__)
    obj = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(obj)
    obj.detail,obj.audit = detail,audit
    mod = obj.driver()
    mod.FILES,mod.PLAN,mod.rd = FILES,PLAN,SimpleNamespace(CASES=PLAN['designs'])
    base = mod.au.replay
    fields = [*mod.au.FIELDS,*['a_'+k for k in pd.LABELS]]
    def replay():
        z = base()
        z.FIELDS = fields
        return z
    def frozen(name,root,unused):
        eng = pj.engine(name)
        path = root/name/'order6.npz'
        m = eng.load(path)
        require(len(m.real)==6,'Degree')
        mod.oi = SimpleNamespace(op=SimpleNamespace(au=SimpleNamespace(
            rat=SimpleNamespace(Frozen=qp.frozen_class(eng)))))
        return m,path,digest(path)
    mod.au.replay,mod.au.FIELDS,mod.frozen = replay,fields,frozen
    return mod


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    for key in ('root','out'):
        cli.add_argument('--'+key,type=Path,required=True)
    cli.add_argument('--name',choices=pd.NAMES,required=True)
    a = cli.parse_args()
    driver().replay(a.name,a.root,None,a.out)
