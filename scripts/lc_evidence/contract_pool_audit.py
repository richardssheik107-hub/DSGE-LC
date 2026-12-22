"""Full raw-residual audit of customer processing with separate line capacity."""
import argparse
import importlib.util
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from . import contract_pool as cp, dispatch_paths as dp
from .record import digest, require

parent = dp.au.parent
FILES = list(dict.fromkeys([*dp.FILES,*cp.FILES,Path(dp.__file__).resolve(),Path(__file__).resolve()]))


def detail(m,x,z):
    """Rebuild each of six cells from levels, with no aggregate cost shortcut."""
    T = m.tau*((1-m.e)*x[:,19]+m.e/m.loss*((1-m.late)*z['c']+m.late*x[:,5]))
    Q,A = z['q'],z['active']
    qt = np.stack([z['toll_'+k] for k in cp.rd.ROUTES],axis=1)
    qo = np.stack([z['q_'+k] for k in cp.rd.ROUTES],axis=1)-qt
    ft = np.stack([z['feed_'+k] for k in cp.rd.ROUTES],axis=1)
    dedicated = m.tau*(1-m.e+m.e/m.loss)*m.c0.commitment/m.c0.q
    at = A[:,None]*dedicated*np.array(cp.TOLL)
    ao = A[:,None]*np.array(cp.rd.SHARES)-at
    own = ao.copy()
    own[:,1] *= np.exp(-x[:,1])
    mt,mo = [m.p.alpha_q*(q/k)**m.b for q,k in [(qt,at),(qo,own)]]
    reference = m.p.alpha_q*(Q/A)**m.b
    cost = (np.sum(qt*mt+qo*mo,axis=1)-reference*Q)/(1+m.b)
    derivative = mt[:,0]-mo[:,0]
    nominal = m.xi*(T-m.theta*Q)
    point = z['spot']+m.tau*(derivative+nominal)
    prepaid = point-m.share*z['U']+m.charge_store
    ordinary = (1.-m.e)*x[:,19]
    early = z['earmarked']+z['client']
    seller = (z['spot']*(1-m.tau)*ordinary+z['fee']*m.tau*ordinary+
              (z['spot']-m.share*z['U'])*z['earmarked']+
              (z['fee']-m.share*z['U'])*z['client'])
    err = np.maximum.reduce([
        abs(qt.sum(1)-T),abs(qo.sum(1)+T-Q),np.ptp(mt,axis=1),np.ptp(mo,axis=1),
        abs(z['fee']+.5*z['m']-z['spot']-nominal-derivative),
        abs(z['charge']-nominal-derivative),abs(z['seg_fee']-derivative),
        abs(z['point_price']-point),abs(z['advance_price']-prepaid),
        abs(seller+.5*z['m']*T+m.charge_store*early-point*ordinary-prepaid*early),
        abs(z['dispatch_cost']-cost),abs(z['dispatch_mc']-mo[:,0]+reference),
        abs(ft-m.usable*(own+at)).max(1),abs(z['batch_new']-T/m.tau),
        abs(z['committed_own']+T-z['batch_new']),abs(z['unassigned']+z['batch_new']-Q),
        abs(z['physical_delivery']-z['ds']-x[:,19])])
    floor = np.minimum.reduce([qt.min(1),qo.min(1),(at*m.usable-qt).min(1),
                               (own*m.usable-qo).min(1),(ao-own*m.usable).min(1),
                               z['fee']-m.share*z['U'],z['unassigned']])
    return dict(error=err,floor=floor,cost=cost,mc=mo[:,0]-reference,
                entry=-m.b*cost/A,charge=derivative,T=T)


def audit(m,x,policy,today=None):
    x = np.atleast_2d(x)
    z = policy(x) if today is None else today
    flat = m.successors(x,z).reshape(-1,m.ns)
    f = policy(flat)
    a,b = detail(m,x,z),detail(m,flat,f)
    n = len(m.prob)
    controls = {k:v.reshape(len(x),n,*v.shape[1:]) for k,v in f.items()}
    system = m.conditions(x,z,controls,False).reshape(len(x),m.nu)
    # Evaluate old subexpressions at the original part of the fee. Recover
    # every increment below from the six physical flows. Choices are frozen.
    def part(v,h):
        return dict(v,charge=v['charge']-h,fee=v['fee']-h)
    def reuse(points):
        require(np.array_equal(points,flat),'Transition changed')
        return part(f,b['charge'])

    weight = m.prob*m.p.beta*(f['consumption'][:,2].reshape(-1,n)/z['consumption'][:,2,None])**(-m.p.gamma[2])
    extra = m.tau*(m.e/m.loss*a['charge']+(1-m.e)*np.sum(weight*b['charge'].reshape(-1,n),axis=1))
    old = parent.op.au.cost(m,flat,f)
    for i,item in enumerate(parent.audit(m,x,reuse,part(z,a['charge']))):
        sl = slice(i*n,(i+1)*n)
        r = item['raw'].copy()
        r['E09.production_foc'] -= a['mc'][i]
        r['current_marginal'] -= a['mc'][i]
        r['next_marginal'] = max(abs(f['delta_MC'][sl]-old['marginal'][sl]-b['mc'][sl]))
        r['activation'] += a['entry'][i]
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


def two_step(m,x,policy):
    x = np.atleast_2d(x)
    a = policy(x)
    y = m.successors(x,a).reshape(-1,m.ns)
    f = policy(y)
    z = m.successors(y,f).reshape(-1,m.ns)
    g = policy(z)
    n = len(m.prob)
    def prices(v,s):
        surcharge = detail(m,s,v)['charge']
        price = v['spot']+m.tau*(m.xi*(v['toll']-m.theta*v['q'])+surcharge)
        advance = m.e/m.loss*(price-m.share*v['U']+m.charge_store)
        surplus = m.p.alpha_c*v['pb']*v['yb']/s[:,19]-(1-m.e)*price
        return advance,surplus
    pre,_ = prices(a,x)
    next_pre,next_gain = prices(f,y)
    _,last = prices(g,z)
    w = m.prob*m.p.beta*(f['consumption'][:,2].reshape(-1,n)/a['consumption'][:,2,None])**(-m.p.gamma[2])
    w2 = np.outer(m.prob,m.prob).ravel()*m.p.beta**2*(
        g['consumption'][:,2].reshape(-1,n*n)/a['consumption'][:,2,None])**(-m.p.gamma[2])
    first = (1-m.late)*next_gain-m.late*next_pre+m.p.adjustment_c*(f['c']-y[:,5])
    return (m.p.adjustment_c*(a['c']-x[:,5])+(1-m.late)*pre-
            (w*first.reshape(-1,n)).sum(1)-m.late*(w2*last.reshape(-1,n*n)).sum(1))


def replay():
    mod = parent.op.replay()
    mod.FIELDS = [*dp.au.FIELDS,'seg_fee',*['toll_'+r for r in cp.rd.ROUTES]]
    mod.au = SimpleNamespace(audit=audit,two_step=two_step)
    return mod


def frozen(name,root,old):
    require(name=='pool','Name')
    path = root/name/'order6.npz'
    return cp.engine().load(path),path,digest(path)


def driver():
    """Reuse the existing common tape and failure recorder in an isolated module."""
    spec = importlib.util.spec_from_file_location(__package__+'._separate_audit',dp.__file__)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.rd = SimpleNamespace(CASES={'pool':cp.CASE})
    mod.PLAN = dict(dp.PLAN,designs={'pool':cp.CASE})
    mod.FILES = FILES
    mod.frozen,mod.au = frozen,SimpleNamespace(replay=replay,FIELDS=replay().FIELDS)
    return mod


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    for key in ('root','out'):
        cli.add_argument('--'+key,type=Path,required=True)
    args = cli.parse_args()
    driver().replay('pool',args.root,None,args.out)
