"""Finite-window comparison for re-solved operating technologies; local approximations only."""
import argparse
from pathlib import Path

import numpy as np

from . import operations as op, pq_lag as lag, outlook as survey
from .record import (VERIFY,check_hashes,close,read,require,fingerprints,rows,private_directory,
                     finish,write_json,digest)

PLAN = op.PLAN
FILES = list(dict.fromkeys([*op.FILES,*lag.FILES,lag.OUT,survey.OUT,Path(__file__).resolve()]))
OUT = VERIFY/'lc_evidence_operations_20261220.json'


def loadings(m,h):
    s = h['solution']
    ns,ny = m.ns,m.npositive
    u = m.moving_center(h['coefficients'])
    def obs(z):
        x = u+z[:ns]*m.scale
        a = m.recover(x[None],(m.positive_anchor*np.exp(z[ns:]))[None],s['holdings'][None])
        return np.r_[*[np.log(a[k]) for k in ('spot','q','forward','planned','delivered','c')],
                     a['inv']/m.qref]
    jac = op.re.complex_jacobian(obs,np.zeros(ns+ny))
    coeff = jac[:,:ns]+jac[:,ns:]@s['policy']
    start = np.eye(ns,4)*np.array(m.p.shock_scales)/m.scale[:4]
    ir = []
    for i in range(PLAN['periods']):
        ir.append((coeff@start).T)
        start = s['transition']@start
    return np.array(ir),coeff


def market(folder):
    t = rows(folder/'clock.csv',read(survey.OUT)['local_sha256']['clock.csv'])
    p,q = np.array([[float(r['real']),float(r['book'])] for r in t[1:]]).T
    sp,sq = p.std(ddof=1),q.std(ddof=1)
    target = lag.forms((p/sp)[:,None],(q/sq)[:,None])[:,0,0]
    require(np.max(abs(target-lag.validate(read(lag.OUT))['target']))<1e-10,'Late period')
    return sp,sq,target


def diag(m,h):
    center = m.moving_center(h['coefficients'])
    p = m.p
    step = np.eye(m.ns,4)*np.array(p.shock_scales)
    out = []
    for size in PLAN['eps']:
        x = center+size*m.eps@step.T
        z = m.controls(h['coefficients'],x)
        sx = m.successors(x,z)
        sx[:,:,:4] -= (1-size)*m.eps[None,:,:]*np.array(p.shock_scales)
        zz = m.controls(h['coefficients'],sx.reshape(-1,m.ns))
        f = {k:a.reshape(16,16,*a.shape[1:]) for k,a in zz.items()}
        v = m.conditions(x,z,f,False).reshape(16,-1)
        signal,gap = m.extras(z,f,m.prob)
        sdf = p.beta*(f['consumption']/z['consumption'][:,None,:])**-np.array(p.gamma)
        fut = np.einsum('b,abj,ab->aj',m.prob,sdf,f['spot']-z['forward'][:,None])[:,1:]
        reserve = np.maximum(-gap,0.) if not m.carry else abs(gap)
        physical = z['q']+p.inventory_survival*x[:,m.origin+1]-z['ds']-x[:,5]-z['inv']
        res = z['output']-z['consumption'].sum(axis=1)-sum(z[t] for t in ['cq','cj','ac','storage','extra'])
        require(max(abs(physical))<1e-12 and np.isfinite(v).all(),'Stock balance')
        errors = np.column_stack([v[:,:10],fut,v[:,13:13+m.nsh],signal,reserve,res,
                                  v[:,2]*z['bond_price']])
        feasible = True
        for a in (z,zz):
            feasible &= bool(min(a['ds'].min(),(a['capacity']-a['q']).min(),a['consumption'].min(),
                (a['next_bonds'][:,:3]-p.debt_floors).min(),(a['next_bonds'][:,3]*a['bond_price']-
                 a['collateral']*a['spot']*abs(a['h'][:,2])).min())>0)
        out.append(dict(size=size,peak=float(abs(errors).max()),physical=float(abs(physical).max()),
            resource=float(abs(res).max()),inventory=float(abs(reserve).max()),futures=float(abs(fut).max()),
            feasible=feasible,failed=int(np.sum(abs(errors).max(axis=1)>PLAN['raw_limit']))))
    return out


def observed(y):
    p,q = y[:,:,0],y[:,:,1]
    a,b = np.diff(p[:,34:]),np.diff(q[:,34:])
    def co(x,y):
        x = x-x.mean(axis=1,keepdims=True)
        y = y-y.mean(axis=1,keepdims=True)
        return np.sum(x*y,axis=1)/(np.linalg.norm(x,axis=1)*np.linalg.norm(y,axis=1))
    return np.column_stack([co(a,b),a.std(axis=1,ddof=1),b.std(axis=1,ddof=1),
                       co(np.diff(p[:,33:63]),np.diff(q[:,33:63])),
                       co(np.diff(q[:,33:63]),y[:,33:62,3]-q[:,33:62]),
                       co(np.diff(p[:,33:63]),y[:,33:62,3]-q[:,33:62])])


def simulate(m,h,coeff,tape):
    s = h['solution']
    x = np.zeros((len(tape),m.ns))
    y = []
    for col in tape.T:
        x = x@s['transition'].T
        x[:,:4] += m.eps[col]*np.array(m.p.shock_scales)/m.scale[:4]
        y.append(x@coeff.T)
    y = np.stack(y,axis=1)
    stats = observed(y)
    inv = m.c0.inventory+m.qref*y[:,:,6]
    rho = m.p.inventory_survival
    test = m.share*(m.c0.flexible+m.c0.commitment)*(1+y[:,1:,4])-rho*inv[:,:-1]
    require(np.isfinite(stats).all(),'Path statistics')
    report = dict(median=np.median(stats,axis=0).tolist(),positive=int(np.sum(stats[:,0]>0)),
        stock_min=float(inv.min()),stock_max=float(inv.max()),negative=int((inv<0).sum()),
        crossed=int((test<=0).sum()))
    return stats,report


def moments(ir,sp,sq,target):
    a,b = lag.g.loads(ir,34,69)
    g = lag.forms(a[:,:,:3]/sp,b[:,:,:3]/sq)
    z = g.trace(axis1=1,axis2=2)
    den = np.sqrt(z[0]*z[1])
    direction = (g[2].diagonal()/den).tolist()
    r = dict(p=float(sp*np.sqrt(z[0])),q=float(sq*np.sqrt(z[1])),corr=float(z[2]/den),
        price_ar=float(z[3]/z[0]),quantity_ar=float(z[4]/z[1]),p_leads=float(z[5]/den),
        q_leads=float(z[6]/den),contribution=direction)
    for mode in ('independent','free'):
        w = lag.solve(g,target,mode)
        r[mode] = [w['lo_bound'],w['hi']]
        v = np.asarray(w['support'])
        mat = np.einsum('i,ijk->jk',v,g)
        r[mode+'_dual'] = dict(l1=float(abs(v).sum()),eigen=float(np.linalg.eigvalsh(mat).max()),
                                 diag=float(mat.diagonal().max()),score=float(v@target))
    return r


def validate(v):
    check_hashes(v,FILES)
    require(v['plan']==PLAN and v['n']==36 and len(v['cases'])+len(v['failures'])==36,'All designs')
    known = list(op.designs())
    require(sorted(q['id'] for q in v['cases']+v['failures'])==list(range(36)),'Design index')
    for t in v['cases']:
        a,d,g = t['anchor'],t['diagnostics'],t['moments']
        require(t['design']==known[t['id']] and d['neutral']==3 and d['radius']<1.00002 and
                d['linear']<PLAN['linear_limit'] and d['hedge']<PLAN['portfolio_limit'] and
                d['anchor']<1e-10 and a['ratio']>=0 and a['gap']>=-1e-10 and
                abs(a['gap']*a['inventory'])<1e-10,'Anchor/linear checks')
        close(sum(g['contribution']),g['corr'])
        require(-1<=g['corr']<=1 and g['p']>0 and g['q']>0 and
                [r['size'] for r in t['raw']]==PLAN['eps'],'Physical scales')
        for mode in ('independent','free'):
            lo,hi = g[mode]
            require(-1e-8<=lo<=hi+1e-9 and hi-lo<4e-6,'Bounds')
    return v


def run(folder,out):
    sp,sq,target = market(folder)
    rng = np.random.default_rng(PLAN['seed'])
    tape = rng.integers(16,size=(PLAN['paths'],PLAN['periods']))
    cases,fail,paths,responses = [],[],[],[]
    sig = fingerprints(FILES)
    for i,design in enumerate(op.designs()):
        try:
            m,h,d = op.solve(design)
            ir,coeff = loadings(m,h)
            raw = diag(m,h)
            u,sim = simulate(m,h,coeff,tape)
            score = moments(ir,sp,sq,target)
            if i==0:
                a,_ = lag.g.impulses(m.p.adjustment_q,m.p.nu_q)
                d['baseline'] = float(abs(a-ir[:,:,:3]).max())
                require(d['baseline']<1e-11,'Zero technology reference')
            case = dict(id=i,design=design,anchor=m.anchor_check,diagnostics=d,
                        moments=score,simulation=sim,raw=raw)
            print(i,*(round(score[k],4) for k in ('p','q','corr','p_leads')),
                  round(score['free'][0],4),round(sim['stock_min'],6),round(raw[0]['peak'],8),flush=True)
            cases.append(case)
            paths.extend(dict(case=i,path=j,**dict(zip(['r','p','q','matched','expected_y','expected_p'],a,strict=True)))
                         for j,a in enumerate(u))
            responses.extend(dict(case=i,shock=k,month=j,**dict(zip(
                ['p','q','f','schedule','delivered','order','inventory'],ir[j,k],strict=True)))
                for j in range(len(ir)) for k in range(4))
        except (ValueError,RuntimeError,np.linalg.LinAlgError,FloatingPointError) as e:
            fail.append(dict(id=i,design=design,error=type(e).__name__,message=str(e)[:185]))
            print('failed',fail[-1],flush=True)
    require(sig==fingerprints(FILES),'Source changed')
    v = validate(dict(sha256_lf=sig,plan=PLAN,n=36,empirical=dict(p=sp,q=sq,standardized=target.tolist()),
                      cases=cases,failures=fail))
    return finish(private_directory(out),v,{'paths.csv':paths,'impulses.csv':responses})


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ('folder','out'):
        cli.add_argument('--'+k,type=Path)
    cli.add_argument('--publish',action='store_true')
    opt = vars(cli.parse_args())
    publish = opt.pop('publish')
    if any(opt.values()):
        require(all(opt.values()),'Full inputs')
        v = run(**opt)
        if publish:
            write_json(OUT,v)
    else:
        require(not publish,'Recompute first')
        v = validate(read(OUT))
    print(len(v['cases']),len(v['failures']))
