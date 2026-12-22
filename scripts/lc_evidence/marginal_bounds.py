"""All 27 self-production active sets, including idle and saturated plants."""
import argparse
from itertools import product
from pathlib import Path

import numpy as np
from scipy.optimize import linprog

from . import marginal_region as lim
from .record import (VERIFY,check_hashes,close,fingerprints,finish,months,private_directory,
                     read,require,rows,write_json)

mr = lim.mr
FILES = [*lim.FILES,lim.OUT,Path(__file__).resolve()]
OUT = VERIFY/'lc_evidence_marginal_bounds_20261223.json'
PLAN = dict(inner=lim.PLAN,faces=[''.join(k) for k in product('LIC',repeat=3)],
            lagged='Prior month Q divided by reported utilization and normalized to sum to one. '
            'Beginning with the second month. Ex post proxy, not verified commissioning or daily uptime.',
            upper='Uniform throughput cap and dedicated toll production. Idle and capped conditions '
            'apply separately to the three owned pools. No free route transfers or added shocks.')
TOL = 1.e-8
OPT = dict(dual_feasibility_tolerance=1.e-9,primal_feasibility_tolerance=1.e-9)


def face(m,w,wide,status):
    """Variables A/Q, T/Q, dm*A/Q, u*A/Q. Inactive T only at its existing proportional mix."""
    d,r,k = m.ded,m.r0,m.usable
    f = w-d*m.mix
    require(abs(w.sum()-1)<1.e-12 and min(f)>0 and status in PLAN['faces'],'Input')
    a,t,y,h = np.eye(4)
    span = m.p.shock_scales[1]/(1.-m.p.shock_persistence[1])
    lo,hi = m.p.m_bar*np.expm1([-span,span])
    B = [-a,-t,t,t-k*d*a,(-m.p.m_bar if wide else lo)*a-y]
    rhs = [-1/k,0.,m.tau,0.,0.]
    if not wide:
        B.append(y-hi*a)
        rhs.append(0.)
    owned = []
    for j,mode in enumerate(status):
        rate = r*a+(h-m.expo[j]*y)/m.slopes[j]
        if mode=='I':
            B.extend([-rate,rate-k*a])
            owned.append(f[j]*rate)
        if mode=='L':
            B.append(rate)
            owned.append(0.*a)
        if mode=='C':
            B.append(k*a-rate)
            owned.append(f[j]*k*a)
    M = np.array(owned)+m.mix[:,None]*t
    return np.array(B),np.pad(rhs,(0,len(B)-len(rhs))),M


def useful(m,w,wide):
    candidates = {}
    rejected = 0.
    for status in PLAN['faces']:
        b,rhs,M = face(m,w,wide,status)
        # Homogeneous inequalities are feasible at the origin apart from the absolute
        # throughput lower limit. A phase-I LP proves exclusion without relying on status codes.
        g = np.vstack([np.column_stack([b,-np.ones(len(b))]),
                       [*M.sum(0),-1.],[*(-M.sum(0)),-1.],[0.,0.,0.,0.,-1.]])
        y = np.r_[rhs,1.,-1.,0.]
        v,err = optimum(g,y)
        require(v[-1]<TOL or v[-1]>1.e-7,'Ambiguous face')
        if v[-1]<TOL:
            candidates[status] = (b,rhs,M)
        rejected = max(rejected,err)
    require('III' in candidates,'Interior missing')
    return candidates,rejected


def optimum(g,rhs):
    c = np.eye(5)[4]
    v = linprog(c,A_ub=g,b_ub=rhs,bounds=(None,None),method='highs',options=OPT)
    require(v.success,'Linear program')
    y = v.ineqlin.marginals
    err = max(float((g@v.x-rhs).max()),float(y.max()),float(abs(y@g-c).max()),
              abs(float(y@rhs-v.fun)))
    require(err<=TOL,'Certificate')
    return v.x,err


def distance(m,w,poly,qty):
    b,d,M = poly
    z = float(lim.PLAN['rounding'])
    lo = (qty-z)/(qty.sum()+z)
    hi = (qty+z)/(qty.sum()-z)
    g = np.vstack([np.column_stack([b,np.zeros(len(b))]),
                   [*M.sum(0),0.],[*(-M.sum(0)),0.],
                   np.column_stack([M,-np.ones(3)]),np.column_stack([-M,-np.ones(3)]),
                   [0.,0.,0.,0.,-1.]])
    h = np.r_[d,1.,-1.,hi,-lo,0.]
    x,err = optimum(g,h)
    a,t,y,u,val = x
    # Independent evaluation of the clipped optimum, without the active-set formula.
    rates = np.clip(m.r0+(u-m.expo*y)/a/m.slopes,0.,m.usable)
    shares = a*(w-m.ded*m.mix)*rates+t*m.mix
    miss = max(0.,max(shares-hi),max(lo-shares))
    err = max(err,abs(shares.sum()-1.),max(abs(shares-M@x[:4])),abs(val-miss))
    require(err<=TOL,'Clipping')
    return max(0.,float(val)),float(err)


def panel(base):
    seq = months(*lim.PLAN['dates'])
    tab = {w['month']:w for w in lim.ms.dm.sr.cost.panel(base)}
    def col(s):
        return np.array([[float(tab[t][i+s]) for i in mr.rd.ROUTES] for t in seq])
    q,u = col('_t'),col('_pct')
    require(q.min()>5 and u.min()>.5 and u.max()<=100,'Reported rates')
    shares = q/u
    return seq,q,shares/shares.sum(1,keepdims=True)


def evaluate(name,info,reference):
    seq,q,capacities = info
    m = mr.Margins(mr.design(name))
    stored,values,logs = {},{},[]
    peak = 0.
    counts = dict(phase=0,fit=0)
    for win,n in lim.PLAN['windows'].items():
        years = np.array([t[:4] for t in seq[:n]])
        annual = {}
        for year in sorted(set(years)):
            z = q[:n][years==year].sum(0)
            annual[year] = z/z.sum()
        details = {}
        for mode in [*lim.PLAN['modes'],'lagged']:
            result = []
            for j,t in enumerate(seq[:n]):
                if mode=='lagged' and j==0:
                    continue
                w = m.shares if mode=='fixed' else capacities[j-1] if mode=='lagged' else annual[t[:4]]
                wide = mode=='annual_free_input'
                key = (tuple(w),wide)
                if key not in stored:
                    faces,err = useful(m,w,wide)
                    peak = max(peak,err)
                    counts['phase'] += len(PLAN['faces'])
                    stored[key] = faces,{}
                faces,cache = stored[key]
                if j not in cache:
                    raw = {}
                    for status,p in faces.items():
                        raw[status],err = distance(m,w,p,q[j])
                        counts['fit'] += 1
                        peak = max(peak,err)
                    cache[j] = raw
                raw = cache[j]
                # Ties prefer the interior to prevent spuriously attributing a gain to a corner.
                opt = min(raw,key=lambda k:(raw[k],k!='III'))
                if mode!='lagged':
                    close(raw['III'],float(reference[name,win,t][mode]),TOL)
                entry = dict(name=name,window=win,mode=mode,month=t,feasible=len(faces),
                             interior=raw['III'],distance=raw[opt],gain=raw['III']-raw[opt],
                             face=opt if raw['III']-raw[opt]>TOL else 'III')
                result.append(entry)
            logs.extend(result)
            gaps = sorted(z['distance'] for z in result)
            details[mode] = dict(n=len(gaps),missed=sum(x>TOL for x in gaps),peak=gaps[-1],
                                 omit=gaps[-2],improved=sum(z['gain']>TOL for z in result),
                                 rescued=sum(z['interior']>TOL>=z['distance'] for z in result),
                                 gain=max(z['gain'] for z in result),
                                 faces=max(z['feasible'] for z in result))
        values[win] = details
    return dict(results=values,peak=peak,counts=counts),logs


def validate(v):
    check_hashes(v,FILES)
    ref = lim.validate(read(lim.OUT))
    require(v['plan']==PLAN and list(v['cases'])==lim.PLAN['cases'],'Plan')
    for name,x in v['cases'].items():
        require(0<=x['peak']<=TOL and min(x['counts'].values())>0,'Validation')
        for key,n in lim.PLAN['windows'].items():
            d = x['results'][key]
            for m in [*lim.PLAN['modes'],'lagged']:
                t = d[m]
                require(t['n']==n-int(m=='lagged') and 0<=t['missed']<=t['n'] and
                        0<=t['rescued']<=t['improved']<=t['n'] and
                        0<=t['omit']<=t['peak']<1 and 1<=t['faces']<=27,'Coverage')
                if m!='lagged':
                    old = ref['cases'][name][key][m]
                    require(old['missed']==t['missed']+t['rescued'] and
                            t['peak']<=old['peak']+TOL,'Relaxation')
            for metric in ['missed','peak','omit']:
                require(d['annual_free_input'][metric]<=d['annual'][metric]+TOL,'Cost bound')
    return v


def run(base,source,out):
    private_directory(out)
    rec = lim.validate(read(lim.OUT))
    ref = rows(source/'relaxations.csv',rec['local_sha256']['relaxations.csv'])
    ref = {(r['name'],r['window'],r['month']):r for r in ref}
    info = panel(base)
    v = dict(plan=PLAN,sha256_lf=fingerprints(FILES),cases={})
    log = []
    for name in lim.PLAN['cases']:
        v['cases'][name],changes = evaluate(name,info,ref)
        log.extend(changes)
        print(name,v['cases'][name]['results']['main']['fixed'],flush=True)
    return finish(out,validate(v),{'faces.csv':log})


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    for key in ('base','source','out'):
        cli.add_argument('--'+key,type=Path,required=True)
    cli.add_argument('--publish',action='store_true')
    args = cli.parse_args()
    data = run(args.base,args.source,args.out)
    if args.publish:
        write_json(OUT,data)
