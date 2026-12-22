"""Necessary signs and scale of equipment reassignment, conditional on lagged shares."""
import argparse
import calendar
from pathlib import Path

import numpy as np
from scipy.optimize import linprog

from . import mixed_lines as ml,route_margin as rm
from .record import VERIFY,check_hashes,close,fingerprints,finish,private_directory,read,require,rows,write_json

OUT = VERIFY/'lc_evidence_mixed_incentive_20261223.json'
FILES = list(dict.fromkeys([*ml.FILES,ml.OUT,*rm.FILES,rm.OUT,Path(__file__).resolve()]))
PLAN = dict(names=ml.PLAN['names'][1:],direction=['to_mica','to_sc'],credit='No transfers of dedicated toll units.',
            first='2023-02',last='2025-09',scale=ml.PLAN['scale'],guard=1.e-8,
            condition='Required migration signs from the enlarged convex hull only. '
            'When higher curvature gains capacity, impose a necessary local rent condition. '
            'Reported signs can be incomplete. Public proxy comparisons are conditional and ex post.')


def incentives(m,poly,forward):
    """When the destination is steeper, the old line can always imitate its rate."""
    B,b,M,R,H = poly
    src,dst = (0,1) if forward else (1,0)
    slope = m.slopes[dst]-m.slopes[src]
    if slope<=0:
        return poly
    a,_,y,h = np.eye(4)
    lam = m.expo[src]-m.expo[dst]
    if lam==0:
        # At identical procurement exposure only the common tangency rate can tie.
        F = h-m.expo[dst]*y
        rows = np.stack([F,-F])
    else:
        # (lambda_src-lambda_dst)*dm*r >= (k_dst-k_src)/2 * (r-r0)^2.
        # Upper-bound the rate multiplying the nonnegative price advantage.
        # Absolute activity fraction is in R, since M contains the pool weight.
        rate = R[dst]*(1 if forward else -1)
        rows = [-lam*y]
        for z in np.linspace(-m.r0,m.usable-m.r0,65):
            rows.append(.5*slope*(2*z*(rate-m.r0*a)-z**2*a)-m.usable*lam*y)
        rows = np.array(rows)
    return np.vstack([B,rows]),np.r_[b,np.zeros(len(rows))],M,R,np.vstack([H,rows])


def capacity(m,poly,obs,left,right):
    """LP lower bound on k * abs(moved activity) / Q. Relax common prices between endpoints."""
    B,b,M,R,H = poly
    X = np.c_[np.eye(4),np.eye(4)]
    Y = np.c_[left*np.eye(4),right*np.eye(4)]
    shares = M@X+R@Y
    z = np.zeros_like(H)
    G,g = ml.common_total(shares,obs,None,m.usable*Y[0])
    A = np.vstack([B@X,np.c_[H,z],np.c_[z,H],G])
    d = np.r_[b,np.zeros(2*len(H)),g]
    _,s,err = ml.phase(A,d)
    if s>PLAN['guard']:
        return None,err
    c = m.usable*Y[0]*(1. if left==0. else -1.)*obs[0].sum()
    opt = linprog(c,A_ub=A,b_ub=d,bounds=(None,None),method='highs-ds',options=ml.mb.OPT)
    if not opt.success:
        # A near-boundary solution is not a certificate of exclusion.
        _,gap,check = ml.phase(A,d)
        require(gap<=PLAN['guard'],'Phase mismatch')
        return 0.,max(err,check)
    y = opt.ineqlin.marginals
    err = max(err,float(max(A@opt.x-d)),float(max(y)),float(max(abs(y@A-c))),abs(float(y@d-opt.fun)))
    require(err<=PLAN['guard'],'Capacity dual')
    return max(0.,float(y@d)-PLAN['guard']),err


def screen(m,w,q):
    obs = ml.intervals(q)
    f = w-m.ded*m.mix
    err = 0.
    totals = []
    signed = []
    for forward in [True,False]:
        lo,hi = (0.,f[0]) if forward else (-f[1],0.)
        required = []
        rent = []
        for status in ml.mb.PLAN['faces']:
            p = ml.matrix(m,w,status)
            cap,gap = capacity(m,p,obs,lo,hi)
            err = max(err,gap)
            if cap is None:
                continue
            required.append(cap)
            alt = incentives(m,p,forward)
            if alt is p:
                rent.append(cap)
            else:
                val,check = capacity(m,alt,obs,lo,hi)
                err = max(check,err)
                if val is not None:
                    rent.append(val)
        totals.append(min(required,default=None))
        signed.append(min(rent,default=None))
    require(any(v is not None for v in totals),'Excluded archived witness')
    return totals,signed,err


def pricing(X,sg):
    """Positive spread favors spodumene. Positive sg means transfer to mica."""
    require(X.shape==(len(sg),6),'Calendar and costs')
    g = X*sg[:,None]
    raw = g[:,0]+g[:,3]
    first = g[:,1]+g[:,4]
    daily = g[:,:3].min(1)+g[:,3:].min(1)
    E = np.zeros((2,7))
    E[0,:3],E[1,3:6] = 1.,1.
    A = np.c_[g,-np.ones(len(g))]
    c = np.r_[np.zeros(6),1.]
    opt = linprog(c,A_ub=A,b_ub=np.zeros(len(A)),A_eq=E,b_eq=np.ones(2),method='highs-ds',options=ml.mb.OPT)
    require(opt.success,'Conditional invoicing')
    y,z = opt.ineqlin.marginals,opt.eqlin.marginals
    gap = max(float(max(A@opt.x)),float(max(abs(E@opt.x-1))),-float(min(opt.x)),float(max(y)),
              float(max(y@A+z@E-c)),abs(float(sum(z)-opt.fun)))
    require(gap<=1.e-6,'Invoice LP check')
    return dict(now=int(sum(raw>1.e-6)),previous=int(sum(first>1.e-6)),
                even_flexible=int(sum(daily>1.e-6)),common_gap=float(opt.fun),
                peak=float(max(raw)),lp_error=gap)

def run_case(name,obs,samples,costs):
    m = ml.mr.Margins(ml.mr.design(name))
    seq,q,cap = obs
    costs_ok = {}
    facts = []
    for i,t in enumerate(seq[1:],1):
        v = samples[name,t]
        if v['free']=='baseline':
            continue
        needed,strict,gap = screen(m,cap[i-1],q[i])
        yr,mon = map(int,t.split('-'))
        scale = q[i].sum()*(365+calendar.isleap(yr))/calendar.monthrange(yr,mon)[1]
        lower = scale*min(u for u in needed if u is not None)
        if v['company']=='covered':
            require(lower<=PLAN['scale']+.01,'Threshold')
        sign = int(needed[1] is None)-int(needed[0] is None)
        facts.append(dict(name=name,month=t,index=i,lower=float(lower),signed=sign,check=gap,
                          positive=needed[0],negative=needed[1],better_positive=strict[0],
                          better_negative=strict[1],incompatible=all(z is None for z in strict)))
    signs = np.asarray([z['signed'] for z in facts])
    dates = np.asarray([z['index'] for z in facts])
    def budget(start):
        keep = (signs!=0)&(dates>=start)
        if not keep.any():
            return dict(n=0)
        return dict(n=int(keep.sum()),**{k:pricing(X[dates[keep]],signs[keep]) for k,X in costs.items()})
    for start in ['2023-02','2024-01']:
        costs_ok[start] = budget(seq.index(start))
    vals = sorted([z['lower'] for z in facts])
    return dict(uncovered=len(facts),peak=max(z['check'] for z in facts),toward_mica=int(sum(signs==1)),
                toward_sc=int(sum(signs==-1)),ambiguous=int(sum(signs==0)),price=costs_ok,
                incentive_misses=sum(z['incompatible'] for z in facts),
                scale_misses=int(sum(s>PLAN['scale'] for s in vals)),highest=vals[-1],second=vals[-2]),facts


def validate(v):
    check_hashes(v,FILES)
    ref = ml.validate(read(ml.OUT))
    require(v['plan']==PLAN and list(v['cases'])==PLAN['names'],'Audit plan')
    for name,z in v['cases'].items():
        group = ref['results'][name]['extension']['lagged']
        require(group['unrestricted']==0 and group['pending']==0 and
            group['aligned']==z['uncovered']==z['ambiguous']+z['toward_mica']+z['toward_sc'] and
            z['peak']<=PLAN['guard'] and 0<=z['incentive_misses']<=z['uncovered'] and
            0<=z['scale_misses']<=group['at_scale'] and z['highest']>=z['second']>=0,'LP audit')
        for t,w in z['price'].items():
            if t==PLAN['first']:
                require(w['n']==z['uncovered']-z['ambiguous'],'Known signs')
            if w['n']:
                for k in ['cost','profit']:
                    u = w[k]
                    require(0<=u['even_flexible']<=min(u['now'],u['previous']) and
                            max(u['now'],u['previous'])<=w['n'] and
                            -1.e-6<=u['common_gap']<=max(u['peak'],0)+1.e-6 and u['lp_error']<1.e-6,
                            'Calendar')
    return v


def run(base,source,book,out):
    private_directory(out)
    m = ml.validate(read(ml.OUT))
    rm.validate(read(rm.OUT))
    data = rows(source/'switching.csv',m['local_sha256']['switching.csv'])
    prior = {(r['name'],r['month']):r for r in data if r['mode']=='lagged'}
    info = ml.mb.panel(base)
    raw,counts = rm.original(book,base/'第一阶段_产业依据与方程检验/研究复核')
    src = rm.summer.cost.panel(base)
    require(counts==read(rm.OUT)['quotes'] and info[0]==[r['month'] for r in src[2:]],'Quotes')
    costs = {k:rm.invoices(raw,src,k,'average') for k in ['cost','profit']}
    v = dict(sha256_lf=fingerprints(FILES),plan=PLAN,cases={})
    log = []
    for name in PLAN['names']:
        v['cases'][name],w = run_case(name,info,prior,costs)
        log.extend(w)
        print(name,v['cases'][name]['scale_misses'],v['cases'][name]['incentive_misses'],flush=True)
    return finish(out,validate(v),{'directions.csv':log})


if __name__=='__main__':
    p = argparse.ArgumentParser()
    for name in ['base','source','book','out']:
        p.add_argument('--'+name,type=Path)
    p.add_argument('--publish',action='store_true')
    a = p.parse_args()
    if a.base is None:
        require(not a.publish and a.out is None,'Inputs')
        validate(read(OUT))
    else:
        v = run(a.base,a.source,a.book,a.out)
        if a.publish:
            write_json(OUT,v)
