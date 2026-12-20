"""Can the same linear filters jointly match historical price, plan and rate moments?

For diagnosis only, expand the attainable set to ALL contemporaneous positive
semidefinite covariances and even convex mixtures of normalized moment vectors.
A separating hyperplane is a necessary condition, not a fitted shock process.
"""
import argparse
from pathlib import Path
import numpy as np
from scipy.optimize import linprog

from . import line_observation as lo, start_rigidity as sr
from .record import (VERIFY,read,check_hashes,require,close,private_directory,rows,
                     write_json,digest,finish,fingerprints)

pi = sr.pi
FILES = list(dict.fromkeys([*sr.FILES,sr.OUT,*lo.FILES,lo.OUT,Path(__file__).resolve()]))
OUT = VERIFY/'lc_evidence_operating_moments_20261220.json'
PLAN = dict(windows={'all':[],'june':['2023-06'],'both':['2023-05','2023-06']},
            price=['var_spot','cov_price','var_lag','cov_lag'],
            schedules=['cov_plan','cov_lag_plan','var_plan','var_miss'],
            rates=['rate_hi','rate_lo','base_hi','base_lo'],
            components=['utilization','running'],tolerance=2e-6,
            note='No simulated market observation. Moment averages first, normalization second. '
                 '28 plan observations (leave two event dates out as sensitivity) and 32 changes '
                 'in the operating window. Same covariance at both dates and same filtering rules.')


def observations(base,skip):
    p = base/'合同与生产_20261220/排产分解/正式核验/monthly.csv'
    src = rows(p,read(pi.empirical.OUT)['local_sha256'][p.name])[:28]
    require([r['month'] for r in src]==pi.empirical.months(*pi.PLAN['window']),'Months')
    keep = np.array([r['month'] not in skip for r in src])
    require(keep.sum()==28-len(skip),'Exclusions')
    data = np.array([[float(r[j]) for j in ('price','lag_price','book','plan')] for r in src])[keep]
    x,l,q,f = pi.center(data).T
    scale = np.linalg.norm(q)
    a,b = np.linalg.norm(x)/scale,np.linalg.norm(l)/scale
    def slope(p,h):
        return float((p@h)/(q@q))
    obs = dict(n=len(q),p=float(a),l=float(b),cq=slope(x,q),cl=slope(l,q),
               cf=slope(x,f),clf=slope(l,f),vf=slope(f,f),vm=slope(q-f,q-f),
               lag_miss=slope(l,q-f))
    if not skip:
        for v,w in zip(pi.target(),(x,l)):
            for actual,y in zip(v,(q,f,q-f)):
                close(actual,float(w@y/np.linalg.norm(w)/scale))
    return keep,obs


def loads(source):
    for i,r in enumerate(sr.validate(read(sr.OUT))['cases']):
        require('error' not in r,'Do not drop solver failures')
        f = source/f'load{i:03}.npy'
        require(digest(f)==r['pulse'],'Filter hash')
        load = np.load(f,allow_pickle=False)
        p,l,q,k,running,u,rate,b = lo.filters(load)
        # For running A/K the implied denominator of Q/rate is K*(Q/A).
        pairs = [(rate,k),(running,b)]
        for part,base in pairs:
            close(float(abs(part+base-q).max()),0.)
        a = load[:,[0,1,4]].transpose(0,2,1)
        (x,lag,y,F,innov),_ = pi.expose(a)
        delta = np.zeros_like(y)
        delta[np.arange(len(y)),np.arange(pi.START,pi.END)] = r['update'][:3]
        require(np.max(abs(F+delta+innov-delta-y))<1e-10,'Forecast')
        yield i,r,[x,lag,y,F+delta],q,pairs


def gram(x,y):
    return pi.gram(x,y)/(len(x)-1)


def whiten(b):
    w,v = np.linalg.eigh(b)
    require(min(w)>1e-14,'Singular output matrix')
    z = (v/w**.5)@v.T
    require(np.max(abs(z@b@z-np.eye(3)))<1e-9,'Whitening')
    return z


def matrices(raw,q32,pairs,mask,target,bounds):
    """Residual of each target divided by predicted Var(Q28). Positive fails for upper tests."""
    x,l,q,F = [a[mask] for a in raw]
    B = gram(q,q)
    W = whiten(B)
    ans = []
    for i,j,param,norm in [(x,x,'p','p'),(x,q,'cq','p'),(l,l,'l','l'),(l,q,'cl','l'),
                           (x,F,'cf','p'),(l,F,'clf','l'),(F,F,'vf',None),(q-F,q-F,'vm',None)]:
        a = target[param]
        scale = 1 if not norm else target[norm]
        if i is j and norm:
            a,scale = a*a,scale*scale
        ans.append((gram(i,j)-B*a)/scale)
    b = gram(q32,q32)
    for r,k in pairs:
        for y,name in [(r,'rate'),(k,'implied')]:
            A = gram(y,y)
            ans.extend([A-b*bounds[name]['hi']**2,b*bounds[name]['lo']**2-A])
    gap = gram(l,q-F)
    # Forecast errors only load on current innovations. Raw cross-moment is identically zero.
    require(np.max(abs(np.einsum('ijk,ijl->kl',l,q-F)))<1e-11,'Predetermined lag')
    D = W@gap@W
    return W@np.stack(ans)@W,dict(fixed=float(gap.trace()/B.trace()),
            interval=np.linalg.eigvalsh(D)[[0,2]].tolist(),fixed_error=[float(y.trace()/B.trace()) for y in ans])


def cuts(G,eq,tolerance=PLAN['tolerance']):
    """Minimize a common absolute (or upper) gap over mixtures of unit-trace PSDs.

    Dual coefficients have l1 at most one. The exact support oracle for each
    policy is the smallest eigenvalue of the weighted matrix. Keep both a
    lower bound and a primal mixture of rank-one rays in the expanded model.
    """
    n,h,a,b = G.shape
    require(a==b==3 and 0<=eq<=h and n>0 and np.isfinite(G).all(),'Dimensions')
    # Upper restrictions occupy the last h-eq rows. Equalities get two signs.
    R = np.vstack((np.eye(h),-np.eye(h)[:eq]))
    basis = []
    def add(i,v):
        basis.append((int(i),v.copy(),np.einsum('a,jab,b->j',v,G[i],v)))
    for v in np.eye(3):
        add(0,v)
    lower,upper = 0.,np.inf
    dual = np.zeros(h)
    for iteration in range(1,801):
        columns = np.array([x[2] for x in basis])
        A = np.column_stack((-(columns@R.T),np.ones(len(columns))))
        A = np.vstack((A,np.r_[np.ones(len(R)),0]))
        opt = linprog(np.r_[np.zeros(len(R)),-1],A_ub=A,b_ub=np.r_[np.zeros(len(basis)),1],
                      bounds=[(0,None)]*len(R)+[(None,None)],method='highs',
                      options=dict(primal_feasibility_tolerance=1.e-9,dual_feasibility_tolerance=1.e-9))
        require(opt.success,opt.message)
        w = opt.x[:-1]@R
        w[eq:] = np.maximum(w[eq:],0)
        w /= max(1.,np.linalg.norm(w,1))
        val,vec = np.linalg.eigh(np.einsum('j,kjab->kab',w,G))
        order = np.argsort(val[:,0])
        bound = float(val[order[0],0])
        if bound>lower:
            lower,dual = bound,w.copy()
        mix = np.maximum(0,-opt.ineqlin.marginals[:-1])
        mix /= mix.sum()
        vec_gap = mix@columns
        objective = float(max(0,max(R@vec_gap)))
        if objective<upper:
            upper = objective
            atoms = [dict(id=i,unit=v.tolist(),weight=float(t)) for (i,v,_),t in
                     zip(basis,mix,strict=True) if t>0.]
        if upper-lower<=tolerance:
            return dict(lower=lower,upper=upper,certificate=dual.tolist(),atoms=atoms,rounds=iteration)
        for i in order[:8]:
            if val[i,0]<upper-1e-10:
                add(i,vec[i,:,0])
    raise ValueError('Unresolved distance bounds')


def verify(result,G,eq):
    r = result
    w = np.asarray(r['certificate'])
    require(np.linalg.norm(w,1)<=1+1e-12 and (w[eq:]>=0).all(),'Invalid multiplier')
    computed = min(np.linalg.eigvalsh(np.tensordot(w,G,axes=(0,1)))[:,0])
    close(float(computed),r['lower'],1e-9)
    close(sum(t['weight'] for t in r['atoms']),1,1.e-10)
    total = np.zeros(G.shape[1])
    for t in r['atoms']:
        v = np.array(t['unit'])
        require(0<=t['id']<len(G) and t['weight']>=0,'Primal ray')
        close(np.linalg.norm(v),1,1.e-10)
        total += t['weight']*(v@G[t['id']]@v)
    close(float(max(0,max(total),max(-total[:eq],default=0))),r['upper'],1e-10)
    require(-1e-9<=r['upper']-r['lower']<=PLAN['tolerance'],'Tolerance')


def groups():
    yield 'price',4,list(range(4))
    yield 'price_plan',6,list(range(6))
    yield 'price_plan_error',8,list(range(8))
    for name,offset in zip(PLAN['components'],(8,12),strict=True):
        extra = list(range(offset,offset+4))
        yield 'price_'+name,4,list(range(4))+extra
        yield 'all_'+name,8,list(range(8))+extra


def validate(v):
    check_hashes(v,FILES)
    require(v['plan']==PLAN and list(v['windows'])==list(PLAN['windows']),'Design')
    require(v['designs']==len(list(sr.designs()))==288 and v['included']==list(range(288)),
            'Unresolved or unsupported cases')
    for k,d in v['windows'].items():
        require(d['empirical']['n']==28-len(PLAN['windows'][k]) and
                list(d['hull'])==[j for j,_,_ in groups()],'Data window')
        for label,eq,ix in groups():
            r = d['hull'][label]
            require(len(r['certificate'])==len(ix) and len(r['atoms'])>=1 and
                    min(r['certificate'][eq:],default=0.)>=0 and
                    sum(abs(j) for j in r['certificate'])<=1+1.e-10 and
                    0<=r['lower']<=r['upper']+1.e-9 and
                    r['upper']-r['lower']<=PLAN['tolerance'],'Certificate')
            close(sum(t['weight'] for t in r['atoms']),1,1e-10)
            require(all(t['id'] in v['included'] and t['weight']>=0 for t in r['atoms']),'Witness')
    return v


def run(base,source,out):
    private_directory(out)
    sig = fingerprints(FILES)
    bounds = lo.validate(read(lo.OUT))['market']['samples']['latest_aggregate_monthly']
    markets = {k:observations(base,p) for k,p in PLAN['windows'].items()}
    results = {k:[] for k in markets}
    included,rows_ = [],[]
    for i,v,raw,q,pairs in loads(source):
        require(v['minimum']>0,'Unsupported case')
        included.append(i)
        for k,(mask,target) in markets.items():
            matrix,diag = matrices(raw,q,pairs,mask,target,bounds)
            results[k].append(matrix)
            rows_.append(dict(window=k,id=i,low=diag['interval'][0],high=diag['interval'][1],
                              fixed=diag['fixed'],**{'err'+str(n):t for n,t in enumerate(diag['fixed_error'])}))
    summaries = {}
    for k,values in results.items():
        data = [t for t in rows_ if t['window']==k]
        d = dict(empirical=markets[k][1],fixed_range=[min(r['fixed'] for r in data),
                 max(r['fixed'] for r in data)],relaxed_range=[min(r['low'] for r in data),
                 max(r['high'] for r in data)],hull={})
        for label,eq,ix in groups():
            G = np.array(values)[:,ix]
            r = cuts(G,eq)
            verify(r,G,eq)
            d['hull'][label] = r
            print(k,label,round(r['lower'],7),round(r['upper'],7),r['rounds'],flush=True)
        summaries[k] = d
    v = validate(dict(sha256_lf=sig,plan=PLAN,designs=len(results['all']),included=included,
                      windows=summaries))
    return finish(out,v,{'individual.csv':rows_})


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    for k in ('base','source','out'):
        cli.add_argument('--'+k,required=True,type=Path)
    cli.add_argument('--publish',action='store_true')
    a = cli.parse_args()
    v = run(a.base,a.source,a.out)
    if a.publish:
        write_json(OUT,validate(v))
