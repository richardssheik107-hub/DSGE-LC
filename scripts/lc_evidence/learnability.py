"""Local signal separation under finite observation calendars. No market fitting."""
import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np
from scipy.linalg import solve_triangular
from scipy.special import ndtr

from model.dsge.linear_re import linear_irfs, select_portfolio
from model.dsge.local_projection import LocalProjection
from . import finite_kernels as fk, finite_score as fs, recovery
from .record import (HERE, VERIFY, audit, check_hashes, close, digest, fingerprints, finish,
                     private_directory, read, require)

SPEC=HERE/'learnability_scope.json'
PLAN=read(SPEC)
OUT=VERIFY/'lc_evidence_learnability_20261219.json'
FILES=[*recovery.FILES,audit('recovery'),SPEC,Path(__file__).resolve()]
HORIZON=max(row[0] for row in PLAN['designs'].values())
BASE=fk.REFERENCE
COORDS=PLAN['coordinates']
LABELS='PQBXMCJK'  # X is the existing proxy. M is an additional direct measurement.
N=fs.T


def shifted(key,h):
    """Displace a single coordinate. The production parameters remain immutable."""
    p=BASE
    link=list(fs.LINK)
    if key in COORDS[4:7]:
        i=COORDS[4:7].index(key)
        link[i]=link[i]+h if i==1 else link[i]*np.exp(h)
    elif key in ('storage_linear','storage_quadratic','inventory_survival'):
        p=replace(p,**{key:getattr(p,key)+h})
    else:
        k=('omega','m','pj','kappa').index(key.split('_')[-1])
        which='shock_scales' if key.startswith('log_sigma') else 'shock_persistence'
        values=list(getattr(p,which))
        values[k]=values[k]*np.exp(h) if which=='shock_scales' else values[k]+h
        p=replace(p,**{which:tuple(values)})
    return p,tuple(link)


def impulses(p):
    m=LocalProjection(p)
    solution=select_portfolio(m)
    s=solution['solution']
    limits=fk.LIMITS
    roots=s['closed_eigenvalues']
    check=dict(linear=float(s['linear_equation_max_residual']),
               portfolio=float(solution['portfolio_scaled_residual']),
               neutral=int(np.sum(abs(roots-1)<limits['neutral'])),
               maxroot=float(np.max(abs(roots))),
               inventory=float(m.c0.spot*(1-p.beta*p.inventory_survival)+p.storage_linear),
               slack=float(solution['zero_risk_anchor_collateral_slack']))
    require(check['neutral']==3 and check['maxroot']<limits['maximum_root'] and
            check['linear']<limits['linear'] and check['portfolio']<limits['portfolio'] and
            solution['portfolio_solver_success'] and min(check['inventory'],check['slack'])>0,
            'First-order branch check')
    ir=linear_irfs(m,s,HORIZON-1)
    x=np.full((HORIZON,7,4),np.nan)
    for row in ir['rows']:
        j=p.shock_names.index(row['shock'])
        i=row['month']
        cost=p.shock_scales[1]*p.shock_persistence[1]**i if j==1 else 0.
        spot=row['P_percent']/100
        x[i,:,j]=[spot,row['Q_percent']/100,row['F_percent']/100-spot,cost,
                  row['C_percent']/100,row['J_percent']/100,row['K_effective_percent']/100]
    require(np.isfinite(x).all() and np.max(abs(x[:,:,3]))<1e-10,'Impulse shape')
    return x,check


def kernels(ex):
    bank,info=fk.load_bank(Path(ex)/'08_参数恢复/线性载荷')
    require(info==recovery.verify()['bank'] and PLAN['steps']==fs.PLAN['derivative_steps'],'Source')
    details=[]
    def solve(p,tag,step,ref=None):
        x,c=impulses(p)
        gap=float(np.max(abs(x[:N,:4]-ref))) if ref is not None else None
        require(gap is None or gap<1e-10,'Archived truncated kernel mismatch')
        details.append(dict(tag=tag,step=step,bank_gap=gap,**c))
        return x
    anchor=solve(BASE,'base',0.,bank[fs.BASE])
    # Retain both differentiation steps. Independently test the inactive directions.
    inputs={}
    checks=[]
    for key in COORDS+PLAN['zero_checks']:
        for h in PLAN['steps']:
            right=[]
            for d in (-h,h):
                p,link=shifted(key,d)
                ref=bank[fs.perturb(COORDS.index(key),d)[0]] if key in COORDS[:4] else None
                x=anchor if p==BASE else solve(p,key,d,ref)
                right.append((x,link))
            if key in COORDS:
                inputs[key,h]=right
            else:
                change=max(float(np.max(abs(v-anchor))) for v,_ in right)
                require(change<1e-10,'Unexpected inactive response')
                checks.append(dict(key=key,step=h,max_change=change))
    pair={}
    for spec in PLAN['pairs']:
        for value,loading in spec:
            require(value in fs.PLAN['sigma'] and loading in fs.PLAN['nuisance_grid']['lambda'],
                    'Invalid pair')
            if value not in pair:
                p=replace(BASE,shock_scales=(BASE.shock_scales[0],value,*BASE.shock_scales[2:]))
                pair[value]=anchor if p==BASE else solve(
                    p,'pair_sigma',value,bank[fs.BASE[0],value,0.,0.])
    return anchor,inputs,pair,dict(archive=info['kernels'],inactive=checks,solutions=details)


def masks(spec):
    t,kind,additional,_=spec
    ident=np.eye(t)
    diff=np.diff(ident,axis=0)
    basis=np.r_[np.flatnonzero(fs.DATES['B'].sum(axis=0)),np.arange(N,t)]
    # The original proxy calendar is a row subset of all successive differences.
    valid=np.r_[np.argmax(fs.DATES['M'],axis=1)-1,np.arange(N-1,t-1)]
    result=dict(P=diff,Q=diff,B=ident[basis],X=diff if kind=='complete' else diff[valid])
    for name in additional.replace('3',''):
        result[name]=np.diff(ident[2::3],axis=0) if additional=='M3' else diff
    if t==N and kind=='original':
        for name,old in zip('PQBX','PQBM',strict=True):
            require(np.array_equal(result[name],fs.DATES[old]),'Date mask')
    return result


def triangular(ir,t):
    """One column per monthly sign, four sign coordinates per date."""
    out=np.zeros((7,t,4*t))
    for lag in range(t):
        idx=np.arange(t-lag)
        for j in range(4):
            out[:,idx+lag,4*idx+j]=ir[lag,:,j,None]
    return out


def observed(raw,link,spec):
    t,_,_,extra_sd=spec
    lam,g,noise=link
    active=masks(spec)
    # Always retain the original channel order. Independent measurement errors
    # share the dates of their levels, even when only a difference is visible.
    cols=4+len(active)
    x=np.zeros((len(active),t,cols*t))
    for i,name in enumerate(active):
        x[i,:,:4*t]=raw['PQBMCJK'.index('M' if name=='X' else name)]
        if name=='X':
            x[i]*=lam
            x[i]+=g*x[0]
        start=(4+i)*t
        x[i,:,start:start+t]=np.eye(t)*(noise if name=='X' else fs.PLAN['errors'].get(name,extra_sd))
    return np.vstack([mask@x[i] for i,mask in enumerate(active.values())])


def pq(raw):
    # Always evaluate the same 35-month latent moment. Noise is absent here.
    p,q=np.diff(raw[:2,:N],axis=1)
    p=p-p.mean(axis=0)
    q=q-q.mean(axis=0)
    return float(np.sum(p*q)/np.sqrt(np.sum(p*p)*np.sum(q*q)))


def spread(g,v,dimension,dp):
    cols=np.ix_(dimension,dimension)
    h,b=g[cols],v[cols]
    eig=np.linalg.eigvalsh(h)
    rank=int(np.sum(eig>eig[-1]*fs.PLAN['thresholds']['rcond']))
    require(rank==len(dimension),'Rank loss in included block')
    inv=np.linalg.inv(h)
    s=inv@b@inv
    sigma=np.sqrt(np.diag(s))
    result=dict(rank=rank,ratio=float(eig.min()/eig.max()))
    def bilinear(i,j):
        return float(s[i,j]/(sigma[i]*sigma[j]))
    for j,k in enumerate(dimension):
        result[COORDS[k]]=float(sigma[j])
    eye=np.eye(len(g))
    for name,a in [('relative_scale',eye[2]-eye[1]),('latent_corr',dp)]:
        u=a[dimension]
        result[name]=float(np.sqrt(u@s@u))
    if 4 in dimension:
        u=(eye[1]+eye[4])[dimension]
        result['proxy_product']=float(np.sqrt(u@s@u))
        result['cost_loading_corr']=bilinear(dimension.index(1),dimension.index(4))
    return result

def precision(tag,spec,anchor,inputs):
    t=spec[0]
    base=triangular(anchor,t)
    A=observed(base,fs.LINK,spec)
    if tag=='status':
        require(np.array_equal(A,fs.observed(fs.raw_load(anchor[:N,:4]))),'Historical operator')
    all_diff=[]
    result={}
    for h in PLAN['steps']:
        derivatives=[]
        dp=[]
        for key in COORDS:
            def evaluate(x,link):
                raw=triangular(x,t)
                mat=observed(raw,link,spec)
                return mat@mat.T,pq(raw)
            left,right=[evaluate(x,link) for x,link in inputs[key,h]]
            derivatives.append((right[0]-left[0])/(2*h))
            dp.append((right[1]-left[1])/(2*h))
        all_diff.append(derivatives)
        G,V,_,_=fs.information(A,derivatives,4*t)
        result[h]=dict(all=spread(G,V,list(range(9)),np.array(dp)),
                       known_link=spread(G,V,[0,1,2,3,7,8],np.array(dp)))
    old,new=list(result.values())
    if tag=='status':
        previous=next(r for r in recovery.verify()['local']
                      if r['panel']=='PQBM' and r['profile']=='nuisance_all')
        overlap=spread(G,V,list(range(7)),np.array(dp))
        close(overlap['rho_m'],previous['rho_se'],1e-6)
        close(overlap['log_sigma_m'],previous['log_sigma_se'],1e-6)
    change=max(float(np.linalg.norm(x-y)/np.linalg.norm(y))
               for x,y in zip(*all_diff,strict=True))
    delta=max(abs(a-new[m][k]) for m in old for k,a in old[m].items())
    require(change<1e-4 and delta<1e-4,'Derivative discrepancy')
    return dict(n=len(A),horizon=t,norm_check=change,score_check=delta,pq=pq(base),**new),G,V


def errors(draws,spec):
    t=spec[0]
    # Common dates and sources across panels. Signs precede all independent errors.
    e=draws[:4*t]
    i=4*HORIZON
    return np.vstack([e]+[draws[i+j*HORIZON:i+j*HORIZON+t]
                          for j,k in enumerate(LABELS) if k in masks(spec)])


def oracle(z0,z1,spec):
    """Same revealed signs and independent errors. Exact whitening of the stacked noise."""
    t=spec[0]
    k=4*t
    noise=z0[:,k:]
    require(np.array_equal(noise,z1[:,k:]),'Common measurement errors')
    chol=np.linalg.cholesky(noise@noise.T)
    diff=solve_triangular(chol,z0[:,:k]-z1[:,:k],lower=True)
    parts={}
    at=0
    for name,mask in masks(spec).items():
        parts[name]=float(np.sum(diff[at:at+len(mask)]**2))
        at+=len(mask)
    # The entire P block precedes X, so subtracting the observed P contribution is exact.
    require(parts['X']<1.e-20 and at==len(diff),'Equal-product cancellation')
    total=sum(parts.values())
    return total,parts,float(ndtr(np.sqrt(total)/2))


def pairs(tag,spec,ir,draws):
    t=spec[0]
    eps=errors(draws,spec)
    checks=[]
    per_seed=[]
    signals=[]
    for i,options in enumerate(PLAN['pairs']):
        lo,hi=options
        require(lo[0]*1.25<hi[0]*.75 and abs(lo[0]*lo[1]-hi[0]*hi[1])<1e-15,
                'Disjoint target / same product')
        raw=[triangular(ir[s],t) for s,_ in options]
        A=[observed(r,(l,*fs.LINK[1:]),spec) for r,(_,l) in zip(raw,options,strict=True)]
        d2,parts,upper=oracle(*A,spec)
        y=np.hstack([a@eps for a in A])
        odds=fs.criterion(A[0],y)[0]-fs.criterion(A[1],y)[0]
        require(np.isfinite(odds).all(),'Non-finite score')
        low,high=np.split(odds,2)
        hit0=(low<0).astype(float)+.5*(low==0)
        hit1=(high>0).astype(float)+.5*(high==0)
        hits=(hit0+hit1)/2
        signals.append(hits)
        for seed,x,z in zip(PLAN['seeds'],np.split(hit0,len(PLAN['seeds'])),
                            np.split(hit1,len(PLAN['seeds'])),strict=True):
            per_seed.append(dict(tag=tag,pair=i,seed=seed,n=len(x),left=float(np.mean(x)),
                                 right=float(np.mean(z)),balanced=float(np.mean(x+z)/2)))
        checks.append(dict(pair=i,n=len(hits),lower_sigma=lo[0],higher_sigma=hi[0],
            left_corr=pq(raw[0]),right_corr=pq(raw[1]),d2=d2,channels=parts,upper=upper,
            left=float(hit0.mean()),right=float(hit1.mean()),balanced=float(hits.mean()),
            se=float(hits.std(ddof=1)/np.sqrt(len(hits)))))
    return checks,per_seed,signals


def run(ex,out):
    sig=fingerprints(FILES)
    anchor,inputs,ir,summary=kernels(ex)
    def sample(seed):
        rng=np.random.default_rng(seed)
        n=PLAN['n_per_seed']
        return np.vstack([rng.choice([-1.,1.],(4*HORIZON,n)),
                          rng.standard_normal((len(LABELS)*HORIZON,n))])
    draws=np.hstack([sample(seed) for seed in PLAN['seeds']])
    tab={}
    matrices=[]
    sampled=[]
    for key,spec in PLAN['designs'].items():
        r,G,V=precision(key,spec,anchor,inputs)
        for i,ki in enumerate(COORDS):
            for j,kj in enumerate(COORDS):
                matrices.append(dict(design=key,row=ki,col=kj,G=G[i,j],V=V[i,j]))
        result,seed_rows,hits=pairs(key,spec,ir,draws)
        if key=='status':
            baseline=hits
        for x,hit,ref in zip(result,hits,baseline,strict=True):
            gain=hit-ref
            x['gain']=float(gain.mean())
            x['gain_se']=float(gain.std(ddof=1)/np.sqrt(len(gain)))
        tab[key]=dict(**r,pairs=result)
        sampled+=seed_rows
        print(key,r['n'],flush=True)
    summary['panels']=tab
    receipt=dict(sha256_lf=sig,scope=PLAN,summary=summary)
    validate(receipt)
    tables={'scores.csv':matrices,'seeds.csv':sampled,
            'charts.csv':[dict(design=k,n=x['n'],**x['all']) for k,x in tab.items()],
            'solves.csv':summary['solutions']}
    return finish(private_directory(out),receipt,tables)


def validate(r):
    check_hashes(r,FILES)
    s=r['summary']
    require(s['archive']==recovery.verify()['bank']['kernels'] and r['scope']==PLAN,'Input or scope')
    require(len(s['inactive'])==len(PLAN['zero_checks'])*2
            and max(x['max_change'] for x in s['inactive'])<1e-10,'Slack checks')
    require(len(s['solutions'])==47 and all(x['linear']<fk.LIMITS['linear'] and
        x['portfolio']<fk.LIMITS['portfolio'] and x['neutral']==3 and x['slack']>0
        and x['inventory']>0 and x['maxroot']<fk.LIMITS['maximum_root']
        and (x['bank_gap'] is None or x['bank_gap']<1e-10) for x in s['solutions']),'Solutions')
    cases=s['panels']
    require(cases.keys()==PLAN['designs'].keys() and cases['status']['n']==116,'Panels')
    for name,x in cases.items():
        spec=PLAN['designs'][name]
        require(x['all']['rank']==9 and x['known_link']['rank']==6 and
                x['horizon']==spec[0] and x['n']==sum(len(a) for a in masks(spec).values()) and
                x['norm_check']<1e-4 and x['score_check']<1e-4,'Precision')
        close(x['pq'],cases['status']['pq'],1e-12)
        for i,a in enumerate(x['pairs']):
            require(a['pair']==i and a['n']==PLAN['n_per_seed']*len(PLAN['seeds']) and
                    set(a['channels'])==set(masks(spec)) and a['channels']['X']<1e-20 and
                    0<=a['left']<=1 and 0<=a['right']<=1,'Pair scores')
            close(a['d2'],sum(a['channels'].values()),1e-12)
            close(a['upper'],ndtr(np.sqrt(a['d2'])/2),1e-12)
            close(a['balanced'],(a['left']+a['right'])/2,1e-12)
            close(a['gain'],a['balanced']-cases['status']['pairs'][i]['balanced'],1e-12)
        require(len(x['pairs'])==len(PLAN['pairs']),'Pair coverage')
    return s


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--ex',type=Path)
    cli.add_argument('--out',type=Path)
    args=cli.parse_args()
    require(bool(args.ex)==bool(args.out),'Use both directories')
    receipt=run(args.ex,args.out) if args.ex else read(OUT)
    z=validate(receipt)
    if args.ex and OUT.exists():
        require(read(OUT)==receipt,'Preserve different reproduction for review')
    print(len(z['solutions']),len(z['panels']))
