"""When a survey sees some current innovations, can a forecast revision explain the stock pattern?"""
import argparse
from pathlib import Path

import numpy as np

from . import stock_schedule as sc
from .record import (VERIFY, check_hashes, close, digest, fingerprints, finish, mapped,
                     private_directory, read, require, rows, write_json)

OUT = VERIFY/'lc_evidence_schedule_information_20261224.json'
FILES = [*sc.FILES,Path(__file__).resolve()]
PLAN = dict(months=sc.MONTHS, inputs=['z_omega','z_m','z_pj','z_kappa'], subsets=list(range(16)),
            origins=sc.PLAN['windows'], measure='simple growth, common previous output denominator',
            checks=['all','original','fixed_scope','consistent_rates','omit_feb_mar'],
            model='conditional reporting only, no intramonth controls or information changes in equilibrium',
            empirical='tonnage survey in target month, not firm orders or ex ante forecasts')


def score(x,q,error):
    """Last axis is the month. Keep sd(output) fixed even if revealing everything."""
    x = np.asarray(x)
    qc = q-q.mean(axis=-1,keepdims=True)
    xc = x-x.mean(axis=-1,keepdims=True)
    ec = error-error.mean(axis=-1,keepdims=True)
    sq = np.mean(qc*qc,axis=-1)
    sx = np.mean(xc*xc,axis=-1)
    require(np.min(sq)>1.e-14 and np.min(sx)>1.e-14,'Nonconstant growth')
    return np.mean(xc*ec,axis=-1)/np.sqrt(sq*sx)


def profile(g,q,error):
    require(g.shape[-1]==q.shape[-1]+1==error.shape[-1]+1,'Stocks and changes')
    return np.stack([score(g[...,:-1],q,error),score(g[...,1:],q,error),
                     np.std(error,axis=-1)/np.std(q,axis=-1)],axis=-1)


def targets(base):
    steel = mapped(sc.pv.co.archived(base/'生产决策_20261220/Mysteel'),'month')
    seq = [steel[m] for m in PLAN['months']]
    q,plan,prior,old = [np.array([float(v[k] or v['actual_t']) for v in seq])
                        for k in ('actual_t','planned_t','prior_t','old_t')]
    require(min(q.min(),plan.min(),prior.min(),old.min())>0,'Survey levels')
    observed = sc.st.mj.observations(base,base/'夜间推进_20261223')[0]
    results = {}
    for label,col in zip(sc.PLAN['stock'],(9,33),strict=True):
        g = np.expm1(observed[col,:15,2])
        checks = results[label] = {}
        for v in PLAN['checks']:
            keep = np.array([not ((v=='fixed_scope' and bool(row['old_t'])) or
                            (v=='consistent_rates' and 'False' in
                                (row['level_rate_compatible'],row['plan_rate_compatible'])) or
                            (v=='omit_feb_mar' and row['month'][-2:] in ('02','03'))) for row in seq])
            out = old if v=='original' else q
            y = out/prior-1
            e = (out-plan)/prior

            def values(j):
                return [score(g[:-1][j],y[j],e[j]),score(g[1:][j],y[j],e[j]),np.std(e[j])/np.std(y[j])]

            unit = values(keep)
            cut = np.array([values(keep & (np.arange(len(keep))!=i)) for i in np.where(keep)[0]])
            checks[v] = dict(n=int(keep.sum()),values=unit,omit_min=cut.min(0).tolist(),omit_max=cut.max(0).tolist())
    return results


def matrices(signs):
    """For every possible realized sign row, average over indistinguishable rows."""
    require(signs.shape==(16,4) and np.all(abs(signs)==1) and len(np.unique(signs,axis=0))==16,
            'Complete sign product')
    same = signs[:,None,:]==signs[None,:,:]
    matrices = []
    for mask in PLAN['subsets']:
        sel = [j for j in range(4) if mask & (1<<j)]
        group = same[:,:,sel].all(2)
        require(np.all(group.sum(1)==2**(4-len(sel))),'Equal-size information sets')
        matrices.append(group/group.sum(1)[:,None])
    return np.array(matrices)


def exposure(q,projectors):
    """Exact variance of unresolved output growth for each observed parent month."""
    # shape: windows x previous state x 16 possible production realizations.
    v = np.einsum('ntk,bjk->bntj',q,projectors)
    unknown = q[None]-v
    orth = float(abs(unknown.mean(3)).max())
    scale = np.var(q,axis=2).mean(1)
    require(scale.min()>1.e-14 and orth<1.e-12,'Conditional expectation')
    risk = (unknown**2).mean((2,3))/scale[None]
    np.testing.assert_allclose(risk+v.var(3).mean(2)/scale[None],1.,rtol=0,atol=1.e-10)
    return unknown,risk,orth


def analyse(base,root,work,s,actual):
    _,_,z,rec,_ = sc.st.archive(base,root,s,6)
    with sc.st.fit.design(s) as key:
        m = sc.st.fit.fj.model(sc.st.fit.fj.CASES[key])
        require(list(m.p.shock_names)==PLAN['inputs'] and (m.prob==1/16).all(),'Kernel labels')
        projectors = matrices(m.eps)
    folder = work/str(s)
    doc = read(folder/'audit.json')
    check_hashes(doc,sc.FILES)
    require(doc['policy']==rec['policy'] and doc['projection']==rec['projection'],'Changed rule')
    grid = {(int(r['path']),int(r['t'])):r for r in rows(folder/'tree.csv',doc['local_sha256']['tree.csv'])}
    stock,change,views,draws,scheduled = [],[],[],[],[]
    for start in PLAN['origins']:
        for i in range(16):
            seq = [grid[i,t] for t in range(start+1,start+15)]
            q = z['q'][i,start+1:start+16]
            S = (z['inv']+z['physical'])[i,start:start+16]/2
            stock.append(S[1:]/S[:-1]-1)
            change.append(q[1:]/q[:-1]-1)
            scheduled.append(z['planned'][i,start+1:start+15]/q[:-1]-1)
            views.append(np.array([[float(r['q'+str(j)]) for j in range(16)] for r in seq])/q[:-1,None]-1)
            draws.append([int(r['selected']) for r in seq])
    g,y,q,plan = map(np.array,(stock,change,views,scheduled))
    choices = (np.arange(32)[:,None],np.arange(14),np.array(draws))
    np.testing.assert_allclose(q[choices],y,rtol=0,atol=1.e-11)
    unresolved,risk,orth = exposure(q,projectors)
    errors = unresolved[(slice(None),*choices)]
    scores = profile(g,y,errors)
    baseline = profile(g,y,y-plan)
    np.testing.assert_allclose(scores[-1],0.,rtol=0,atol=1.e-12)
    limit = np.array([a['all']['values'] for a in actual.values()])
    loose = np.array([limit[:,0].max(),limit[:,1].max(),limit[:,2].min()])
    summaries,detail = [],[]
    for mask,w in zip([*PLAN['subsets'],-1],[*scores,baseline],strict=True):
        active = None if mask==-1 else [name for j,name in enumerate(PLAN['inputs']) if mask & (1<<j)]
        near = np.column_stack((w[:,0]<=loose[0],w[:,1]<=loose[1],w[:,2]>=loose[2]))
        summaries.append(dict(mask=mask,known=active,median=np.median(w,axis=0).tolist(),
                              means=w.mean(0).tolist(),either_stock=near[:,:2].sum(0).tolist(),
                              both=int(near[:,:2].all(1).sum()),all_three=int(near.all(1).sum()),
                              remaining=None if mask==-1 else float(risk[mask].mean())))
        for i,vec in enumerate(w):
            detail.append(dict(factor=s,mask=mask,start=PLAN['origins'][i//16],path=i%16,
                               lag=vec[0],current=vec[1],relative=vec[2],all_three=bool(near[i].all())))
    # Count each path window once across the entire permissive information screen.
    union = { (v['start'],v['path']) for v in detail if v['mask']>=0 and v['all_three'] }
    return dict(factor=s,policy=rec['policy'],orthogonality=orth,table=summaries,
                union=len(union),envelope=loose.tolist(),tree=digest(folder/'audit.json')),detail

def validate(v):
    check_hashes(v,FILES)
    require(v['plan']==PLAN and len(v['cases'])==3 and not v['estimation'],'Market scope')
    for survey in sc.PLAN['stock']:
        obj = v['observed'][survey]
        require([obj[k]['n'] for k in PLAN['checks']]==[14,14,12,11,12],'Date counts')
    for s,r in zip(sc.st.fit.FACTORS,v['cases'],strict=True):
        require(r['factor']==s and r['orthogonality']<1.e-12 and 0<=r['union']<=32,'Conditional test')
        require([d['mask'] for d in r['table']]==[*PLAN['subsets'],-1],'Information sets')
        for w in r['table']:
            require(0<=w['all_three']<=w['both']<=min(w['either_stock'])<=32,'Nested tests')
            if w['mask']>=0:
                require(0<=w['remaining']<=1+1.e-10,'Conditional variance')
                for i in range(4):
                    next_info = r['table'][w['mask'] | (1<<i)]
                    require(next_info['remaining']<=w['remaining']+1.e-10,'Nested signals')
        close(r['table'][0]['remaining'],1.,1.e-12)
        close(r['table'][15]['remaining'],0.,1.e-12)
    return v


def run(base,root,work,out,upstream=sc.OUT):
    private_directory(out)
    prior = sc.validate(read(upstream))
    actual = targets(base)
    cases,detail = [],[]
    for s,v in zip(sc.st.fit.FACTORS,prior['cases'],strict=True):
        result,data = analyse(base,root,work,s,actual)
        require(result['policy']==v['policy'] and result['tree']==v['source'],'Source mismatch')
        result['passed'] = v['passed']
        cases.append(result)
        detail.extend(data)
    report = dict(sha256_lf=fingerprints(FILES),plan=PLAN,source=digest(upstream,True),
                  observed=actual,cases=cases,estimation=False)
    return finish(out,validate(report),{'information.csv':detail})


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    for key in ('base','root','work','out'):
        cli.add_argument('--'+key,type=Path,required=True)
    cli.add_argument('--upstream',type=Path,default=sc.OUT)
    cli.add_argument('--publish',action='store_true')
    args=cli.parse_args()
    report=run(args.base,args.root,args.work,args.out,args.upstream)
    if args.publish:
        require(report['source']==digest(sc.OUT,True),'Publish only against the released source')
        write_json(OUT,report)
