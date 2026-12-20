"""Moment audit preserving separation of known and hidden innovations.

Positive-semidefinite input mixtures are outer bounds, not equilibrium re-estimates.
The mask forbids correlation from silently making hidden information predictable.
"""
import argparse
from pathlib import Path

import numpy as np
from scipy.optimize import linprog, root

from . import planning_review as pr
from .record import (VERIFY,require,read,rows,fingerprints,check_hashes,digest,close,
                     write_json,finish,private_directory)

sc = pr.sc
FILES = [*pr.FILES,pr.OUT,Path(__file__).resolve()]
OUT = VERIFY/'lc_evidence_information_blocks_20261220.json'
PLAN = dict(levels=pr.PLAN['levels'],dates=pr.PLAN['windows'],
            classes=['free','separated','diagonal'],subset=[2,3,4,6,7,8],
            note='Cross-innovation covariance is relaxed only within the blocks. No timing changes. '
                 'Check the variance of the plan and of the execution gap jointly. '
                 'Re-solve unsuccessful optimizer exits with three independent starting portfolios.')


def mask(known,name):
    if name=='diagonal':
        return np.eye(3)
    require(name in ('free','separated'),'Class')
    group = np.isin(np.arange(3),known) if name=='separated' else np.zeros(3)
    return np.equal.outer(group,group).astype(float)


def basis(seq,take,t):
    x,l,q,S,F,g,u = [a[take] for a in seq]
    def gram(a,b,center=True):
        if center:
            a = a-a.mean(axis=0)
            b = b-b.mean(axis=0)
        y = np.einsum('nji,njk->ik',a,b)
        return (y+y.T)/2
    data = [(x,q,'cq','p'),(l,q,'cl','l'),(x,F,'cf','p'),(l,F,'clf','l'),
            (F,F,'vf',None),(q-F,q-F,'vm',None),(x,x,'p','p'),(l,l,'l','l')]
    B = gram(q,q)
    B0 = gram(q,q,False)
    H = []
    for a,b,key,norm in data:
        val = t[key]
        scale = 1. if norm is None else t[norm]
        if key in ('p','l'):
            val,scale = val**2,scale**2
        H.append((gram(a,b)-B*val)/scale)
    # F and Q-F depend on disjoint timing groups except scheduled shrinkage.
    uncentered = -2*gram(F,q-F,False)
    return B,np.stack(H),-2*gram(F,q-F),B0,uncentered


def restrict(blocks,visible,name):
    pattern = np.stack([mask(k,name) for k in visible])
    B,H,D,B0,D0 = blocks
    def transform(b):
        vals,v = np.linalg.eigh(b*pattern)
        require(np.min(vals)>1.e-14,'Rank')
        w = (v/np.sqrt(vals[:,None,:]))@v.transpose(0,2,1)
        require(np.max(abs(w@(b*pattern)@w-np.eye(3)))<1.e-7,'Metric')
        return w
    w,w0 = transform(B),transform(B0)
    z = w[:,None]@(H*pattern[:,None])@w[:,None]
    measures = {}
    for label,M,T in [('actual_dates',D,w),('uncentered',D0,w0)]:
        y = T@(M*pattern)@T
        vals,b = np.linalg.eigh(y)
        i = int(vals[:,-1].argmax())
        c = b[i,:,-1]
        u = T[i]@c
        cov = np.outer(u,u)*pattern[i]
        require(np.linalg.eigvalsh(cov/max(1,np.linalg.norm(cov))).min()>=-1.e-10,'PSD')
        require(np.max(np.abs(cov*(1-pattern[i])))==0,'Independence')
        close(np.sum(cov*(B if label=='actual_dates' else B0)[i]),1.,1.e-8)
        close(np.sum(cov*M[i]),vals[i,-1],1.e-8)
        measures[label] = dict(maximum=float(vals[i,-1]),id=i,unit=c.tolist())
        if name!='free' and label=='uncentered':
            require(vals[i,-1]<1.e-8,'Timing identity')
    return z,measures


def distance(x):
    final = {}
    for h in PLAN['subset']:
        B = x[:,:h]
        r = pr.joint.cuts(B,h)
        pr.joint.verify(r,B,h)
        final[str(h)] = r
    return final


def slopes(data,target):
    # Common denominator Var(q). Convex mixtures weight by the group's output variance.
    keys = ['D','announcement','price','plan_scale','miss','quantity']
    m = np.array([[float(r[k]) for k in keys] for r in data])
    m[:,2:5] **= 2
    h = target['lag_miss']
    out = {}
    for j,key in enumerate(keys[1:],1):
        sign = 1. if j==4 else -1.
        r = linprog(sign*m[:,j],-m[:,[0]].T,[-h],np.ones((1,len(m))),[1.],
                    bounds=(0,None),method='highs')
        require(r.success,'Frontier')
        a = float(r.eqlin.marginals[0])
        b = float(-r.ineqlin.marginals[0])
        require(b>=-1.e-10 and (sign*m[:,j]-a-b*m[:,0]).min()>=-1.e-7,'Dual line')
        close(a+b*h,r.fun,1.e-8)
        close(r.x.sum(),1.,1.e-10)
        require(min(r.x)>=-1.e-10 and r.x@m[:,0]>=h-1.e-8,'Primal mixture')
        out[key] = dict(limit=float(sign*r.fun),intercept=a,slope=b,
                        combination=[[int(i),float(r.x[i])] for i in np.where(r.x>0)[0]])
    return out


def recheck(cases,folder):
    out = []
    for r in cases:
        if r['test']['optimizer']:
            continue
        case = r['case']
        m = sc.Planned(case)
        q = sc.news.queue(m,case)
        def at(h):
            s = sc.lead.solve_linear(m,h)
            g = sc.augment(m,q,s,case)
            a,_ = sc.lead.leading(m,g)
            return a,s,g
        answers = []
        ref = np.load(folder/f"group{r['id']:03}.npy",allow_pickle=False)
        for start in [[0.,0.],[-.2,.1],[.2,-.2]]:
            fit = root(lambda h:at(h)[0],start,method='lm',options=dict(ftol=1.e-12,xtol=1.e-12))
            a,s,g = at(fit.x)
            _,obs = sc.news.observations(m,s,g,np.zeros((1,69),dtype=int))
            gap = float(np.max(abs(obs-ref[:,:obs.shape[1]])))
            require(fit.success and gap<1.e-9 and max(abs(a))<1.e-7,'Independent portfolio')
            answers.append(dict(initial=start,success=bool(fit.success),holdings=fit.x.tolist(),
                                peak=float(abs(a).max()),difference=gap))
        out.append(dict(id=r['id'],alternatives=answers))
    return out


def validate(v):
    check_hashes(v,FILES)
    require(v['plan']==PLAN and list(v['windows'])==list(PLAN['dates']) and
            len(v['rechecks'])==864-read(pr.OUT)['safety']['optimizer'],'Scope')
    for r in v['rechecks']:
        require(len(r['alternatives'])==3 and all(z['success'] and z['peak']<1.e-7
                and z['difference']<1.e-9 for z in r['alternatives']),'Failed exit')
    for n,t in v['windows'].items():
        require(list(t['restrictions'])==PLAN['classes'],'Masks')
        last = np.zeros(len(PLAN['subset']))
        for name,z in t['restrictions'].items():
            vals = np.array([z['distances'][str(j)]['lower'] for j in PLAN['subset']])
            require((vals-last>=-3.e-6).all() and np.min(np.diff(vals))>=-3.e-6,'Nested sets')
            require(name=='free' or z['gap']['uncentered']['maximum']<1.e-8,'Forecast split')
            require(all(-1.e-9<=r['upper']-r['lower']<=pr.joint.PLAN['tolerance']
                        for r in z['distances'].values()),'Distance')
            last = vals
    return v


def run(base,e,out):
    result = pr.validate(read(pr.OUT))
    paired = rows(e/'排产配对/paired.csv',result['local_sha256']['paired.csv'])
    src = e/'排产准备'
    require(digest(src/'audit.json')==result['original'],'Raw inputs')
    old = sc.sr.validate(read(sc.sr.OUT))['cases']
    extra = sc.validate(read(src/'audit.json'))['cases']
    visible = [r['case']['known'] for r in old+extra]
    beta = sc.sr.Starts(old[0]['case']).p.beta
    private_directory(out)
    rechecks = recheck(extra,src)
    windows = {n:pr.joint.observations(base,d) for n,d in PLAN['dates'].items()}
    bank = {n:[] for n in windows}
    for i,r in enumerate(old+extra):
        f = (e/'建设安排'/f'load{i:03}.npy') if i<288 else src/f'group{i-288:03}.npy'
        require(digest(f)==r['pulse'],'Source')
        seq = pr.extract(np.load(f,allow_pickle=False),r,beta)
        for n,(take,t) in windows.items():
            bank[n].append(basis(seq,take,t))
    summary = {}
    for n,(_,t) in windows.items():
        proof = {}
        blocks = [np.stack(z) for z in zip(*bank[n])]
        for name in PLAN['classes']:
            z,g = restrict(blocks,visible,name)
            if name=='free':
                for h,r in zip([2,3,4,6,8],result['windows'][n]['bounds'].values(),strict=True):
                    pr.joint.verify(r,z[:,:h],h)
            proof[name] = dict(distances=distance(z),gap=g)
            print(n,name,g['actual_dates']['maximum'],flush=True)
        items = [r for r in paired if r['window']==n]
        require([int(r['id']) for r in items]==list(range(1152)),'Pooled coverage')
        summary[n] = dict(restrictions=proof,fixed=slopes(items,t),target=t['vf']+t['vm']-1)
    return finish(out,validate(dict(plan=PLAN,windows=summary,rechecks=rechecks,
                                   sha256_lf=fingerprints(FILES))),{})


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    for k in ('base','e','out'):
        cli.add_argument('--'+k,type=Path,required=True)
    cli.add_argument('--publish',action='store_true')
    a = cli.parse_args()
    report = run(a.base,a.e,a.out)
    if a.publish:
        write_json(OUT,report)
