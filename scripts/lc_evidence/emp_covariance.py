"""Unrestricted contemporaneous mixtures in the space of measured finite-calendar moments."""
import argparse
from pathlib import Path

import numpy as np

from . import emp_span as e
from .record import (ROOT,VERIFY,check_hashes,digest,fingerprints,finish,private_directory,
                     read,require,write_json)

DOC = ROOT/'references/lc_evidence_emp_covariance_20261225.json'
OUT = VERIFY/DOC.name
FILES = list(dict.fromkeys([*e.FILES,e.OUT,DOC,Path(__file__).resolve()]))
PLAN = read(DOC)
TOL = PLAN['numerical']


def stack(h,t,n,scale,w):
    k = h[:,[5,4,7+w,6,0,1]].copy()
    k[:,3] -= h[:,5]
    k[:,4] -= h[:,3]
    k[:,5] -= h[:,2]
    ages = np.arange(t,t+n)[:,None]-np.arange(t+n)
    now = k[np.maximum(0,ages)]*(ages>=0)[:,:,None,None]
    inc = np.diff(now,axis=0)
    inc[:,:,3] = now[1:,:,3]
    return inc/scale[None,None,:,None]


def tensors(x,block):
    columns = e.PLAN['sets']['all' if block=='dynamic' else block]
    D = x.shape[-1]
    # Use SVD on observations, avoiding squared condition numbers on the Gram matrix.
    X = x-x.mean(0)
    flat = X[:,:,columns,:].reshape(-1,D)/np.sqrt((len(X)-1)*len(columns))
    _,s,v = np.linalg.svd(flat,full_matrices=False)
    require(s[-1]>0 and s[0]<PLAN['max_condition']*s[-1],'Rank/condition')
    lift = v.T/s
    def form(A,B):
        a,b = [(z-z.mean(0))@lift for z in (A,B)]
        m = np.einsum('tnai,tnbj->abij',a,b,optimize=True)/(len(A)-1)
        return .5*(m+m.transpose(0,1,3,2))
    full = form(x,x)
    lead = form(x[:-1],x[1:]) if block=='dynamic' else None
    mean = np.mean([full[i,i] for i in columns],axis=0)
    error = float(abs(mean-np.eye(D)).max())
    require(error<1.e-8,'Whitening')
    maps = np.array([full[u] for u in e.PAIRS if u[0] in columns and u[1] in columns]
                    +([lead[u] for u in e.LAG] if lead is not None else []))
    return maps,lift,[s[0],s[-1],s[0]/s[-1],error]


def operators(folder,sd,n,block):
    out = []
    for i in range(37):
        _,z = e.S.sp.load(folder,i)
        H = e.responses(z,n)
        for w in range(3):
            for t in e.PLAN['start']:
                T,L,cond = tensors(stack(H,t,n,sd,w),block)
                maps = np.zeros((len(T),7,7))
                maps[:,:len(L),:len(L)] = T
                # Repeat the final diagonal in unused dimensions so dummy coordinates
                # cannot create a spurious zero lower bound.
                for j in range(len(L),7):
                    maps[:,j,j] = T[:,-1,-1]
                out.append(((i,w,t,len(L)),maps,L,cond))
    return out


def search(base,g,names,Y):
    allpoints = base.copy()
    original = len(base)
    d = len(base[0])
    mats = np.stack([row[1] for row in g])
    cuts,history = [],[]
    lower,upper = -np.inf,np.inf
    best = {}
    for it in range(PLAN['rounds']):
        w,u,v,_,high,top = e.separate(allpoints,Y)
        # All unit directions are covered by this minimum eigenvalue test.
        values,vec = np.linalg.eigh((w@mats.reshape(len(g),d,-1)).reshape(len(g),7,7))
        smallest = values[:,0]
        bottom = min(float((base@w).min()),float(smallest.min()))-high
        if top<upper:
            upper = top
            keep = np.flatnonzero(u>0.)
            src = []
            for j in keep:
                if j<original:
                    src.append(dict(index=int(names[j]),mass=float(u[j])))
                else:
                    src.append(dict(cuts[j-original],mass=float(u[j])))
            best.update(x=src,y=e.sparse(np.arange(len(Y)),v))
        if bottom>lower:
            lower = bottom
            best.update(w=w.tolist(),empirical=high,eigen_min=float(smallest.min()),
                        finite=float((base@w).min()))
        history.append(dict(iteration=it+1,cuts=len(cuts),certified=lower,attained=upper))
        require(lower<=upper+TOL,'Invalid bracket')
        if upper-lower<=PLAN['tight'] or upper<=PLAN['min_gap']:
            break
        # Keep a small number of deepest cuts; termination never certifies overlap by itself.
        added = []
        for i in np.argsort(smallest):
            if len(added)>=PLAN['per_step'] or smallest[i]-high>=top-1.e-8:
                break
            tag,_,lift,_ = g[i]
            v0 = vec[i,:,0]
            point = np.einsum('k,dkl,l->d',v0,mats[i],v0)
            if any(np.max(abs(old-point))<1.e-10 for old in added):
                continue
            k = len(lift)
            require(np.max(abs(v0[k:]),initial=0.)<1.e-8,'No padded direction')
            raw = lift@v0[:k]
            raw = raw/np.linalg.norm(raw)
            added.append(point)
            cuts.append(dict(operator=int(i),direction=raw.tolist()))
        if not added:
            break
        allpoints = np.vstack([allpoints,added])
    result = ('separated' if lower>PLAN['min_gap'] else
              'overlap' if upper<=PLAN['min_gap'] else 'unresolved')
    best.update(lower=lower,upper=upper,result=result,iterations=it+1)
    return best,history


def source(root,key):
    r = e.validate(read(e.OUT))
    f = root/(key+'.npz')
    require(digest(f)==r['archive'][key],'Fixed inputs')
    with np.load(f,allow_pickle=False) as data:
        return dict(data)


def run(folder,src,out):
    private_directory(out)
    checks,history,ranks = [],[],[]
    for key,n in e.pair.VIEWS.items():
        data = source(src,key)
        for b in PLAN['blocks']:
            g = operators(folder,data['sd'],n,b)
            for j,(tag,_,_,cond) in enumerate(g):
                ranks.append(dict(period=key,block=b,j=j,case=tag[0],stock=tag[1],start=tag[2],
                                  rank=tag[3],high=cond[0],low=cond[1],condition=cond[2],err=cond[3]))
            X,s = e.unit(data['M'],b)
            for label in PLAN['support']:
                Y,ix = e.unit(data[label],b)
                require(np.array_equal(ix,np.arange(len(Y))),'Market order')
                tag = dict(period=key,block=b,target=label)
                r,h = search(X,g,s,Y)
                history.extend([dict(tag,**v) for v in h])
                print(tag,r['result'],r['lower'],r['upper'],len(h),flush=True)
                checks.append(dict(tag,**r))
    cert = dict(sha256_lf=fingerprints(FILES),plan=PLAN,reports=checks,
                max_condition=float(max(x['condition'] for x in ranks)),
                max_error=max(x['err'] for x in ranks),structural_estimation=False)
    return finish(out,cert,{'brackets.csv':history,'rank.csv':ranks})


def validate(v):
    check_hashes(v,FILES)
    require(v['plan']==PLAN and not v['structural_estimation'] and len(v['reports'])==16
            and v['max_condition']<PLAN['max_condition'] and v['max_error']<1.e-8,'Completeness')
    for r in v['reports']:
        require(r['lower']<=r['upper']+TOL and
                abs(r['lower']+r['empirical']-min(r['eigen_min'],r['finite']))<TOL and
                np.linalg.norm(r['w'],1)<=1.+TOL and
                len(r['w'])==len(e.indices(r['block'])[0]) and
                abs(sum(m['mass'] for m in r['x'])-1.)<TOL and
                abs(sum(t for j,t in r['y'])-1.)<TOL and
                r['result']==('separated' if r['lower']>PLAN['min_gap'] else
                  'overlap' if r['upper']<=PLAN['min_gap'] else 'unresolved'),'Bracket')
    return v


if __name__=='__main__':
    p = argparse.ArgumentParser()
    for k in ('folder','src','out'):
        p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--publish',action='store_true')
    args = p.parse_args()
    result = validate(run(args.folder,args.src,args.out))
    if args.publish:
        write_json(OUT,result)
    else:
        require(read(OUT)==result,'Replay')
