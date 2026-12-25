"""Relax shock variances across all production candidates without changing any policy."""
import argparse
from itertools import combinations_with_replacement
from pathlib import Path

import numpy as np
from scipy.optimize import linprog

from . import emp_paired as pair
from .record import (ROOT,VERIFY,check_hashes,digest,fingerprints,finish,private_directory,
                     read,require,write_json)

DOC = ROOT/'references/lc_evidence_emp_span_20261225.json'
OUT = VERIFY/DOC.name
FILES = list(dict.fromkeys([*pair.FILES,DOC,Path(__file__).resolve()]))
PLAN = read(DOC)
S = pair.scr
V = PLAN['variables']
PAIRS = list(combinations_with_replacement(range(6),2))
LAG = [tuple(u) for u in PLAN['lag']]
LABELS = [V[i]+'_'+V[j] for i,j in PAIRS]+[V[i]+'_next_'+V[j] for i,j in LAG]
DIAG = [PAIRS.index((k,k)) for k in range(6)]
OPTIONS = {'primal_feasibility_tolerance':1.e-9,'dual_feasibility_tolerance':1.e-9}


def indices(b):
    sel = PLAN['sets']['all' if b=='dynamic' else b]
    entries = [k for k,(i,j) in enumerate(PAIRS) if i in sel and j in sel]
    if b=='dynamic':
        entries.extend(range(len(PAIRS),len(LABELS)))
    return entries,[DIAG[j] for j in sel]


def trace(panel,scale,ix):
    # panel: growth date, column, dated innovation, innovation type
    def products(x,y):
        u,v = [z-z.mean(0) for z in (x,y)]
        return np.einsum('tikd,tjkd->dij',u,v)/(len(x)-1)
    p = panel/scale[None,:,None,None]
    x = p[ix]
    ii = ix[:-1][np.diff(ix)==1]
    full = products(x,x)
    lead = products(p[ii],p[ii+1])
    return np.column_stack([full[:,a,b] for a,b in PAIRS]+[lead[:,a,b] for a,b in LAG])


def observations(root,key):
    raw = S.historic(root,key)[0]
    n = len(raw)
    rel = np.diff(S.ratios(raw)[:,:2],axis=0)
    markets = dict(pair.panels(root,key))
    base = (10,'close')
    scales = np.std(np.column_stack([markets[base],rel]),axis=0,ddof=1)
    require(scales.min()>0,'Market scale')
    inputs = []
    for label,x in markets.items():
        panel = np.column_stack([x,rel])[:,:,None,None]
        inputs.append(np.vstack([trace(panel,scales,j) for j in pair.excludes(n)]))
    g = np.stack(inputs)
    primary = g[list(markets).index(base),:1]
    np.testing.assert_allclose(primary[:,DIAG],1.,atol=1.e-12,rtol=0)
    return scales,dict(primary=primary,clocks=g[:,0],wide=g.reshape(-1,g.shape[2]))


def origin(impulse,start,n,scales):
    t = np.arange(start,start+n)[:,None]-np.arange(start+n)
    L = impulse[t.clip(min=0)]*(t>=0)[:,:,None,None]
    u = np.diff(L,axis=0)
    u[:,:,3] = L[1:,:,3]
    return trace(u.transpose(0,2,1,3),scales,np.arange(n-1))


def recording(n,scale):
    # Innovations in six distinct log levels. Any F/P cross-effect enters once.
    s = np.array(pair.ep.anchor.PLAN['shares'])
    m = np.zeros((n,6,6))
    m[0,0,0] = m[0,2,2] = 1.
    m[0,3,:2] = [-1.,1.]
    m[0,1,3:] = s
    m[0,4,3:] = np.r_[1.,-s[1:]/s[1:].sum()]
    m[0,5,4:] = [1.,-1.]
    return origin(m,0,n,scale)


def responses(z,n):
    u = z['W']
    h = []
    for j in range(n+max(PLAN['start'])):
        h.append(z['M']@u)
        u = z['T']@u
    H = np.stack(h)
    require(abs(H[:,:,3]).max()<1.e-13,'Slack collateral')
    return np.delete(H,3,axis=2)


def grid(folder,scale,n):
    names,matrices = [],[]
    for index in range(len(S.KEYS)):
        _,z = S.sp.load(folder,index)
        H = responses(z,n)
        extra = S.sp.PLAN['families'][S.KEYS[index]]
        directions = [0,1,2]+[4+i for i in extra]
        for w,cover in enumerate(PLAN['inventory']):
            h = H[:,[5,4,7+w,6,0,1]].copy()
            h[:,3] -= H[:,5]
            h[:,4] -= H[:,3]
            h[:,5] -= H[:,2]
            for t in PLAN['start']:
                block = origin(h,t,n,scale)
                matrices.append(block)
                names.extend((index,w,t,u) for u in directions)
    matrices.append(recording(n,scale))
    names.extend((-1,-1,-1,i) for i in range(6))
    x = np.vstack(matrices)
    require(len(names)==len(x)==2490 and np.isfinite(x).all(),'Family support')
    return x,np.array(names,dtype=int)


def unit(a,block):
    entries,d = indices(block)
    vol = a[:,d].mean(1)
    use = np.flatnonzero(vol>1.e-24)
    nil = a[vol<=1.e-24][:,entries]
    require(np.all(abs(nil)<1.e-23),'Null source')
    return a[use][:,entries]/vol[use,None],use


def sparse(ix,q):
    require(q.min()>=-1.e-8 and abs(q.sum()-1.)<=1.e-7,'Probability mass')
    return [[int(ix[j]),float(q[j])] for j in np.flatnonzero(q>0)]


def separate(X,Y):
    # Dual separator and the primal empirical/model mixtures from its multipliers.
    nx,ny,d = len(X),len(Y),X.shape[1]
    mat = np.vstack([np.c_[-X,X,np.ones(nx),np.zeros(nx)],
                     np.c_[Y,-Y,np.zeros(ny),-np.ones(ny)],
                     np.r_[np.ones(2*d),0.,0.]])
    r = linprog(np.r_[np.zeros(2*d),-1.,1.],mat,np.r_[np.zeros(nx+ny),1.],
                bounds=[(0.,None)]*(2*d)+[(None,None)]*2,method='highs',options=OPTIONS)
    require(r.success,'Hull optimization: '+str(r.message))
    w = r.x[:d]-r.x[d:2*d]
    w /= max(1.,np.linalg.norm(w,1))
    a,b = np.split(-r.ineqlin.marginals[:-1],[nx])
    low,high = float(np.min(X@w)),float(np.max(Y@w))
    err = float(abs(a@X-b@Y).max())
    require(abs(err-low+high)<=PLAN['verify'] and abs(err+r.fun)<=PLAN['verify'],'Dual gap')
    return w,a,b,low,high,err


def score(M,tags,targets,block,mode,data):
    if mode=='common':
        sub = tags[:,0]==0
    elif mode=='independent':
        sub = tags[:,0]>=0
    else:
        sub = np.ones(len(M),dtype=bool)
    X,ix = unit(M[sub],block)
    row = np.flatnonzero(sub)[ix]
    Y,jx = unit(targets[data],block)
    w,u,v,lo,hi,err = separate(X,Y)
    return dict(block=block,mode=mode,data=data,sources=len(X),targets=len(Y),
                lower=lo-hi,upper=err,model=lo,market=hi,separated=bool(lo-hi>PLAN['eps']),
                weight=w.tolist(),x=sparse(row,u),y=sparse(jx,v))


def run(root,folder,out):
    private_directory(out)
    results,archive,scales,lines = [],{}, {},[]
    for key,n in pair.VIEWS.items():
        sd,targets = observations(root,key)
        M,tags = grid(folder,sd,n)
        f = out/(key+'.npz')
        with f.open('xb') as h:
            np.savez_compressed(h,**targets,M=M,tags=tags,sd=sd)
        archive[key] = digest(f)
        scales[key] = sd.tolist()
        for b in PLAN['blocks']:
            for kind in PLAN['mode']:
                temp = []
                for data in PLAN['data']:
                    r = dict(period=key,**score(M,tags,targets,b,kind,data))
                    results.append(r)
                    lines.append({k:v for k,v in r.items() if k not in ('x','y','weight')})
                    temp.append(round(r['lower'],6))
                print(key,b,kind,temp,flush=True)
    info = dict(sha256_lf=fingerprints(FILES),plan=PLAN,labels=LABELS,scales=scales,
                cases=results,archive=archive,structural_estimation=False)
    return finish(out,info,{'distances.csv':lines})


def validate(v):
    check_hashes(v,FILES)
    require(v['plan']==PLAN and v['labels']==LABELS and not v['structural_estimation'],'Design')
    levels = {}
    for r in v['cases']:
        d,kind,target,b = (r[k] for k in ('period','mode','data','block'))
        levels[d,kind,target,b] = r['upper']
        require(abs(r['lower']-r['upper'])<=PLAN['verify']
                and abs(r['lower']-r['model']+r['market'])<=1.e-10
                and (r['lower']>PLAN['eps'])==r['separated']
                and len(r['weight'])==len(indices(b)[0]) and np.linalg.norm(r['weight'],1)<=1.+1.e-10
                and all(abs(sum(h for j,h in r[k])-1.)<1.e-7 for k in ['x','y']),'Gap')
    require(len(levels)==len(v['cases'])==90,'Full design')
    for d in pair.VIEWS:
        for b in PLAN['blocks']:
            A = np.array([[levels[d,k,j,b] for j in PLAN['data']] for k in PLAN['mode']])
            require(np.diff(A,axis=1).max()<PLAN['verify'] and np.diff(A,axis=0).max()<PLAN['verify'],
                    'Nested hulls')
    return v


if __name__=='__main__':
    p = argparse.ArgumentParser()
    for name in ('root','folder','out'):
        p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--publish',action='store_true')
    args = p.parse_args()
    result = validate(run(args.root,args.folder,args.out))
    if args.publish:
        write_json(OUT,result)
    else:
        require(result==read(OUT),'Reproduction')
