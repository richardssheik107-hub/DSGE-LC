"""Three matched forward returns, two calendar spread changes, no spot or CPI assumption."""
import argparse
from pathlib import Path
from itertools import product

import numpy as np
from scipy.optimize import linprog

from . import live_timing_score as prev
from .record import ROOT,VERIFY,check_hashes,require,rows,read,private_directory,fingerprints,finish,write_json

DOC = ROOT/'references/lc_evidence_live_striptest_20261225.json'
OUT,P = VERIFY/DOC.name,read(DOC)
FILES = list(dict.fromkeys([*prev.FILES,prev.OUT,DOC,Path(__file__).resolve()]))
SAMPLES = list(product(range(1,11),['close','settle','within'],P['coverage']))


def market(source):
    data = rows(source/'strip.csv',read(prev.curve.OUT)['local_sha256']['strip.csv'])
    result = {}
    for a in range(1,11):
        r = [v for v in data if int(v['rank'])==a and v['month']<='2026-06']
        require(len(r)==26 and r[0]['month']=='2024-05','Observed clocks')
        for b,c in zip(r,r[1:]):
            for j in range(1,4):
                require(b['code'+str(j+1)]==c['code'+str(j)] and
                        min(float(v[key+str(k)]) for v,k in ((b,j+1),(c,j))
                            for key in ('interest','vol'))>0,'Matched and liquid')
        def matrix(key):
            return np.asarray([[float(v[key+str(j)]) for j in range(1,5)] for v in r])
        flags = matrix('in_range')
        usable = (flags[:-1,1:].min(1)>0)&(flags[1:,:3].min(1)>0)
        full = {}
        for q in ('close','settle'):
            y = np.log(matrix(q))
            changes = y[1:,:3]-y[:-1,1:]
            slopes = np.diff(changes,axis=1)
            np.testing.assert_allclose(slopes,np.diff(y[1:,:3],axis=1)-np.diff(y[:-1,1:],axis=1),
                                       rtol=0,atol=1.e-12)
            full[q] = slopes
        for label,n in product(('close','settle','within'),P['coverage']):
            mask = np.arange(len(usable))<n-1
            if label=='within':
                mask &= usable
            alt = full['close']-full['settle']
            result[a,label,n] = (full['close' if label=='close' else 'settle'][mask],
                                  alt[mask],np.flatnonzero(mask)<21)
    return result


def generators(z):
    T,W,M = z['T'],z['W'],z['M']
    np.testing.assert_allclose(M[5]@T,M[6],atol=1.e-10,rtol=0)
    np.testing.assert_allclose(M[6]@T,M[-1],atol=1.e-10,rtol=0)
    return np.diff(np.stack([M[6]@W,M[-1]@W,(M[-1]@T)@W]),axis=0)


def normals(G,signs):
    keep = np.linalg.norm(G,axis=0)>1.e-16
    cols = G[:,keep]
    basis = np.vstack([np.eye(2),np.column_stack([-cols[1],cols[0]])])
    basis = basis/abs(basis).sum(1)[:,None]
    A = np.vstack([basis,-basis])
    width = abs(A@G).sum(1)
    points = signs@G.T
    np.testing.assert_allclose((A@points.T).max(1),width,atol=1.e-12,rtol=0)
    rank = int(np.linalg.matrix_rank(G))
    require(rank==2 or rank==1,'At least one direction')
    return A,width,points,rank


def lower(A,b,w):
    # Translate by c, pay the smallest common nonnegative support expansion.
    norm = np.max(abs(w))
    require(norm>0,'Scale')
    bound = np.column_stack([A,w/norm])
    r = linprog([0.,0.,1.],-bound,-b,bounds=[(None,None),(None,None),(0,None)],
                method='highs',options={'primal_feasibility_tolerance':1.e-10,
                                        'dual_feasibility_tolerance':1.e-10})
    require(r.success and np.max(b-bound@r.x)<1.e-8,'Primal shift')
    dual = -r.ineqlin.marginals
    require(abs(dual@b-r.x[-1])<1e-8 and max(abs(dual@A))<1e-8 and
            np.min(dual)>-1e-9 and dual@bound[:,-1]<1+1.e-8,'Dual witness')
    return float(r.x[-1]/norm)


def match(design,panel):
    A,w,points,rank = design
    y,alternate,pre = panel
    projection = y@A.T
    raw = (projection-w).max(1)
    err = np.maximum(raw,0.)
    shifted = ((y-y[pre].mean(0))@A.T-w).max(1)
    discrepancy = abs(alternate).max(1)
    far = abs(y[:,None]-points).max(2).min(1)
    require(np.all(err<=far+1e-10),'Hull contains all vertices')
    rhs = projection.max(0)
    slack = lower(A,rhs-w,np.ones(len(w)))
    scale = None if rank<2 else lower(A,rhs,w)
    return dict(n=len(y),outside=int((err>1.e-10).sum()),held=int((~pre).sum()),
                late=int((shifted[~pre]>1e-10).sum()),early=int((shifted[pre]>1e-10).sum()),
                median=float(np.median(err)),maximum=float(err.max()),add=slack,dilation=scale,
                alternative=float(np.median(discrepancy)),larger=int((err>discrepancy+1.e-10).sum()),
                signed=float(np.median(far)),matches=int((far<1.e-10).sum()))


def run(strip,local,parts,timing,dest):
    private_directory(dest)
    data = market(strip)
    controls = prev.sc.verify(read(prev.sc.OUT))
    upstream = prev.validate(read(prev.OUT))
    scenarios = []
    localrows = []
    repeated = {}
    for plan,n in [('timing',len(prev.tim.CASES)),('supply',len(prev.tim.sc.CASES))]:
        for i in range(n):
            if plan=='timing':
                r,z = prev.tim.load(timing,i)
                old = upstream['cases'][i]
            else:
                r,z = prev.tim.sc.load(local/str(i%parts),i)
                old = controls['cases'][i]
            require(r['ok'] and r['artifact']==old['artifact'],'Local coefficients and approval')
            G = generators(z)
            design = normals(G,z['signs'])
            item = dict(family=plan,index=i,policy=r['artifact'],rank=design[-1])
            if plan=='timing' and r['trial'][1]=='original':
                repeated[r['trial'][0]] = G
            elif plan=='supply' and i in repeated:
                np.testing.assert_allclose(repeated[i],G,rtol=0,atol=1.e-11)
            comparisons = []
            for rank,q,h in SAMPLES:
                row = match(design,data[rank,q,h])
                comparisons.append(row)
                localrows.append(dict(family=plan,index=i,rank=rank,quote=q,months=h,**row))
                if (rank,q,h)==(10,'close',26):
                    item['main'] = row
            other = [a for a in comparisons if a['n']==25]
            item.update(min_outside=min(x['outside'] for x in other),
                        min_add=min(x['add'] for x in other),
                        min_dilation=min((x['dilation'] for x in other if x['dilation'] is not None),default=None))
            scenarios.append(item)
            if i%10==0:
                print(plan,i,item['main']['outside'],item['main']['add'],flush=True)
    return finish(dest,dict(sha256_lf=fingerprints(FILES),plan=P,scenarios=scenarios,
                            total=len(localrows),same=sorted(repeated),estimated=False),
                  {'panels.csv':localrows})


def validate(r):
    check_hashes(r,FILES)
    require(r['plan']==P and r['total']==216*60 and r['same']==prev.tim.PARENTS
            and not r['estimated'],'Full scope')
    require([(a['family'],a['index']) for a in r['scenarios']]==
            [(q,i) for q,n in [('timing',56),('supply',160)] for i in range(n)],'Cases')
    for a in r['scenarios']:
        b = a['main']
        require(b['n']==25 and 0<=a['min_outside']<=b['outside']<=25 and 0<=b['late']<=b['held']==4
                and 0<=b['early']<=21 and 0<=a['min_add']<=b['add']<=b['maximum']+1e-8
                and 0<=b['median']<=b['signed']+1.e-10,'Paired evidence')
    return r


if __name__=='__main__':
    p = argparse.ArgumentParser()
    for k in ('strip','local','timing','dest'):
        p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--parts',type=int,required=True)
    p.add_argument('--public',action='store_true')
    args = vars(p.parse_args())
    public = args.pop('public')
    x = validate(run(**args))
    if public:
        write_json(OUT,x)
