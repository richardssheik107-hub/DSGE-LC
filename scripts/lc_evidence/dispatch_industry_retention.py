"""#845. How far is each common-scale ledger from allowing a feasible history?"""
import argparse
from pathlib import Path

import numpy as np

from . import dispatch_industry_rings_path as gate
from .record import ROOT,VERIFY,digest,read,require,fingerprints

REG = ROOT/'references/lc_evidence_dispatch_industry_retention_20261229.json'
PUBLIC = VERIFY/REG.name
FILES = list(dict.fromkeys([*gate.FILES,gate.PUBLIC,REG,Path(__file__).resolve(),
                            ROOT/'tests/test_lc_dispatch_industry_retention.py']))
basis,tables = gate.basis,gate.rings
TOL = 1.e-8
CASES = {'either':(1,1),'inflow_only':(1,0),'outflow_only':(0,1)}


def signature():
    require(read(REG)['id']==845,'Window and normalization')
    return basis.canonical(fingerprints(FILES))


def affine(b,L,U,r=.99):
    """Lines c+s*lambda. Positive sign requires added inflow, negative an extra outflow."""
    k = b.shape[1]
    a,c,d,f = [],[],[],[]
    for i in range(k):
        for j in range(i+1,k+1):
            n = j-i
            w = r**np.arange(n-1,-1,-1)
            a.append((L[j]-U[i])/n)
            c.append(-b[:,i:j].mean(1))
            d.append((r**n*L[i]-U[j])/w.sum())
            f.append(b[:,i:j]@w/w.sum())
    return (np.array(a),np.array(c).T),(np.array(d),np.array(f).T)


def fit(lines,plus,minus):
    """For every path eliminate lambda from all inequalities c+s*lambda <= flag*e.

    A positive slope is an upper constraint and a negative one is a lower
    constraint on lambda. Pairwise elimination also includes lambda>=0.
    """
    h = len(lines[0][0])
    s = np.column_stack([lines[0][1],lines[1][1],-np.ones(len(lines[0][1]))])
    c = np.r_[lines[0][0],lines[1][0],0.]
    flag = np.repeat([plus,minus,0],[h,h,1])
    n = len(s)
    err = np.zeros(n)
    feasible = np.ones(n,bool)
    for i in range(s.shape[1]):
        if flag[i]:
            err[s[:,i]==0.] = np.maximum(err[s[:,i]==0.],c[i])
        elif c[i]>0.:
            feasible &= s[:,i]!=0.
        for j in range(s.shape[1]):
            # cancel lambda between lower i and upper j.
            neg,pos = -s[:,i],s[:,j]
            mask = (neg>0.)&(pos>0.)
            cost = pos*c[i]+neg*c[j]
            if flag[i] or flag[j]:
                denom = pos*flag[i]+neg*flag[j]
                err[mask] = np.maximum(err[mask],cost[mask]/denom[mask])
            else:
                feasible &= ~mask | (cost<=0.)
    rhs = err[:,None]*flag-c
    z = np.divide(rhs,s,out=np.zeros_like(s),where=s!=0.)
    lower = np.max(np.where(s<0.,z,-np.inf),axis=1)
    upper = np.min(np.where(s>0.,z,np.inf),axis=1)
    chosen = lower.copy()
    can = upper>0.
    free = (chosen==0.) & can
    chosen[free] = np.minimum(upper[free]*.5,1.)
    gap = np.max((chosen[:,None]*s-rhs)[feasible],initial=0.)
    require(gap<TOL and min(chosen[feasible],default=0.)>=0.,'Eliminated scale recheck')
    return feasible,err,chosen


def history(b,L,U,errors,lam,plus,minus,r=.99):
    """Construct one simultaneous history instead of separate attainable levels."""
    k = b.shape[1]
    x = b*lam[:,None]
    a = np.full_like(x[:,0],L[0])
    d = np.full_like(x[:,0],U[0])
    bounds = [(a,d)]
    for i in range(k):
        a = np.maximum(L[i+1],r*a+x[:,i]-minus*errors)
        d = np.minimum(U[i+1],d+x[:,i]+plus*errors)
        require((a<=d+TOL).all(),'All prefixes feasible')
        bounds.append((a,d))
    y = [(a+d)*.5]
    for i in range(k-1,-1,-1):
        u = np.maximum(bounds[i][0],y[-1]-x[:,i]-plus*errors)
        v = np.minimum(bounds[i][1],(y[-1]-x[:,i]+minus*errors)/r)
        require((u<=v+TOL).all(),'Shared middle levels')
        y.append(.5*(u+v))
    t = np.column_stack(y[::-1])
    survival = np.clip((t[:,1:]-x)/t[:,:-1],r,1.)
    remainder = t[:,1:]-survival*t[:,:-1]-x
    peak = np.maximum(0.,np.maximum(remainder,-remainder).max(1))
    diff = float(max(0.,(L-t).max(initial=0.),(t-U).max(initial=0.),
                     (remainder-plus*errors[:,None]).max(initial=0.),
                     (-remainder-minus*errors[:,None]).max(initial=0.),
                     np.abs(peak-errors).max(initial=0.)))
    require(diff<=TOL,'Optimal common history')
    return t,survival,remainder,diff


def diagnostic(b,L,U):
    require(len(L)==b.shape[1]+1 and np.all(U>=L) and np.min(L)>0.,'All levels')
    lines = affine(b,L,U)
    raw,brief = {},{}
    for name,(a,c) in CASES.items():
        ok,err,lam = fit(lines,a,c)
        ix = np.flatnonzero(ok)
        t,r,d,peak = history(b[ix],L,U,err[ix],lam[ix],a,c)
        raw[name] = dict(index=ix.tolist(),error=err[ix].tolist(),scale=lam[ix].tolist(),
                         total=t.tolist(),survival=r.tolist(),excess=d.tolist())
        bound = float(min(err[ix])) if len(ix) else None
        best = (err[ix]<=bound+1.e-12) if len(ix) else np.zeros(0,bool)
        brief[name] = dict(feasible=len(ix),zero_scale=int((lam[ix]==0).sum()),
                           fit_positive=int(((err[ix]<=1.e-12)&(lam[ix]>0.)).sum()),
                           best=bound,attained_positive=bool((lam[ix][best]>0.).any()),
                           median=float(np.median(err[ix])) if len(ix) else None,reconstruction=peak)
    require(brief['either']['feasible']==len(b),'Both directions always allowed')
    return raw,brief


def inputs(lab,ed):
    h = basis.folder(lab)
    f = h/f'paths{ed}_episode.json'
    data = read(f)
    proof = read(gate.PUBLIC)['proof']
    paths = {d:{k:np.asarray(v,float) for k,v in t.items()} for d,t in data['paths'].items()}
    require(proof==data['proof'] and gate.source._panel_hash(paths,gate.source.EVENTS)==proof['paths_sha256'],
            'Original three-month histories only')
    file = h/f'history{ed}.json'
    require(digest(file)==read(tables.PUBLIC[0])['private'],'Same paired stocks')
    stocks = read(file)['series']
    a,c = tables.history.VERSIONS
    require(all(v==stocks[c][d] for d,v in stocks[a].items() if d>='2024-07'),'No early-issue differences')
    return paths,stocks[a]


def compute(lab):
    code = signature()
    gate.verify(read(gate.PUBLIC))
    h = basis.folder(lab)
    batches = []
    for ed in 'AB':
        paths,stocks = inputs(lab,ed)
        raw,result = {},{}
        for d,t in paths.items():
            i = list(stocks).index(d)
            rows = list(stocks.values())[i-1:i+3]
            divisor = rows[0]['refinery_t']+rows[0]['downstream_t']
            b = (t['q']-t['picked']-t['flex'])[:,1:]
            raw[d],result[d] = {},{}
            for w in tables.WIDTHS:
                L,U = np.array([tables.bounds(v,w)['total'] for v in rows],float).T/divisor
                raw[d][w],result[d][w] = diagnostic(b,L,U)
        fn = h/f'retention{ed}.json'
        basis.seal(fn,raw)
        info = dict(id=845,private=digest(fn),code=code,results=result)
        basis.seal(h/f'retention_summary{ed}.json',info)
        batches.append(info)
    require(batches[0]==batches[1] and signature()==code,'Twin endpoint certificates')
    return batches[0]


def verify(d):
    require(d['id']==845 and d['code']==signature() and len(bytes.fromhex(d['private']))==32,'Scope')
    for start in gate.source.EVENTS:
        for w in tables.WIDTHS:
            z = d['results'][start][w]
            require(z['either']['feasible']==4096,'Full search')
            for name,v in z.items():
                require(0<=v['reconstruction']<=TOL and v['fit_positive']<=v['feasible']<=4096
                        and ((not v['feasible'])==(v['best'] is None)),'All outcomes')
                if v['feasible']:
                    require(z['either']['best']<=v['best']+TOL and v['best']<=v['median']+TOL,
                            'Joint relaxation')
    return {k:v['printed'] for k,v in d['results'].items()}


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--lab',type=lambda t:Path(t).resolve())
    p.add_argument('--publish',action='store_true')
    a = p.parse_args()
    require(a.lab or not a.publish,'Originals required')
    body = compute(a.lab) if a.lab else read(PUBLIC)
    print(verify(body))
    if a.publish:
        basis.seal(PUBLIC,body)
