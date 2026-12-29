"""#848. Separate trade participation, domestic dispatch and use of materials."""
import argparse
from pathlib import Path

import numpy as np

from . import dispatch_industry_external as ex
from .record import ROOT,VERIFY,digest,read,require,fingerprints

REG = ROOT/'references/lc_evidence_dispatch_industry_routing_20261229.json'
PUBLIC = VERIFY/REG.name
FILES = list(dict.fromkeys([*ex.FILES,ex.PUBLIC,REG,Path(__file__).resolve(),
                            ROOT/'tests/test_lc_dispatch_industry_routing.py']))
basis = ex.basis
EPS = 1.e-8


def signature():
    require(read(REG)['id']==848,'Conditions after the aggregate test')
    return basis.canonical(fingerprints(FILES))


def allowance(use,L,U,a,b,lo,hi,r=.99):
    """Sharp common cap on additional removals in any month, not their sum.

    More model use reduces every extra outflow bound. Take the greatest
    conversion allowed by supply across ALL subintervals and the base Q box.
    """
    n,k = use.shape
    top = hi.copy()
    for i in range(k):
        for j in range(i+1,k+1):
            top = np.minimum(top,(U[i]-L[j]+b[i:j].sum())/use[:,i:j].sum(1))
    require(np.all(top>=lo) and np.min(top)>0.,'A shortfall cannot be remedied by an extra removal')
    e = np.zeros(n)
    starts,ends = np.zeros(n,int),np.zeros(n,int)
    for i in range(k):
        for j in range(i+1,k+1):
            w = r**np.arange(j-i-1,-1,-1)
            extra = (r**(j-i)*L[i]+a[i:j]@w-U[j]-top*(use[:,i:j]@w))/w.sum()
            active = extra>e
            starts[active],ends[active] = i,j
            e = np.maximum(e,extra)
    # Construct a common-scale path at each individual bound.
    left,right = np.full(n,L[0]),np.full(n,U[0])
    boxes = [(left,right)]
    for t in range(k):
        left = np.maximum(L[t+1],r*left+a[t]-e-top*use[:,t])
        right = np.minimum(U[t+1],right+b[t]-top*use[:,t])
        require(np.max(left-right)<=EPS,'Forward feasible intervals')
        boxes.append((left,right))
    history = [.5*(left+right)]
    for t in range(k-1,-1,-1):
        lower = np.maximum(boxes[t][0],history[-1]-b[t]+top*use[:,t])
        upper = np.minimum(boxes[t][1],(history[-1]-a[t]+e+top*use[:,t])/r)
        require(np.max(lower-upper)<=EPS,'Backsubstitution')
        history.append(.5*(lower+upper))
    totals = np.column_stack(history[::-1])
    d = totals[:,1:]+use*top[:,None]
    err = float(max(0.,np.max(d-totals[:,:-1]-b),
                    np.max(np.abs(np.maximum(0.,r*totals[:,:-1]+a-d).max(1)-e)),
                    np.max(L-totals),np.max(totals-U)))
    require(err<=EPS,'Sharp cap replay')
    return e,dict(upper=top.tolist(),extra=e.tolist(),first=starts.tolist(),end=ends.tolist(),
                  stock=totals.tolist(),error=err)


def locate(totals,levels,lam,qlo,qhi,M,X,picked,flex,r=.99):
    """Recover stocks, losses and shipments without using paid stock twice."""
    n,k = picked.shape
    require(n>0 and totals.shape==(n,k+1),'Positive collection of witnesses')
    Rl,Rh,Cl,Ch = levels
    Rlow,Rhigh = np.maximum(Rl,totals-Ch),np.minimum(Rh,totals-Cl)
    require((Rlow<=Rhigh+EPS).all(),'Same printed endpoints at the two locations')
    R = (Rlow+Rhigh)/2
    C = totals-R
    use = lam[:,None]*(picked+flex)
    # T' + use = carry + output + i - x. Choose the smallest absolute
    # cross-boundary flow, then an admissible common retention and Q.
    req = totals[:,1:]+use
    prev = totals[:,:-1]
    cross = np.maximum(req-prev-qhi,0.)-np.maximum(r*prev+qlo-req,0.)
    arrival,export = np.maximum(cross,0.),np.maximum(-cross,0.)
    rho = np.clip((req-cross-qlo)/prev,r,1.)
    q = req-cross-rho*prev
    G = q+rho*R[:,:-1]-R[:,1:]
    f = G-export-lam[:,None]*picked
    err = float(max(0.,np.max(qlo-q),np.max(q-qhi),np.max(-f),np.max(arrival-M),np.max(export-X),
                    np.max(np.abs(C[:,1:]-rho*C[:,:-1]-f+lam[:,None]*flex-arrival)),
                    np.max(Rl-R),np.max(R-Rh),np.max(Cl-C),np.max(C-Ch)))
    require(err<=EPS,'No double use of exports, receipts or toll quantities')
    return dict(error=err,plant=R.tolist(),downstream=C.tolist(),rate=rho.tolist(),q=q.tolist(),
                imports=arrival.tolist(),exports=export.tolist(),flex=f.tolist())


def analyze(d,t,panel,stocks,line,version,w):
    j = list(stocks).index(d)
    dates = list(stocks)[j-1:j+3]
    cell = [ex.gate.rings.bounds(stocks[m],w) for m in dates]
    L,U = np.array([p['total'] for p in cell],float).T
    levels = np.array([[*p['refinery'],*p['downstream']] for p in cell],float).T
    Rl,Rh,Cl,Ch = levels
    qlo,qhi = np.array([panel[m][line] for m in dates]).T
    M,X = np.array([[r[1] for r in panel[m][version]] for m in dates[1:]]).T
    lo,hi = qlo[0]/t['q'][:,0],qhi[0]/t['q'][:,0]
    q0 = .5*(qlo[0]+qhi[0])
    a,b = qlo[1:]-X,qhi[1:]+M
    picked,flex = t['picked'][:,1:],t['flex'][:,1:]
    use = picked+flex
    ok,proof = ex.feasible(use,L,U,a,b,lo,hi)
    cap,attain = allowance(use,L,U,a,b,lo,hi)
    require(np.array_equal(ok,cap<=EPS),'Same support at zero')
    # No exports at the buyer. If flexible domestic receipts equal flexible
    # use, downstream net accumulation z equals the assigned imports >=0.
    zmax = Ch[1:]-.99*Cl[:-1]
    zmin = Cl[1:]-Ch[:-1]
    gmin = qlo[1:]+.99*Rl[:-1]-Rh[1:]
    fixed_excluded = zmax<0.
    require(fixed_excluded.any(),'Need a joint LP if all months allow unchanged domestic purchasing')
    protected = bool((gmin-hi[:,None]*picked>=0.).all())
    flexible = bool((zmin+lo[:,None]*flex>=0.).all())
    details = dict(aggregate=proof,attain=attain)
    error = 0.
    if ok.any():
        details['dispatch'] = locate(np.asarray(proof['witness_total']),levels,
                                    np.asarray(proof['witness_lambda']),qlo[1:],qhi[1:],M,X,picked[ok],flex[ok])
        error = details['dispatch']['error']
    best = np.min(cap)
    ix = cap<=best+EPS
    blocks = sorted({(attain['first'][i],attain['end'][i]) for i in np.flatnonzero(ix)}) if best>EPS else []
    summary = dict(paths=len(ok),aggregate=int(ok.sum()),origins=int(ok.reshape(8,-1).any(1).sum()),
                   fixed_excluded=fixed_excluded.tolist(),protected=protected,flexible=flexible,
                   fixed=0,adjustable=int(ok.sum()),min_cap=float(best/q0),binding=[list(k) for k in blocks],
                   error=max(proof['error'],attain['error'],error))
    return details,summary


def compute(lab):
    code = signature()
    h = basis.folder(lab)
    prior = read(ex.PUBLIC)
    ex.verify(prior)
    batches = []
    for ed in 'AB':
        paths,stocks = ex.audit.inputs(lab,ed)
        panel,src = ex.sources(lab,stocks)
        require(src==prior['source'],'Same original trade receipts')
        data,brief = {},{}
        for d,t in paths.items():
            for w in ex.gate.rings.WIDTHS:
                for line in ex.LINE:
                    for v in ex.VERSIONS:
                        key = '_'.join([d,w,line,v])
                        details,summary = analyze(d,t,panel,stocks,line,v,w)
                        require(prior['results'][key]['gross']['anchor']['eligible']<=summary['aggregate'],
                                'No deletion of earlier gross-flow support')
                        data[key],brief[key] = details,summary
        file = h/f'routing{ed}.json'
        basis.seal(file,data)
        body = dict(id=848,code=code,private=digest(file),results=brief)
        basis.seal(h/f'routing_summary{ed}.json',body)
        batches.append(body)
    require(batches[0]==batches[1] and signature()==code,'Paired dispatch evidence')
    return batches[0]


def verify(d):
    require(d['id']==848 and d['code']==signature() and len(bytes.fromhex(d['private']))==32
            and len(d['results'])==24,'Source grid')
    out = {}
    for k,v in d['results'].items():
        require(0==v['fixed']<=v['adjustable']==v['aggregate']<=v['paths']==4096
                and any(v['fixed_excluded']) and v['error']<=EPS and v['min_cap']>=0.
                and (v['aggregate']>0)==(v['min_cap']==0.),'Closed dispatch and restricted exits')
        if 'printed' in k:
            out[k] = (v['aggregate'],v['min_cap'],v['binding'],v['fixed_excluded'])
    return out


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--lab',type=lambda t:Path(t).resolve())
    p.add_argument('--publish',action='store_true')
    a = p.parse_args()
    require(a.lab or not a.publish,'Private data required')
    body = compute(a.lab) if a.lab else read(PUBLIC)
    print(verify(body))
    if a.publish:
        basis.seal(PUBLIC,body)
