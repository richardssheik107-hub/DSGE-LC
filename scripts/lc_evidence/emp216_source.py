"""Reapply the unchanged historical diagnostics to exact same-day alternative quotes."""
import argparse
from pathlib import Path

import numpy as np

from . import emp216_join as layer,emp_covariance as cov,emp_gap as gap
from .record import (ROOT,VERIFY,check_hashes,fingerprints,finish,private_directory,read,
                     require,rows,write_json)

e = cov.e
DOC = ROOT/'references/lc_evidence_emp216_source_20261225.json'
PLAN = read(DOC)
OUT = VERIFY/DOC.name
FILES = list(dict.fromkeys([*cov.FILES,cov.OUT,*layer.FILES,layer.OUT,*gap.FILES,DOC,
                            Path(__file__).resolve()]))


def prices(root,join,key):
    v = layer.validate(read(layer.OUT))
    table = rows(join/'clocks.csv',v['local_sha256']['clocks.csv'])
    n = e.pair.VIEWS[key]
    rel = np.diff(e.S.ratios(e.S.historic(root,key))[0,:,:2],axis=0)
    for (j,label),old in e.pair.panels(root,key):
        sub = [r for r in table if int(r['rank'])==j][:n]
        delta = np.log([float(r['p216_lc_battery_wind'])/float(r['spot']) for r in sub])
        require(len(sub)==n and np.isfinite(delta).all(),'Matched dates')
        current = np.column_stack([old,rel])
        # Dimension zero is the mid-log price. Each other coordinate moves
        # one observed level from midpoint to the original or alternate log.
        X = np.zeros((n-1,6,n+1))
        X[:,:,0] = current
        transform = np.column_stack([delta/2.,np.diag(delta/2.)])
        X[:,0] += np.diff(transform,axis=0)
        X[:,3] -= transform[1:]
        original = X@np.r_[1.,-np.ones(n)]
        wind = X@np.ones(n+1)
        np.testing.assert_allclose(original,current,atol=1.e-12,rtol=0.)
        np.testing.assert_allclose(wind[:,0],[float(r['p216_dp']) for r in sub[1:]],
                                   atol=1.e-12,rtol=0.)
        np.testing.assert_allclose(wind[:,3],[float(r['p216_basis_'+label]) for r in sub[1:]],
                                   atol=1.e-12,rtol=0.)
        # A one-step terminal gap uses yesterday's contract in monthly time.
        prior = np.array([float(r['basis' if label=='close' else 'basis_settle']) for r in sub])
        other = prior-delta
        yield (j,label),X,original,wind,prior,other


def coef(x,sel):
    def covariances(a,b):
        u,v = [r-r.mean(axis=0) for r in (a,b)]
        return np.einsum('tik,tjl->ijkl',u,v,optimize=True)/(len(u)-1)
    common = covariances(x[sel],x[sel])
    left = sel[:-1][np.diff(sel)==1]
    cross = covariances(x[left],x[left+1])
    A = np.stack([common[i,j] for i,j in e.PAIRS]+[cross[i,j] for i,j in e.LAG])
    return .5*(A+A.transpose(0,2,1))


def upper(q):
    # u0=1, |u_j|<=1. Positive diagonals can be as large as their coefficient,
    # negative ones at most zero. Exact correlated switches are a subset.
    q = .5*(q+q.T)
    diag = np.diag(q)
    return float(q[0,0]+np.maximum(diag[1:],0.).sum()+abs(q).sum()-abs(diag).sum())


def point(q):
    u = np.ones(q.shape[-1])
    a = float(u@q@u)
    u[1:] *= -1
    return float(u@q@u),a


def certify(G,r):
    idx,diagonal = e.indices(r['block'])
    A = np.einsum('i,ijk->jk',r['w'],G[idx])
    D = G[diagonal].mean(0)
    lo,hi = -upper(-D),upper(D)
    require(lo>0. and hi>=lo,'Positive variance over entire interval')
    a,b = point(A)
    c,d = point(D)
    model = min(r['eigen_min'],r['finite'])
    large = upper(A-model*D)
    safe = -large/(hi if large<=0. else lo)
    gap1,gap2 = model-a/c,model-b/d
    require(safe<=min(gap1,gap2)+1.e-10,'Conservative enclosure')
    return gap1,gap2,safe


def run(root,join,folder,out):
    private_directory(out)
    check = cov.validate(read(cov.OUT))
    levels = e.validate(read(e.OUT))['scales']
    cap = max(r['l1'] for r in gap.local(folder))
    details,prices_out,summary = [],[],[]
    for period in PLAN['views']:
        sd = np.array(levels[period])
        n = e.pair.VIEWS[period]
        rules = [r for r in check['reports'] if r['period']==period and r['result']=='separated']
        for (j,q),X,old,new,a,b in prices(root,join,period):
            tag = dict(period=period,rank=j,quote=q)
            for source,x,y in zip(PLAN['sources'],(old,new),(a,b),strict=True):
                scores = e.pair.sm.t.rm.statistics(x[:,:4])
                realised = x[:,0]-y[:-1]
                prices_out.append(dict(tag,source=source,
                    **dict(zip(e.pair.sm.COLS,scores,strict=True)),
                    flips=int((np.sign(a)!=np.sign(b)).sum()),
                    outside=int((abs(realised)>cap).sum()),gap_sd=float(realised.std(ddof=1)),
                    half_range=float(np.ptp(realised)/2)))
            for omit,selection in enumerate(e.pair.excludes(n),-1):
                g = coef(X/sd[None,:,None],selection)
                for r in rules:
                    if r['target']=='primary' and (j!=10 or q!='close' or omit!=-1):
                        continue
                    a0,a1,a2 = certify(g,r)
                    details.append(dict(tag,omit=omit,block=r['block'],target=r['target'],
                                        original=a0,wind=a1,interval=a2))
        for r in rules:
            subset = [x for x in details if x['period']==period and x['block']==r['block']
                      and x['target']==r['target']]
            tag = dict(period=period,block=r['block'],target=r['target'])
            bounds = {k:min(x[k] for x in subset) for k in ('original','wind','interval')}
            require(abs(bounds['original']-r['lower'])<1.e-9,'Base separator')
            summary.append(dict(tag,n=len(subset),**bounds))
        print(period,[(x['block'],x['target'],round(x['interval'],6)) for x in summary
                      if x['period']==period],flush=True)
    rec = dict(plan=PLAN,sha256_lf=fingerprints(FILES),local_bound=cap,certificates=summary,
               primary=[r for r in prices_out if r['rank']==10],unmodified=True)
    return finish(out,rec,{'clocks.csv':prices_out,'bounds.csv':details})


def validate(v):
    check_hashes(v,FILES)
    require(v['plan']==PLAN and v['unmodified'] and len(v['primary'])==8 and
            len(v['certificates'])==10,'All separated cases')
    for r in v['certificates']:
        require(0.<r['original'] and r['interval']<=min(r['wind'],r['original'])+1.e-10 and
                r['n']==(1 if r['target']=='primary' else 644 if r['period']=='prior' else 540),
                'Alternative prices')
    return v


if __name__=='__main__':
    p = argparse.ArgumentParser()
    for k in ('root','join','folder','out'):
        p.add_argument('--'+k,required=True,type=Path)
    p.add_argument('--publish',action='store_true')
    a = p.parse_args()
    v = validate(run(a.root,a.join,a.folder,a.out))
    if a.publish:
        write_json(OUT,v)
    else:
        require(v==read(OUT),'Reproduction')
