"""All fixed stock reporting shares by commitment vintage, across exact sign pairs."""
import argparse
from itertools import product
from pathlib import Path

import numpy as np

from . import plan_branch_read as br
from .record import (ROOT,VERIFY,check_hashes,fingerprints,finish,private_directory,read,
                     require,write_json)

DOC = ROOT/'references/lc_evidence_plan_ownership_20261225.json'
OUT = VERIFY/'lc_evidence_plan_ownership_20261225.json'
FILES = [*br.FILES,br.OUT,DOC,Path(__file__).resolve()]
PLAN = read(DOC)
EPS = 1.e-12
VARIABLES = ['spot','q','c','inv','planned','next_q','basis']


def stocks(now,prior):
    prev = prior['c']
    new = now['c']*(.25*.75/.99)
    due = prev*(.25*.25/.99)
    early = prior['c']*(.25*.75/.99)
    late = prior['physical']-prior['inv']-early
    np.testing.assert_allclose(new+due+now['inv'],now['physical'],rtol=0.,atol=1.e-12)
    ratio = now['client']/(new+due)
    require(np.ptp(ratio)<EPS and ratio.min()>=0. and ratio.max()<=1.,'Fixed custody share')
    a = np.stack([now['inv'],new,np.broadcast_to(due,new.shape)],-1)
    b = np.stack([prior['inv'],early,late],-1)
    require(min(a.min(),b.min())>0.,'Stock components')
    return a,b,float(ratio.mean())


def corners(a,l=0.,u=1.,v=0.,w=1.):
    return a@np.array([[1.,i,j] for i,j in product((l,u),(v,w))]).T


def envelope(a,b,y):
    # A ratio of affine positive stock totals is bounded by the corner ratios on each rectangle.
    def once(k):
        bounds = []
        for i,j in product(range(k),repeat=2):
            cell = (i/k,(i+1)/k,j/k,(j+1)/k)
            d = np.log(corners(a,*cell)/corners(b,*cell))
            require(d.shape[:2]==y.shape,'Stock and plan alignment')
            product_ = d*y[:,:,None]
            bounds.append([float(product_.min(2).mean()),float(product_.max(2).mean())])
        return [min(v[0] for v in bounds),max(v[1] for v in bounds)]
    raw = once(1)
    k = 16 if raw[0]<=EPS and raw[1]>=-EPS else 1
    limits = once(k) if k>1 else raw
    pure = np.mean(np.log(corners(a)/corners(b))*y[:,:,None],axis=(0,1))
    require(raw[0]-EPS<=limits[0]<=pure.min()+EPS and
            pure.max()-EPS<=limits[1]<=raw[1]+EPS,'Bounds contain corners')
    return dict(coarse=raw,grid=k,limits=limits,corners=pure.tolist())


def paired(a,now,signs,j):
    ix = {tuple(x):i for i,x in enumerate(signs)}
    lo = np.flatnonzero(signs[:,j]<0)
    flip = signs[lo].copy()
    flip[:,j] *= -1.
    hi = np.array([ix[tuple(v)] for v in flip])
    require(len(lo)==len(hi)==8,'Other signs fixed')
    values = {k:np.log(now[k]) for k in VARIABLES[:5]}
    values['next_q'] = np.log(now['planned']+now['expected_miss'])
    values['basis'] = np.log(now['forward']/now['spot'])
    change = np.stack([x[:,hi]-x[:,lo] for x in values.values()],axis=2)
    d = np.log(corners(a[:,hi])/corners(a[:,lo]))
    lower,upper = d.min(2),d.max(2)
    inc,dec = lower>EPS,upper< -EPS
    n = change[:,:,4]
    agree = (inc&(n>EPS))|(dec&(n< -EPS))
    opposite = (inc&(n< -EPS))|(dec&(n>EPS))
    signal = dict(n=n.size,positive=int(inc.sum()),negative=int(dec.sum()),same=int(agree.sum()),
                  opposite=int(opposite.sum()),ambiguous=int((~(agree|opposite)).sum()),
                  log_span=[float(lower.min()),float(upper.max())],
                  means=change.mean((0,1)).tolist(),low=change.min((0,1)).tolist(),
                  high=change.max((0,1)).tolist())
    return signal


def analyze(z,old,signs):
    a,b,ratio = stocks(z,old)
    dy = np.log(z['planned']/old['planned'])
    return dict(client_fraction=ratio,
                pooled=envelope(a,b,dy-dy.mean()),conditional=envelope(a,b,dy-dy.mean(1,keepdims=True)),
                innovations={k:paired(a,z,signs,j) for j,k in enumerate(br.pb.SHOCKS)})


def validate(v):
    check_hashes(v,FILES)
    base = br.validate(read(br.OUT))
    require(v['plan']==PLAN and v['variables']==VARIABLES and v['zero']==EPS,'Specification')
    for r,src in zip(v['cases'],base['groups'],strict=True):
        require((r['s'],r['label'],r['failed'])==(src['s'],src['label'],src['failures']),'Paired arm')
        for k in ('pooled','conditional'):
            x = r[k]
            a,b = x['limits']
            require(x['grid'] in (1,16) and a<=b and a-EPS<=min(x['corners']) and
                    b+EPS>=max(x['corners']),'All shares')
        for c in r['innovations'].values():
            require(c['n']==1280 and c['same']+c['opposite']+c['ambiguous']==1280 and
                    c['positive']+c['negative']<=1280,'All matched signs')
    return v


def run(root,source,out):
    private_directory(out)
    base = br.validate(read(br.OUT))
    cases = []
    for r in base['groups']:
        s,l = r['s'],r['label']
        a,z,x,bad = br.load(root,source,s,l)
        require(a==r['audit'] and len(bad)==r['failures'],'Same parents and failures')
        h = analyze(z,x,np.array(a['order']))
        cases.append(dict(s=s,label=l,failed=len(bad),**h))
        print(s,l,h['pooled']['limits'],h['conditional']['limits'],
              [(v['same'],v['opposite']) for v in h['innovations'].values()])
    v = validate(dict(plan=PLAN,sha256_lf=fingerprints(FILES),variables=VARIABLES,zero=EPS,cases=cases))
    return finish(out,v,{})


if __name__=='__main__':
    p = argparse.ArgumentParser()
    for k in ('root','source','out'):
        p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--publish',action='store_true')
    a = p.parse_args()
    v = run(a.root,a.source,a.out)
    if a.publish:
        write_json(OUT,v)
