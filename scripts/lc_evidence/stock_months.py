"""A necessary condition for fixed factory coverage in the paired survey periods."""
import argparse
from pathlib import Path

import numpy as np

from . import stock_balance as sb
from .record import (ROOT,VERIFY,check_hashes,fingerprints,finish,private_directory,read,
                     require,write_json)

DOC = ROOT/'references/lc_evidence_stock_months_20261225.json'
OUT = VERIFY/'lc_evidence_stock_months_20261225.json'
FILES = [*sb.FILES,sb.OUT,DOC,Path(__file__).resolve()]
PLAN = read(DOC)
NAMES = ['free','new','old','constant']


def reference(q,h):
    y = h[0,1:-1]/q[0,:-1]
    require(y.shape==(24,) and y.min()>0.,'Stock coverage')
    j = np.arange(24)
    values = []
    for k in range(-1,26):
        for keep in [(j>k)|(j+2<k), j+1!=k]:
            a,b = [float(y[keep&mask].mean()) for mask in [j<14,j>=14]]
            values.append([a,b,b/a])
    return dict(full=values[0],triples=np.quantile(values[::2],[0,1],axis=0).tolist(),
                single=np.quantile(values[1::2],[0,1],axis=0).tolist(),
                upper=float(np.max(values,axis=0)[2]),lower=float(np.min(values,axis=0)[2]))


def bounds(q,g):
    require(q.ndim==2 and q.shape[1]==24 and g.shape==(*q.shape,4)
            and min(q.min(),g.min())>0.,'Positive terms')
    a,b = [v.mean(1) for v in np.split(g/q[...,None],[14],axis=1)]
    ratios = b/a
    require(np.isfinite(ratios).all(),'Finite ratios')
    return ratios,ratios.min(1),ratios.max(1)


def compare(root,c,target):
    d,s,l = c['design'],c['s'],c['label']
    rec,z,fail = sb.mc.jc.unpack(root,s,l,d,'ratio')
    require(c['archive']==rec['archive'] and len(fail)==c['failures'],'Frozen histories')
    def take(k):
        return np.concatenate([z[k][:,t:t+26] for t in sb.STARTS[d]])
    ids = [(t,p) for t in sb.STARTS[d] for p in range(len(z['q']))]
    q = take('q')[:,1:-1]
    flags = (~take('passed')).any(1)
    old = take('state')[:,1:-1,5]
    np.testing.assert_allclose(old,take('c')[:,:-2],atol=1.e-13,rtol=0.)
    g = np.stack([take('inv')[:,1:-1],.25*.75*take('c')[:,1:-1]/.99,
                  .25*.25*old/.99,np.ones_like(q)],axis=2)
    np.testing.assert_allclose(g[:,:,:3].sum(2),take('physical')[:,1:-1],atol=1.e-12,rtol=0.)
    r,lo,hi = bounds(q,g)
    hit = (lo<=target['upper'])&(hi>=target['lower'])
    a = dict(s=s,label=l,design=d,n=len(q),flagged=int(flags.sum()),overlap=int(hit.sum()),
             low=r.min(0).tolist(),high=r.max(0).tolist(),min=float(lo.min()),max=float(hi.max()))
    data = [dict(s=s,label=l,design=d,start=t,path=p,flagged=int(bad),overlap=int(ok),
                 **dict(zip(NAMES,row,strict=True))) for (t,p),bad,ok,row in zip(ids,flags,hit,r,strict=True)]
    return a,data


def validate(v):
    check_hashes(v,FILES)
    survey = sb.validate(read(sb.OUT))['observed']
    panel = sb.mc.rj.validate(read(sb.mc.rj.OUT))
    require(v['plan']==PLAN and v['names']==NAMES,'Design')
    ref = v['observed']
    for i,k in enumerate(['low','high']):
        np.testing.assert_allclose(np.array(survey[k])[:2,-1],ref['triples'][i][:2],atol=1.e-12,rtol=0.)
    np.testing.assert_allclose(np.array(survey['full'])[:2,-1],ref['full'][:2],atol=1.e-12,rtol=0.)
    require(ref['lower']==min(ref[k][0][2] for k in ['triples','single']) and
            ref['upper']==max(ref[k][1][2] for k in ['triples','single']) and
            0.<ref['lower']<=ref['full'][2]<=ref['upper'],'Observed ratio')
    for c,r in zip(v['cases'],panel['cases'],strict=True):
        require(all(c[k]==r[k] for k in ['s','label','design'])
                and c['n']==len(sb.STARTS[c['design']])*r['paths'] and 0<=c['overlap']<=c['n']
                and 0<=c['flagged']<=c['n'] and c['min']==min(c['low'])>0.
                and c['max']==max(c['high']),'Window bounds')
        if c['min']>ref['upper'] or c['max']<ref['lower']:
            require(c['overlap']==0,'Separated ranges')
    return v


def run(base,night,root,out):
    private_directory(out)
    target = reference(*sb.observed(base,night))
    cases,table = [],[]
    for r in sb.mc.rj.validate(read(sb.mc.rj.OUT))['cases']:
        a,data = compare(root,r,target)
        cases.append(a)
        table.extend(data)
    v = validate(dict(plan=PLAN,names=NAMES,sha256_lf=fingerprints(FILES),
                      observed=target,cases=cases))
    return finish(out,v,{'bounds.csv':table})


if __name__=='__main__':
    p = argparse.ArgumentParser()
    for k in ('base','night','root','out'):
        p.add_argument('--'+k,required=True,type=Path)
    p.add_argument('--publish',action='store_true')
    a = p.parse_args()
    v = run(a.base,a.night,a.root,a.out)
    if a.publish:
        write_json(OUT,v)
