"""Separate remaining work under maturing contracts from the rest of next output."""
import argparse
from pathlib import Path

import numpy as np

from . import plan_branch_read as br, ratio_joint as rj
from .record import (ROOT,VERIFY,check_hashes,fingerprints,finish,private_directory,read,
                     require,write_json)

DOC = ROOT/'references/lc_evidence_due_news_20261225.json'
OUT = VERIFY/'lc_evidence_due_news_20261225.json'
FILES = list(dict.fromkeys([*br.FILES,br.OUT,*rj.FILES,rj.OUT,DOC,Path(__file__).resolve()]))
PLAN = read(DOC)
PAIRS = ['expected_next','remaining_due','rest_next','today','planned']
NAMES = ['total','unmade_due_change','other_expected_change','innovation']


def ledger(z,old):
    # The portion already made survives with factor .99 and must not be manufactured twice.
    u = 3.*.99*(old['physical']-old['inv'])
    v = .75*(.75*z['c']+.25*old['c'])
    np.testing.assert_allclose(v,3.*.99*(z['physical']-z['inv']),atol=1.e-12,rtol=0.)
    forecast = z['planned']+z['expected_miss']
    require(min((z['q']-u).min(),(forecast-v).min(),u.min(),v.min())>0.,'Positive remainder')
    return u,v,forecast


def parts(z,old,actual=None):
    u,v,forecast = ledger(z,old)
    q = z['q']
    nxt = forecast if actual is None else actual
    g = (nxt-q)/q
    values = np.stack([g,(v-u)/q,((forecast-v)-(q-u))/q,(nxt-forecast)/q],axis=-1)
    np.testing.assert_allclose(g,values[...,1:].sum(-1),atol=1.e-13,rtol=0.)
    return values


def measure(z,old,w):
    def stock(a):
        return (1.-w)*a['inv']+w*a['physical']
    return stock(z)/stock(old)-1.


def scores(x,y,within=False):
    axis = 1 if within else None
    dx = x-x.mean(axis,keepdims=True)
    Y = y-y.mean(1 if within else (0,1),keepdims=True)
    d = x.std()*y[...,0].std()
    require(d>1.e-15,'Nonzero growth scale')
    values = (dx[...,None]*Y).mean((0,1))/d
    require(abs(values[0]-values[1:].sum())<1.e-11,'Growth decomposition')
    return values


def signals(z,old,eps):
    _,v,forecast = ledger(z,old)
    axes = np.stack([forecast,v,forecast-v,z['q'],z['planned']],axis=-1)
    order = {tuple(x):j for j,x in enumerate(eps)}
    info = {}
    for j,key in enumerate(br.pb.SHOCKS):
        lo = np.flatnonzero(eps[:,j]<0)
        flip = eps[lo].copy()
        flip[:,j] *= -1.
        hi = [order[tuple(a)] for a in flip]
        delta = (axes[:,hi]-axes[:,lo])/old['q'][...,None]
        np.testing.assert_allclose(delta[...,0],delta[...,1]+delta[...,2],atol=1.e-13,rtol=0.)
        require(delta.shape==(160,8,5),'All signs paired')
        info[key] = dict(mean=delta.mean((0,1)).tolist(),min=delta.min((0,1)).tolist(),
                         max=delta.max((0,1)).tolist(),up=(delta>PLAN['zero']).sum((0,1)).tolist(),
                         down=(delta< -PLAN['zero']).sum((0,1)).tolist())
    return info


def on_grid(root,source,case):
    audit,z,old,flags = br.load(root,source,case['s'],case['label'])
    require(audit==case['audit'] and len(flags)==case['failures'],'Grid identity')
    y = parts(z,old)
    report = []
    for w in PLAN['weights']:
        x = measure(z,old,w)
        overall,within = scores(x,y),scores(x,y,True)
        report.append(dict(weight=w,pooled=overall.tolist(),conditional=within.tolist(),
                           inherited=(overall-within).tolist()))
    return dict(flags=len(flags),breakdown=report,changes=signals(z,old,np.array(audit['order'])))


def on_history(root,case):
    s,l = case['s'],case['label']
    r,data,flags = rj.jc.unpack(root,s,l,'long','ratio')
    require(r['archive']==case['archive'] and len(flags)==case['failures'],'Long panel')
    t = np.arange(PLAN['t0'],PLAN['t1']+1)
    def sub(t):
        return {k:data[k][:,t] for k in ('q','inv','physical','c','planned','expected_miss')}
    z,old = sub(t),sub(t-1)
    u,v,_ = ledger(z,old)
    for a,i in [(u,t),(v,t+1)]:
        np.testing.assert_allclose(a,.75*(.75*data['c'][:,i-1]+.25*data['c'][:,i-2]),
                                   atol=1.e-12,rtol=0.)
        np.testing.assert_allclose(a,.75*data['state'][:,i,19],atol=1.e-12,rtol=0.)
    y = parts(z,old,data['q'][:,t+1])
    report,rows = [],[]
    for w in PLAN['weights']:
        x = measure(z,old,w)
        full = scores(x,y)
        delete = []
        for k in range(32):
            keep = np.arange(32)!=k
            a = scores(x[keep],y[keep])
            delete.append(a)
            rows.append(dict(s=s,label=l,weight=w,omit=k,**dict(zip(NAMES,a.tolist(),strict=True))))
        report.append(dict(weight=w,full=full.tolist(),low=np.min(delete,axis=0).tolist(),
                           high=np.max(delete,axis=0).tolist()))
    return dict(n=y[...,0].size,flags=len(flags),breakdown=report),rows


def validate(v):
    check_hashes(v,FILES)
    base = br.validate(read(br.OUT))
    panel = rj.validate(read(rj.OUT))
    require(v['plan']==PLAN and v['names']==NAMES and v['pairs']==PAIRS,'Protocol')
    for a,g,c in zip(v['cases'],base['groups'],panel['cases'][6:],strict=True):
        require((a['s'],a['label'])==(g['s'],g['label'])==(c['s'],c['label']) and
                a['grid']['flags']==g['failures'] and a['long']['flags']==c['failures'] and
                a['long']['n']==7008,'Coverage')
        for b,d,w in zip(a['grid']['breakdown'],a['long']['breakdown'],PLAN['weights'],strict=True):
            require(w==b['weight']==d['weight'],'Exposure')
            np.testing.assert_allclose(np.add(b['conditional'],b['inherited']),b['pooled'],rtol=0.,atol=1.e-12)
            for y in [b['pooled'],b['conditional'],b['inherited'],d['full']]:
                require(abs(y[0]-sum(y[1:]))<1.e-11,'Additivity')
        for y in a['grid']['changes'].values():
            require(abs(y['mean'][0]-sum(y['mean'][1:3]))<1.e-12 and
                    all(0<=u<=1280-d<=1280 for u,d in zip(y['up'],y['down'],strict=True)),'Paired signals')
    return v


def run(root,source,out):
    private_directory(out)
    base = br.validate(read(br.OUT))
    panel = rj.validate(read(rj.OUT))
    cases,rows = [],[]
    for g,c in zip(base['groups'],panel['cases'][6:],strict=True):
        grid = on_grid(root,source,g)
        long,omissions = on_history(root,c)
        cases.append(dict(s=g['s'],label=g['label'],grid=grid,long=long))
        rows.extend(omissions)
        print(g['s'],g['label'],grid['breakdown'][0]['pooled'],long['breakdown'][0]['full'])
    v = validate(dict(plan=PLAN,sha256_lf=fingerprints(FILES),cases=cases,names=NAMES,pairs=PAIRS))
    return finish(out,v,{'omit.csv':rows})


if __name__=='__main__':
    p = argparse.ArgumentParser()
    for k in ('root','source','out'):
        p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--publish',action='store_true')
    a = p.parse_args()
    v = run(a.root,a.source,a.out)
    if a.publish:
        write_json(OUT,v)
