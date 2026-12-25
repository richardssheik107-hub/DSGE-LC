"""Can any fixed-fleet simulation match measured growth even if the survey capacity is given?"""
import argparse
from pathlib import Path

import numpy as np

from . import sc_market as sm
from .record import VERIFY,check_hashes,fingerprints,finish,private_directory,read,require,write_json

t = sm.t
OUT = VERIFY/'lc_evidence_sc_limits_20261225.json'
FILES = [*sm.FILES,sm.OUT,Path(__file__).resolve()]
PLAN = dict(start='2024-05',early=[3,13],late=[15,25],order=['primary','sc'],width='_wide',
            quantities=['production','fleet','per_fleet','hours_per_fleet','per_hour','mix'],
            scope='Matching months in 288 and 295 on 26-level windows of 265. The survey capacity growth '
                  'interval is imposed only as a generous accounting diagnostic; no model path is replaced. '
                  'Production capability in the simulated branch is proportional to common effective K, '
                  'with fixed technology shares. Distinguish mix from the common capacity factor.')


def ratio(x):
    a,b = map(lambda k:x[:,slice(*PLAN[k])].sum(1),('early','late'))
    require(np.all(a>0.) and np.all(b>0.),'Positive levels')
    return b/a


def measures(q,sc,capacity,hours,total):
    y,k,a,p = map(ratio,(q,capacity,hours,total))
    z = np.stack([y,k,y/k,a/k,y/a,y/p],axis=1)
    np.testing.assert_allclose(z[:,1]*z[:,3]*z[:,4],y,atol=1.e-12,rtol=0.)
    if sc:
        require((q<total).all(),'Strictly positive other routes')
    return z


def windows(m,z,d):
    route,K,gap = t.recover(m,z)
    def pack(x):
        return np.concatenate([x[:,j:j+26] for j in t.mc.PLAN['starts'][d]])
    a = pack(z['state'][:,1:,20:23])
    q = pack(z['q'])
    stock = pack(z['passed']).all(1)
    k = pack(K)
    p = measures(q,False,k,a@m.shares,q)
    sc = measures(pack(route[:,:,0]),True,k,a[:,:,0]*m.shares[0],q)
    return [p,sc],~stock,gap


def observed():
    c = t.growth.validate(read(t.growth.OUT))
    return {row['route']:row['growth'] for row in c['cases']
            if row['sensitivity']==PLAN['width'] and row['span']=='all'}


def bounds(x,y,bad):
    a,b = y['capacity'][::2]
    lower,upper = y['use'][::2]
    capmax = float(b*x[:,2].max())
    return dict(n=len(x),flagged=int(bad.sum()),minimum=x.min(0).tolist(),maximum=x.max(0).tolist(),
                median=np.median(x,0).tolist(),capacity_hits=int(((x[:,1]>=a)&(x[:,1]<=b)).sum()),
                load_hits=int(((x[:,2]>=lower)&(x[:,2]<=upper)).sum()),
                generous=capmax,missing=float(y['q']/capmax-1.))


def summarize(rows):
    d = {}
    for k in PLAN['order']:
        tab = [r for r in rows if r['route']==k]
        entry = {j:sum(r[j] for r in tab) for j in ['n','flagged','capacity_hits','load_hits']}
        best = max(tab,key=lambda r:r['generous'])
        entry.update(best=[best['group'],best['label']],generous=best['generous'],missing=best['missing'],
                     maximum=np.max([r['maximum'] for r in tab],axis=0).tolist())
        d[k] = entry
    return d


def validate(v):
    check_hashes(v,FILES)
    y = observed()
    exp = [(g,l,k) for g,l in sm.CONFIG for k in PLAN['order']]
    require(v['plan']==PLAN and v['observed']==y and
            [(c['group'],c['label'],c['route']) for c in v['cases']]==exp,'Every technology')
    for r in v['cases']:
        q = y[r['route']]
        a,x,b = [np.array(r[k]) for k in ('minimum','median','maximum')]
        require(r['n']==352 and r['accounting_error']<1.e-12 and (0<a).all() and (a<=x).all()
                and (x<=b).all() and all(0<=r[k]<=352 for k in ('flagged','capacity_hits','load_hits')),'All paths')
        np.testing.assert_allclose([r['generous'],(1.+r['missing'])*r['generous']],
                                   [q['capacity'][2]*b[2],q['q']],rtol=0.,atol=1.e-12)
        if b[2]<q['use'][0]:
            require(r['missing']>0 and r['load_hits']==0,'Separated bounds')
    require(v['all']==summarize(v['cases']),'Envelope')
    return v


def run(night,folder,supply,market,out):
    private_directory(out)
    evidence = sm.validate(read(sm.OUT))
    y = observed()
    cases,detail = [],[]
    for group,l in sm.CONFIG:
        meta,_ = sm.verify(market,group,l)
        require(all(r['source']==meta['sha'] for r in evidence['results']
                    if r['group']==group and r['label']==l),'Same tapes')
        blocks = []
        for d in sm.PLAN['designs']:
            h,z,m = t.frozen(night/'交互A',folder,supply,group,l,d)
            require(h['archive']==meta['inputs'][d]['archive'],'Same controls')
            blocks.append(windows(m,z,d))
        for i,k in enumerate(PLAN['order']):
            x = np.vstack([u[i] for u,b,g in blocks])
            flags = np.concatenate([b for u,b,g in blocks])
            tag = dict(group=group,label=l,route=k)
            cases.append(dict(**tag,accounting_error=max(g for u,b,g in blocks),**bounds(x,y[k],flags)))
            for j,v in enumerate(x):
                detail.append(dict(**tag,index=j,flagged=bool(flags[j]),
                                   **dict(zip(PLAN['quantities'],v,strict=True))))
    return finish(out,validate(dict(plan=PLAN,sha256_lf=fingerprints(FILES),observed=y,cases=cases,
                                   all=summarize(cases))),{'scales.csv':detail})


if __name__=='__main__':
    p = argparse.ArgumentParser()
    for k in ('night','folder','supply','market','out'):
        p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--publish',action='store_true')
    a = p.parse_args()
    v = run(a.night,a.folder,a.supply,a.market,a.out)
    if a.publish:
        write_json(OUT,v)
