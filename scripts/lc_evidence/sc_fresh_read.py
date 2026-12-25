"""Audit the independent 360 month tapes, retaining late failures in every statistic."""
import argparse
from collections import Counter
from pathlib import Path
from types import FunctionType, SimpleNamespace

import numpy as np

from . import sc_fresh as fresh, sc_solution as sol, sc_limits as scale
from .record import VERIFY,check_hashes,fingerprints,finish,private_directory,read,require,write_json

sm = scale.sm
sr = sol.sr
OUT = VERIFY/'lc_evidence_sc_fresh_read_20261225.json'
PLAN = fresh.PLAN
FILES = list(dict.fromkeys([*fresh.FILES,*sol.FILES,sol.OUT,sr.OUT,*scale.FILES,scale.OUT,
                           Path(__file__).resolve()]))
SEGMENTS = [('original',0,240),('extension',240,360)]


def original(label):
    if label=='separate':
        v = sr.validate(read(sr.OUT))
        m = fresh.rule.ss.ja.Joint(dict(s=4,label=label))
        group = 'expanded'
    else:
        v = sol.validate(read(sol.OUT))
        m = fresh.rule.ss.Supply(fresh.rule.ss.spec(label))
        group = 'supply'
    h = next(c for c in v['paths'] if c['label']==label and c['design']=='long')
    return h,m,group


def numerical(z):
    tab = []
    for i,j in PLAN['periods']:
        passed = z['passed'][:,i:j]
        tab.append(dict(start=i,stop=j,complete=int(passed.all(1).sum()),
                        cumulative=int(z['passed'][:,:j].all(1).sum()),failures=int((~passed).sum()),
                        peak=float(z['peak'][:,i:j].max()),floor=float(z['floor'][:,i:j].min()),
                        settlement=float(z['settlement'][:,i:j].max())))
    return tab


def samples(z,m,starts):
    # Give existing readers isolated start lists, never mutate the original plan.
    mc = SimpleNamespace(PLAN={'starts':{'extended':starts}})
    t = SimpleNamespace(mc=mc,recover=sm.t.recover)
    f = sm.t.model_windows
    g = scale.windows
    x,bad,err = FunctionType(f.__code__,dict(f.__globals__,mc=mc))(z,m,'extended')
    y,flags,gap = FunctionType(g.__code__,dict(g.__globals__,t=t))(m,z,'extended')
    require(max(err,gap)<1.e-12 and np.all(flags>=bad),'Reconstruction')
    return x,bad,y,flags


def compare(grid,x,bad):
    ok = (x>=grid.min((0,1)))&(x<=grid.max((0,1)))
    ix = np.flatnonzero(ok[:,:4].all(1))
    hull = [i for i in ix if sm.t.mo.support(grid[:,:,:4],x[i,:4])['distance']<=sm.t.mo.EPS]
    return dict(n=len(x),bad=int(bad.sum()),box=len(ix),hull=len(hull),bad_hull=int(bad[hull].sum()),
                singles=ok.sum(0).tolist(),volume=int(ok[:,7:].all(1).sum()),median=np.median(x,0).tolist())


def run(root,market,out):
    private_directory(out)
    evidence = sm.validate(read(sm.OUT))
    growth = scale.validate(read(scale.OUT))['observed']
    results,series,failures = [],[],[]
    for label in PLAN['cases']:
        src,m,group = original(label)
        h,z,errors = fresh.unpack(root,label)
        require(all(h[k]==src[k] for k in ('policy','correction','training')),'Policy changed')
        h['balance'] = sr.inputs(m,z)
        h['blocks'] = numerical(z)
        h['reasons'] = dict(Counter(r['binding'] for r in errors))
        failures.extend(errors)
        meta,file = sm.verify(market,group,label)
        require(all(v['source']==meta['sha'] for v in evidence['results']
                    if (v['group'],v['label'])==(group,label)),'Same measurements')
        h['data'] = []
        for part,a,b in SEGMENTS:
            starts = [j for j in PLAN['starts'] if a<=j and j+26<=b]
            x,bad,y,flags = samples(z,m,starts)
            measures = {}
            with np.load(file,allow_pickle=False) as g:
                for k in evidence['targets']:
                    u,v = k.split('_')
                    measures[k] = compare(g[k],x[u,v,.5],bad)
            fleet = {k:scale.bounds(y[j],growth[k],flags) for j,k in enumerate(scale.PLAN['order'])}
            h['data'].append(dict(part=part,market=measures,fleet=fleet))
            for i in range(len(bad)):
                tag = dict(case=label,part=part,path=i%32,start=starts[i//32],failed22=bad[i],failed26=flags[i])
                for j,k in enumerate(scale.PLAN['order']):
                    values = dict(zip(sm.COLS,x[k,'monthly',.5][i],strict=True))
                    series.append(dict(**tag,route=k,growth=y[j][i,0],utilization=y[j][i,2],**values))
        print(label,h['peak'],h['failures'],h['first'],flush=True)
        results.append(h)
    files = {'windows.csv':series}
    if failures:
        files['failures.csv'] = failures
    return finish(out,validate(dict(sha256_lf=fingerprints(FILES),plan=PLAN,cases=results)),files)


def validate(v):
    check_hashes(v,FILES)
    require(v['plan']==PLAN and [r['label'] for r in v['cases']]==PLAN['cases'],'Case list')
    obs = scale.observed()
    for h in v['cases']:
        ref,_,_ = original(h['label'])
        require(all(ref[k]==h[k] for k in ('policy','correction','training')) and h['balance']<1.e-12
                and h['points']==11520 and h['paths']==32 and h['design']=='extended','Held fixed')
        blocks = h['blocks']
        require([[r['start'],r['stop']] for r in blocks]==PLAN['periods']
                and h['failures']==sum(h['reasons'].values())==sum(r['failures'] for r in blocks)
                and h['complete']==blocks[-1]['cumulative'] and h['peak']==max(r['peak'] for r in blocks)
                and h['floor']==min(r['floor'] for r in blocks) and h['settlement']==max(r['settlement'] for r in blocks)
                and ((h['first'] is None)==(h['failures']==0)),'Ranges')
        sr.limits(h,'failures')
        cumulative = 32
        for r in blocks:
            sr.limits(r,'failures')
            require(0<=r['cumulative']<=min(r['complete'],cumulative)<=32 and
                    32-r['complete']<=r['failures']<=120*(32-r['complete']),'All paths')
            cumulative = r['cumulative']
        for item,(p,a,b),n in zip(h['data'],SEGMENTS,[256,128],strict=True):
            require(item['part']==p and len(item['market'])==6 and list(item['fleet'])==scale.PLAN['order'],'Views')
            for r in item['market'].values():
                require(0<=r['bad_hull']<=r['hull']<=r['box']<=min(r['singles'][:4])<=r['n']==n
                        and r['bad_hull']<=r['bad']<=n and 0<=r['volume']<=min(r['singles'][7:]),'Support')
            for k,r in item['fleet'].items():
                require(r['n']==n and 0<=r['flagged']<=n,'No omitted scale windows')
                np.testing.assert_allclose([r['generous'],r['generous']*(1+r['missing'])],
                                           [obs[k]['capacity'][2]*r['maximum'][2],obs[k]['q']],rtol=0.,atol=1.e-12)
    return v


if __name__=='__main__':
    p = argparse.ArgumentParser()
    for k in ('root','market','out'):
        p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--publish',action='store_true')
    a = p.parse_args()
    v = run(a.root,a.market,a.out)
    if a.publish:
        write_json(OUT,v)
