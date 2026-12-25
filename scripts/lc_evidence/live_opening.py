"""Conditional opening inventories based on the archived, pre-comparison smelter survey."""
import argparse
from pathlib import Path
from types import MethodType
import numpy as np

from . import live_cover as empirical, live_gates as gate
from .record import (ROOT,VERIFY,require,read,check_hashes,write_json,digest,fingerprints,
                     private_directory)

DOC = ROOT/'references/lc_evidence_live_opening_20261225.json'
P = read(DOC)
FILES = list(dict.fromkeys([*empirical.FILES,empirical.OUT,*gate.files(375),*gate.files(380),
            gate.report(375),gate.report(380),DOC,Path(__file__).resolve()]))
T = P['tolerance']


def covers(study):
    levels,_ = empirical.monthly(study)
    prior = [a for a in levels if a['stage']=='pre']
    require([a['month'] for a in prior]==empirical.PRE and prior[-1]['label']=='2024-04-25',
            'Final pre-window survey')
    out = {}
    for base in ('total','primary'):
        a = [v['smelter_t']/v[base+'_t'] for v in prior]
        out['april_'+base],out['median_'+base] = float(a[-1]),float(np.median(a))
    require(list(sorted(out,key=out.get))==P['cases'],'Ordered continuation waypoints')
    return {k:out[k] for k in P['cases']}


def state(t,v):
    # The center attribute is the unchanged terminal target; start() must
    # never use the new stock as a steady state.
    s = t.center.copy()
    s[18] = t.opening*t.m.c0.q-t.protected
    require(s[18]>0,'Gross cover cannot be below the inherited protected orders')
    x = [s[None]]
    for u in v[:-1]:
        x.append(t.move(x[-1],t.allocation(x[-1],u)).reshape(-1,t.ns))
    return x


def build(study,version,mode,term,d):
    l = study/'实据校核_20261225'
    args = study/'真实校准_20261225',l/('双标尺'+version),5 if version=='A' else 4,6,term
    if mode=='free':
        part = 375
        t = gate.floor.Floor(*args)
        src = l/'库存底线A'/'c006'/term/('d'+str(d))/'direct'
    else:
        part = 380
        t = gate.quota.Quota(*args,l/('仓量'+version),'near')
        src = l/'限仓树A'/'c006'/'near'/term/('d'+str(d))
    base = read(src/'audit.json')
    record = gate.validate(read(gate.report(part)))
    require(base['passed'] and base['policy']==t.artifact and
            any(a.get('artifact')==base['artifact'] and a['archive']==digest(src/'audit.json')
                and a['passed'] for a in record['rows']) and
            (t.lam==1. and (mode=='free' or t.position_source==base['position'])) and
            base['artifact']==digest(src/'solution.npz'),'Existing solution required')
    t.mode,t.origin = mode,base['artifact']
    m = t.m
    z = t.allocation(t.center[None],t.start(t.center[None]))
    t.protected = float(m.e*m.c0.commitment/m.p.inventory_survival)
    require(abs(z['physical'][0]-z['inv'][0]-t.protected)<1.e-13,'Prepaid and pledged')
    t.anchor = t.opening = (t.center[18]+t.protected)/m.c0.q
    t.state = MethodType(state,t)
    with np.load(src/'solution.npz',allow_pickle=False) as a:
        v = [a[f'v{j}'] for j in range(d+1)]
        for j,u in enumerate(t.state(v)):
            np.testing.assert_allclose(u,a[f'x{j}'],atol=1.e-11,rtol=0)
    return t,v


def diagnose(t,x,v):
    d = len(v)-1
    cap = gate.co.root.levels(t,x,v)
    errors = t.errors(x,v)
    near = t.mode=='near'
    risk = gate.quota.check(t,x,v) if near else []
    layers = []
    for j,u in enumerate(v):
        active,zeros,conflicts = 0,0,0
        price,ledger,complement,rush,settlement = [0.]*5
        minimum,stock,gap = [np.inf]*3
        initial = None
        averages = np.zeros(9)
        step = 128 if j<d else 1024
        for k in range(0,len(u),step):
            sl = slice(k,k+step)
            s,c = x[j][sl],u[sl]
            z = t.allocation(s,c)
            rec = gate.co.audit.detail(t,s,z)
            margins = dict(rec['margins'])
            indicator = margins.pop('urgency')
            I = margins.pop('inv')
            floor = np.minimum.reduce(list(margins.values()))
            g = gate.floor.opportunity(t,x,v,j,k,len(s),z)
            y = z['hurry']
            stock_kkt = np.maximum(abs(I*g),abs(np.minimum(I,g)))
            rush_kkt = np.maximum.reduce([abs(np.minimum(y,y-indicator)),abs(y*(y-indicator)),
                                          abs(z['U']-t.m.u*y)])
            bad = ((floor<=0)|(stock_kkt>T['raw'])|(rush_kkt>T['raw'])|(rec['acc']>T['raw'])|
                   (rec['settle']>T['settlement']))
            if bad.any() and initial is None:
                i = int(np.flatnonzero(bad)[0])
                initial = dict(row=k+i,margins={h:float(b[i]) for h,b in margins.items() if b[i]<=0},
                               stock=float(stock_kkt[i]),rush=float(rush_kkt[i]),ledger=float(rec['acc'][i]))
            minimum = min(minimum,float(floor.min()))
            stock = min(stock,float(I.min()))
            gap = min(gap,float(g.min()))
            active += int((indicator<=0).sum())
            zeros += int((abs(I)<=T['raw']).sum())
            conflicts += int(bad.sum())
            complement = max(complement,float(stock_kkt.max()))
            rush = max(rush,float(rush_kkt.max()))
            ledger = max(ledger,float(rec['acc'].max()))
            settlement = max(settlement,float(rec['settle'].max()))
            variables = [z[a] for a in ['q','inv','physical','spot','forward','c','j','hurry']]
            averages += np.column_stack([*variables,abs(z['h']).max(1)]).sum(0)/len(u)
            if j<d:
                y1 = v[j+1][8*k:8*(k+len(s))]
                e,collateral = gate.priced(t,s,c,y1,380 if near else 375)
                price = max(price,e)
                minimum = min(minimum,collateral)
        require(np.isfinite(averages).all(),'Finite response')
        layers.append(dict(no_expedite=active,zero=zeros,conflicts=conflicts,full=price,budget=ledger,
                      complementary=complement,rush=rush,settlement=settlement,floor=minimum,
                      low_stock=stock,low_dual=gap,first=initial,n=len(u),mean=averages.tolist()))
    numeric = max(errors['limit'],max(b['gap'] for b in cap),
                  max(max(r['full'],r['complementary'],r['rush']) for r in layers))<=T['raw']
    valid = (not any(b['conflicts'] or b['floor']<=0 for b in layers)
             and all(a['kkt']<=T['raw'] and a['clearing']<=T['settlement'] and
                     a['transition']<=1.e-11 and a['collateral']>0 for a in risk))
    return dict(levels=layers,limits=risk,cap=cap,errors=errors,numeric=bool(numeric),
                feasible=bool(valid),passed=bool(numeric and valid),expanded=16*(8**d-1)//7)


def attempt(t,folder,d,seed,tag):
    private_directory(folder)
    r = dict(mode=t.mode,term=t.closure,opening=t.opening,origin=t.origin,reference=t.anchor,depth=d,
             tag=tag,source=t.artifact,sha256_lf=fingerprints(FILES),passed=False)
    v = None
    try:
        with np.errstate(all='raise',under='ignore'):
            x,v = t.correct(d,seed)
            trial = diagnose(t,x,v)
        f = folder/'solution.npz'
        with f.open('xb') as handle:
            np.savez_compressed(handle,**{k+str(j):a for k,u in [('x',x),('v',v)] for j,a in enumerate(u)})
        r.update(artifact=digest(f),**trial)
    except (ValueError,RuntimeWarning,ArithmeticError,AssertionError,np.linalg.LinAlgError) as e:
        r.update(error=type(e).__name__,detail=str(e)[:220])
    r.update(trace=t.trace)
    write_json(folder/'audit.json',r)
    print('Opening',t.mode,t.closure,d,tag,t.opening,r['passed'],r.get('errors',{}).get('limit'),
          r.get('detail','')[:140],flush=True)
    return r,v


def advance(study,mode,term,d,out):
    marks = covers(study)
    t,v = build(study,'A',mode,term,d)
    previous = None
    low = t.anchor
    h,high,minimum = P['increments']
    index = 0
    for name,target in marks.items():
        while low<target:
            trial = t.opening = min(low+h,target)
            predictor = v if previous is None else [a+(trial-low)/(low-last)*(a-b)
                     for a,b in zip(v,previous,strict=True)]
            tag = name if trial==target else 'intermediate'
            rec,y = attempt(t,out/f'r{index:03}',d,predictor,tag)
            index += 1
            if not rec['passed']:
                h = (trial-low)*.5
                if h<minimum:
                    return
            else:
                previous,v,last,low = v,y,low,trial
                h = min(high,h*(2 if len(rec['trace'])<=7 else 1))


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--study',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--mode',choices=P['modes'],required=True)
    p.add_argument('--term',choices=P['terms'],required=True)
    p.add_argument('--depth',type=int,choices=P['horizons'],default=3)
    a = p.parse_args()
    advance(a.study,a.mode,a.term,a.depth,a.out/a.mode/a.term/f'd{a.depth}')
