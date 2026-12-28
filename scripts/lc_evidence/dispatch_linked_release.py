"""#712. Compare two months on the same paths after a single booking decision."""
import argparse
from pathlib import Path
import numpy as np
from . import (dispatch_sequence_release as seq, dispatch_booking_release as choice,
               dispatch_appointment_release as fixed, dispatch_linked_rows as rows,
               dispatch_linked_balance as balance)
from .record import ROOT, require, read, fingerprints, write_json

REG=ROOT/'references/lc_evidence_dispatch_linked_20261228.json'
PUBLIC=ROOT/'docs/validation/lc_evidence_dispatch_linked_20261228.json'
FILES=list(dict.fromkeys([*seq.FILES,seq.PUBLIC,*fixed.FILES,fixed.PUBLIC,choice.PUBLIC,
                          *rows.FILES,*balance.FILES,REG,Path(__file__).resolve()]))
CASES={'choice':(choice,703),'fixed':(fixed,705)}
CONTRASTS=(('choice','D'),('fixed','D'),('choice','fixed'))
FIELDS=('q','orders','plan','execution','picked','recent','older','flex','gate','change')
EPS=1.e-10


def signature():
    return choice.hash_object(fingerprints(FILES))


def parent(mod,num):
    prior=read(mod.PUBLIC)
    require(prior['source']==choice.signature(mod.FILES) and prior['id']==num and
            prior['summary']['passed']==prior['summary']['attempts']==176 and
            prior['summary']['edges']==176*18720 and not prior['summary']['failed'],
            'Full signed coverage required')
    return prior['summary']


def paths(base,root):
    archives={}
    for arm,(module,num) in CASES.items():
        panel=choice.review(base,root,num)
        require(choice.summarize(panel)==parent(module,num),'Replay all signed summary rows')
        archives[arm]=panel
    solve=choice.solve
    stream=solve.inputs.stream(base,root,'B',0,1)
    take=seq.pairs()
    for i,day in enumerate(seq.DAYS):
        data={k:[] for k in ('D',*CASES)}
        for k in range(8):
            d,index,j,t,(x,v),seal,ratio,key=next(stream)
            require((d,index)==(day,k),'Original chronological D opening')
            for arm,panel in archives.items():
                folder,h,item=panel[d,k]
                require(h['original']==seal and h['id']==CASES[arm][1] and item['passed'],
                        'Same complete original branch')
            if i not in take:
                continue
            with solve.model.installed(t,'both'):
                data['D'].append(seq.rows.extract(t,x,v,j))
                for arm,panel in archives.items():
                    folder,_,item=panel[d,k]
                    X,V=solve.archive.load(folder,item['sha'],j)
                    if arm=='fixed':
                        rows.same(X[j][:,27]-t.m.c0.flexible)
                    data[arm].append(rows.extract(t,X,V,j))
        if i in take:
            yield i,{a:{f:np.concatenate([z[f] for z in sub]) for f in rows.FIELDS}
                     for a,sub in data.items()}
    require(next(stream,None) is None,'Complete roster')


def pool(items):
    result={}
    for name in FIELDS:
        values=[z[name] for z in items]
        v={k:float(np.mean([row[k] for row in values])) for k in values[0]}
        denom=v['abs0']+v['abs1']
        v['cancel']=None if denom<=EPS else 1.-v['abs_sum']/denom
        result[name]=v
    return result


def score(all_pairs,actual,progress=False):
    panels={a:dict(paths=0,events={},checks=[]) for a in ('D',*CASES)}
    paired={a+'-'+b:[] for a,b in CONTRASTS}
    for i,trees in all_pairs:
        y={k:v[i:i+2] for k,v in actual.items()}
        day=seq.DAYS[i]
        for a,out in panels.items():
            z=trees[a]
            n=len(z['spot'])
            require(n==(4096 if day=='2026-03' else 512),'Pair address count')
            out['paths']+=n
            values=seq.score(z,y)
            out['checks'].append(values)
            if day in seq.EVENTS:
                out['events'][day]=values
            if day==seq.EVENTS[0]:
                out['august']=seq.event(z,y['days'])
                out['flow']=seq.flow(z,y['days'])
        for a,b in CONTRASTS:
            stats=balance.compare(trees[a],trees[b],trees['D'])
            for k,name in (('spot','spot'),('basis','basis')):
                delta=trees[a][k]-trees[b][k]
                stats[name]=dict(mean0=float(delta[:,0].mean()),mean1=float(delta[:,1].mean()),
                                 abs0=float(abs(delta[:,0]).mean()),abs1=float(abs(delta[:,1]).mean()))
            paired[a+'-'+b].append(stats)
        if progress:
            print('paired comparisons',len(panels['D']['checks']),flush=True)
    for out in panels.values():
        checks=out.pop('checks')
        require(len(checks)==20,'All natural pairs')
        out['support']={k:sum(v[k]>0. for v in checks) for k in seq.TESTS}
        out['mass']={k:float(np.mean([v[k] for v in checks])) for k in seq.TESTS}
    changes={}
    for name,items in paired.items():
        changes[name]=pool(items)
        for key in ('spot','basis'):
            changes[name][key]={k:float(np.mean([d[key][k] for d in items])) for k in items[0][key]}
    return panels,changes


def project(base,root):
    stamp=signature()
    panels,changes=score(paths(base,root),seq.obs.targets(base,root),True)
    data=dict(id=712,source=stamp,panels=panels,changes=changes)
    verify(data)
    return data


def accounts(v):
    require(set(v)==set((*FIELDS,'spot','basis')),'One matched comparison per quantity')
    for k,d in v.items():
        require(all(np.isfinite(x) for x in d.values() if x is not None) and
                all(abs(d['mean'+i])<=d['abs'+i]+EPS for i in '01'),'Finite raw differences')
        if k in FIELDS:
            s=d['abs0']+d['abs1']
            require(0.<=d['reverse']<=1. and abs(d['abs0']-d['abs1'])-EPS<=d['abs_sum']<=s+EPS and
                    ((s<=EPS and d['cancel'] is None) or (s>EPS and
                    abs(d['cancel']-(1.-d['abs_sum']/s))<EPS)),'Cancellation after equal-window averaging')
    for t in ('mean0','mean1'):
        for a,b,c in [('q','plan','execution'),('gate','picked','flex'),('picked','recent','older')]:
            require(abs(v[a][t]-v[b][t]-v[c][t])<=EPS,'Two-month accounting')
    require(abs(v['recent']['mean1']-(1.-.25-.09375)*v['orders']['mean0'])<=EPS,
            'Carry the first contract to the second pickup in common units')


def verify(data):
    reg=read(REG)
    old=read(seq.PUBLIC)
    require(data['source']==signature() and reg['id']==data['id']==712 and old['source']==seq.signature()
            and data['panels']['D']==old['panels']['D'] and set(data['panels'])=={'D',*CASES}
            and reg['distance']==seq.GAP and reg['direction']==EPS==seq.EPS and reg['tolerance']==choice.TOL
            and set(data['changes'])=={a+'-'+b for a,b in CONTRASTS},'Registration and original D')
    for arm,(module,num) in CASES.items():
        parent(module,num)
        item=data['panels'][arm]
        require(item['paths']==13824 and set(item['events'])==set(seq.EVENTS),'Preselected event windows')
        for key in seq.TESTS:
            n=item['support'][key]
            require(type(n) is int and 0<=n<=20 and
                    n/(20*4096.)<=item['mass'][key]<=n/20.+EPS,'Equal months and coverage')
        for z in [item['mass'],item['support'],*item['events'].values()]:
            require(set(z)==set(seq.TESTS) and min(z.values())>=0. and
                    z['close']<=z['both']<=min(z['pq'],z['first'],z['second']) and
                    z['line_market']<=min(z['routes'],z['both'],z['split_price']) and
                    z['route_close']<=z['routes']<=z['split'] and z['split_price']<=z['split'],
                    'Joint hits require one history')
        a=item['august']
        require(set(a)==set(seq.LADDER) and 1.>=a['price']>=a['spodumene']>=a['split']>=a['production']
                >=a['draw']>=a['reversal']>=a['daily']>=0. and
                min(a['own_growth'],a['toll_growth'])>=0. and max(a['own_growth'],a['toll_growth'])<=a['split']
                and (item['flow'] is None)==(a['split']==0.),'August route event')
    c=data['changes']
    for values in c.values():
        accounts(values)
    for field in c['choice-D']:
        for t in ('mean0','mean1'):
            require(abs(c['choice-D'][field][t]-c['fixed-D'][field][t]-c['choice-fixed'][field][t])<=EPS,
                    'Common path and D normalization across all three comparisons')
    return choice.hash_object(data)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--base',type=Path)
    p.add_argument('--private',type=Path)
    p.add_argument('--publish',action='store_true')
    args=p.parse_args()
    require(bool(args.base)==bool(args.private),'Both private sources')
    data=project(args.base,args.private) if args.private else None
    if args.publish:
        require(data is not None,'Private review before publication')
        if not PUBLIC.exists():
            write_json(PUBLIC,data)
    result=read(PUBLIC)
    if data is not None:
        require(result==data,'Same joint replay')
    print('Reconciled private inputs' if data else 'Portable checks',verify(result))
