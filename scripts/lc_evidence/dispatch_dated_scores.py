"""#700. One change in production-rate costs, identical signed market clocks."""
import argparse
from pathlib import Path
import numpy as np
from . import live_tree as _factory
from . import (dispatch_dated_market as rows, dispatch_dated_release as previous,
               dispatch_contingent_scores as comparison)
from .record import ROOT, read, write_json, require, fingerprints

REG=ROOT/'references/lc_evidence_dispatch_dated_market_20261228.json'
PUBLIC=ROOT/'docs/validation/lc_evidence_dispatch_dated_market_20261228.json'
FILES=list(dict.fromkeys([*previous.FILES,previous.PUBLIC,*rows.FILES,*comparison.FILES,REG,
                         Path(__file__).resolve()]))
s=previous.solve
q=previous.calendar
same=q.old.same
ARMS=('D','dated')


def signature():
    return q.old.m.advance.hash_object(fingerprints(FILES))


def sets():
    ratios=np.array([s.inputs._ratio(d) for d in previous.DAYS])
    first=np.array([int(d[5:])<=3 for d in previous.DAYS])
    return dict(all=np.ones(22,bool),q1=first,rest=~first,shorter=ratios<1.,equal=ratios==1.,longer=ratios>1.)


def gather(base,root):
    trial=previous.review(base,root)
    require(previous.summarize(trial)==read(previous.PUBLIC)['summary'],'All reviewed trees')
    seq=s.inputs.stream(base,root,'B',0,1)
    values={a:[] for a in ARMS}
    for date in previous.DAYS:
        d,y=[],[]
        for k in range(8):
            day,ix,j,t,(x,v),seal,r,key=next(seq)
            folder,h,item=trial[day,ix]
            require((day,ix)==(date,k) and seal==h['original'] and item['passed'],'Same dated control source')
            X,V=s.archive.load(folder,item['sha'])
            with s.audit.model.installed(t,'both'):
                d.append(rows.extract(t,x,v,j))
                y.append(rows.extract(t,X,V,j,s.audit.cost.schedule(r)))
            if r==1.:
                same(d[-1],y[-1])
        values['D'].append(np.concatenate(d))
        values['dated'].append(np.concatenate(y))
    require(next(seq,None) is None,'All pairs')
    return values


def response(d,y):
    require(d.shape==y.shape and d.shape[1]==len(rows.FIELDS)==16 and (d[:,7]>0.).all(),
            'Aligned original and calendar branches')
    scale=d[:,7,None]
    delta=(y-d)
    delta[:,6:]/=scale
    w=dict(zip(rows.FIELDS,delta.mean(0).tolist(),strict=True))
    w.update(own=w['q']-w['toll'],change=w['physical']-w['prev_physical'],
             execution=w['output']-w['plan'])
    return w


def project(base,root):
    stamp=signature()
    prior=read(previous.PUBLIC)
    previous.verify(prior)
    require(prior['summary']['passed']==176,'No conditional scores after failed attempts')
    truth,market,accounts=q.old.m.inputs(base,root)
    data=gather(base,root)
    means={k:np.stack([r.mean(0) for r in v]) for k,v in data.items()}
    same(means['D'][:,:4],market['D'])
    same(means['D'][:,4:6],accounts['D'][:,[4,0]])
    stats={k:comparison.score(truth,[r[:,:4] for r in a]) for k,a in data.items()}
    shifts=[response(a,b) for a,b in zip(data['D'],data['dated'],strict=True)]
    panels={}
    for label,mask in sets().items():
        rows_by_arm={}
        for arm,y in means.items():
            z=y[mask][:,[0,1,5,4]]
            rows_by_arm[arm]=q.describe(z,np.zeros(len(z)))
        changes={k:float(np.mean([r[k] for r,use in zip(shifts,mask,strict=True) if use]))
                 for k in shifts[0]}
        panels[label]=dict(n=int(mask.sum()),results=rows_by_arm,effect=changes)
    body=dict(id=700,source=stamp,market=stats,panels=panels)
    verify(body)
    return body


def verify(body):
    old=read(previous.PUBLIC)
    previous.verify(old)
    require(body['id']==read(REG)['id']==700 and body['source']==signature() and
            old['summary']['passed']==176 and set(body['market'])==set(ARMS) and
            set(body['panels'])==set(sets()),'Complete fixed population')
    recorded=read(q.PUBLIC)
    for k,mask in sets().items():
        panel=body['panels'][k]
        require(panel['n']==mask.sum()>0 and set(panel['results'])==set(ARMS),'All groups')
        if k in ('all','q1','rest'):
            target=recorded['panels'][k]['monthly']['accounts']['D']
            same(panel['results']['D']['cross'],target['cross'])
        h=panel['effect']
        same(h['q'],h['toll']+h['own'])
        same(h['gate'],h['picked']+h['flex'])
        same(h['change'],h['physical']-h['prev_physical'])
        same(h['change'],h['q']-h['gate']-.01*h['prev_physical'])
        same(h['output'],h['plan']+h['execution'])
        if k=='equal':
            same(list(h.values()),0.)
        for v in panel['results'].values():
            same(np.sum(v['cross']),v['cov'])
    for part in [('q1','rest'),('shorter','equal','longer')]:
        for k,z in body['panels']['all']['effect'].items():
            same(sum(body['panels'][a]['n']*body['panels'][a]['effect'][k] for a in part)/22.,z)
    for a,r in body['market'].items():
        same(r['covariance']['between'],body['panels']['all']['results'][a]['cov'])
        require(0<=r['joint_close']<=r['joint_sign']<=min(r['direction'])<=22 and
                0<=r['calendar_max_builds']<=r['max_builds']<=22 and
                0<=r['calendar_all_build_dates']<=r['calendar_at_least_11']<=1.,'Market counts')
    return q.old.m.advance.hash_object(body)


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
