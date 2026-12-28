"""#699. Aggregate every signed one-month adjustment experiment."""
import argparse
from pathlib import Path
import numpy as np
from . import dispatch_dated_solve as solve, dispatch_quarter_release as calendar
from .record import ROOT, read, write_json, digest, require, fingerprints

REG=solve.REG
PUBLIC=ROOT/'docs/validation/lc_evidence_dispatch_dated_20261228.json'
FILES=list(dict.fromkeys([*solve.FILES,*calendar.FILES,calendar.PUBLIC,Path(__file__).resolve()]))
DAYS=solve.DAYS
TOL=1.e-8


def signature():
    return calendar.old.m.advance.hash_object(fingerprints(FILES))


def review(base,root):
    stamp=fingerprints(solve.FILES)
    original=solve.inputs.source.clock
    rule=solve.inputs.RULE
    with np.errstate(all='raise',under='ignore'):
        ratios=np.exp(-calendar.adjustments(DAYS))
    reports={}
    for k in range(8):
        directory=root/'runs699'/f'lane{k}'
        require(directory.resolve()==root.resolve()/'runs699'/f'lane{k}','Bound dated source')
        receipts=[]
        trials=[]
        for i,d in enumerate(DAYS):
            f=directory/d
            h=read(f/'registration.json')
            parent=h['original']
            r=solve.inputs._ratio(d)
            require(parent['day']==d and parent['pair']==k and parent['sign']==2*k+1 and
                    parent['id']==607 and parent['arm']=='both' and parent['rule']==rule and
                    parent['layer'] in (1,2) and abs(r-ratios[i])<1.e-14 and
                    h==solve.head(stamp,parent,r),'Original #607 address and calendar')
            row=solve.archive.review(f,h)
            trials.append(digest(f/'trial.json'))
            receipts.append(digest(f/'review.json'))
            if 'sha' in row:
                checks=row['checks']
                signs=checks['signs']
                require([x['sign'] for x in signs]==[2*k+1,2*k] and
                        all(x['branches']==9360 for x in signs) and checks['edges']==18720 and
                        checks['passed']==row['passed']==all(x['passed'] for x in signs)
                        and signs[0]['limit']==row['trace'][-1]['limit'] and
                        checks['limit']==max(x['limit'] for x in signs),'Complete signed audit')
                if row['passed']:
                    require(checks['limit']<=TOL and not checks['bad'] and not checks['failed']
                            and all(not a['nonpositive'] and not a['over'] for x in signs for a in x['margins']),
                            'No failed restrictions')
            reports[d,k]=f,h,row
        for name,items,edition in (('index',trials,'A'),('review',receipts,'B')):
            require(read(directory/(name+'.json'))==dict(id=699,lane=k,edition=edition,records=items),
                    'Full frozen dated lane')
    require(len(reports)==176 and original.ARM=='both','All tree pairs')
    return reports


def summarize(records):
    valid=[v for _,_,v in records.values() if 'sha' in v]
    checks=[v['checks'] for v in valid]
    return dict(attempts=len(records),passed=sum(v['passed'] for v in valid),
                exceptions=len(records)-len(valid),edges=sum(c['edges'] for c in checks),
                unit_ratio=sum(h['calendar']==1. for _,h,_ in records.values()),
                steps=max((len(v['trace'])-1 for v in valid),default=0),
                worst=max((v['limit'] for v in checks),default=0.),
                cash=max((v['maxima']['cash_shift'] for v in checks),default=0.),
                production=max((v['maxima']['production_raw'] for v in checks),default=0.),
                strict=min((v['minima']['strict'] for v in checks),default=0.),
                failed=sorted({k for c in checks for k in (*c['failed'],*c['bad'])}))


def project(base,root):
    stamp=signature()
    calendar.verify(read(calendar.PUBLIC))
    records=review(base,root)
    for d,k,j,t,(x,v),seal,r,key in solve.inputs.stream(base,root,'B',0,1):
        require(records[d,k][1]['original']==seal,'Replay all original #607 sources')
    result=dict(id=699,source=stamp,summary=summarize(records))
    verify(result)
    return result


def verify(body):
    calendar.verify(read(calendar.PUBLIC))
    r=body['summary']
    require(body['id']==read(REG)['id']==699 and body['source']==signature() and r['attempts']==176
            and r['unit_ratio']==8*sum(solve.inputs._ratio(d)==1. for d in DAYS)
            and 0<=r['steps']<=18 and 0<=r['passed']<=176-r['exceptions']<=176
            and r['edges']==18720*(176-r['exceptions']) and np.isfinite(
                [r['cash'],r['production'],r['strict'],r['worst']]).all(),'Fixed four-period test')
    if r['passed']==176:
        require(not r['failed'] and r['strict']>0. and
                max(r['cash'],r['production'],r['worst'])<=TOL,'Original acceptance and new independent identities')
    return calendar.old.m.advance.hash_object(body)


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
