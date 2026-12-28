"""#703. Independently audit both signing lanes for the one-month appointment."""
import argparse
from pathlib import Path
import numpy as np
from . import dispatch_booking_solve as solve, dispatch_outflow_release as outflow
from .record import ROOT, read, write_json, digest, require, fingerprints

REG=solve.REG[703]
PUBLIC=ROOT/'docs/validation/lc_evidence_dispatch_booking_20261228.json'
SOURCES=list(dict.fromkeys([*solve.FILES,*outflow.FILES,outflow.PUBLIC,Path(__file__).resolve()]))
FILES=SOURCES
DAYS=solve.DAYS
TOL=1.e-8
hash_object=outflow.market.prior.hash_object


def verify_layers(checks):
    """Reconstruct the signed verdict from all five dated layers of each receipt."""
    audit=solve.audit
    hi,lo={},{}
    reasons,violations=set(),set()
    for x in checks['signs']:
        margins=x['margins']
        require(len(margins)==5 and all(type(a['n']) is int and type(a['month']) is int and
                a['n']==8**j and a['month']==j and
                all(type(a[k]) is int and 0<=a[k]<=a['n'] for k in ('nonpositive','over'))
                for j,a in enumerate(margins)),'All booking layers and physical histories')
        maxima,minima=x['maxima'],x['minima']
        failed={k:v for k,v in maxima.items() if v>audit.ck.threshold(audit.ALIASES.get(k,k))}
        bad={k:v for k,v in minima.items() if v<=0.}
        limit=max(maxima[k] for k in ('raw','scaled','leaf_raw','leaf_scaled','booking_raw','booking_scaled'))
        passed=limit<=TOL and not failed and not bad and not any(
            a['over'] or a['nonpositive'] for a in margins)
        require(x['failed']==failed and x['bad']==bad and x['limit']==limit and x['passed'] is passed,
                'Original layer constraints at both collateral signs')
        audit.combine(hi,maxima)
        audit.combine(lo,minima,True)
        reasons.update(failed)
        violations.update(bad)
    require(checks['failed']==sorted(reasons) and checks['bad']==sorted(violations)
            and checks['maxima']==hi and checks['minima']==lo,'Signed aggregate of every layer')


def review(base,root,which=703):
    stamp=fingerprints(solve.FILES)
    original=solve.inputs.source.clock
    rule=solve.inputs.RULE
    reports={}
    for k in range(8):
        directory=root/f'runs{which}'/f'lane{k}'
        require(directory.resolve()==root.resolve()/f'runs{which}'/f'lane{k}','Bound dated source')
        receipts=[]
        trials=[]
        for i,d in enumerate(DAYS):
            f=directory/d
            h=read(f/'registration.json')
            parent=h['original']
            j=parent['layer']
            require(parent['day']==d and parent['pair']==k and parent['sign']==2*k+1 and
                    parent['id']==607 and parent['arm']=='both' and parent['rule']==rule and
                    j in (1,2) and
                    h==solve.head(which,stamp,parent,j),'Original #607 address and booking layer')
            row=solve.archive.review(f,h,j)
            trials.append(digest(f/'trial.json'))
            receipts.append(digest(f/'review.json'))
            if 'sha' in row:
                checks=row['checks']
                signs=checks['signs']
                verify_layers(checks)
                require([x['sign'] for x in signs]==[2*k+1,2*k] and
                        all(x['branches']==9360 for x in signs) and checks['edges']==18720 and
                        checks['passed']==all(x['passed'] for x in signs)
                        and row['passed']==(checks['passed'] and row['trace'][-1]['limit']<=TOL) and
                        checks['limit']==max(x['limit'] for x in signs),'Complete signed audit')
                if row['passed']:
                    require(checks['limit']<=TOL and not checks['bad'] and not checks['failed']
                            and all(not a['nonpositive'] and not a['over'] for x in signs for a in x['margins']),
                            'No failed restrictions')
            reports[d,k]=f,h,row
        for name,items,edition in (('index',trials,'A'),('review',receipts,'B')):
            require(read(directory/(name+'.json'))==dict(id=which,lane=k,edition=edition,records=items),
                    'Full frozen booking lane')
    require(len(reports)==176 and original.ARM=='both','All tree pairs')
    return reports


def summarize(records):
    valid=[v for _,_,v in records.values() if 'sha' in v]
    checks=[v['checks'] for v in valid]
    return dict(attempts=len(records),passed=sum(v['passed'] for v in valid),
                exceptions=len(records)-len(valid),edges=sum(c['edges'] for c in checks),
                steps=max((len(v['trace'])-1 for v in valid),default=0),
                worst=max((v['limit'] for v in checks),default=0.),
                solver=max((v['trace'][-1]['limit'] for v in valid),default=0.),
                errors={k:max((v['maxima'][k] for v in checks),default=0.) for k in
                        ('booking_raw','booking_scaled','booking_link','booking_identity')},
                floors={k:min((v['minima'][k] for v in checks),default=0.) for k in
                        ('booking_quantity','booking_price')},
                failed=sorted({k for c in checks for k in (*c['failed'],*c['bad'])}))


def signature(files):
    return hash_object(fingerprints(files))


def aggregate(base,root,which,files):
    stamp=signature(files)
    outflow.verify(read(outflow.PUBLIC))
    records=review(base,root,which)
    seen=set()
    for d,k,j,t,(x,v),seal,r,key in solve.inputs.stream(base,root,'B',0,1):
        require(records[d,k][1]['original']==seal,'Replay every #607 opening')
        seen.add((d,k))
    require(seen==set(records),'Every tree signed before aggregate comparison')
    return dict(id=which,source=stamp,summary=summarize(records))


def check(body,which,files):
    outflow.verify(read(outflow.PUBLIC))
    r=body['summary']
    require(body['id']==read(solve.REG[which])['id']==which and
            body['source']==signature(files) and r['attempts']==176 and
            0<=r['steps']<=18 and 0<=r['passed']<=176-r['exceptions']<=176 and
            r['edges']==18720*(176-r['exceptions']) and
            set(r['errors'])=={'booking_raw','booking_scaled','booking_link','booking_identity'} and
            set(r['floors'])=={'booking_quantity','booking_price'} and
            np.isfinite([*r['errors'].values(),*r['floors'].values(),r['solver'],r['worst']]).all(),
            'Registered original roster and independent checks')
    if r['passed']==176:
        require(not r['failed'] and min(r['floors'].values())>0. and
                max(*r['errors'].values(),r['worst'],r['solver'])<=TOL,
                'Both solver and economic checks at original tolerances')
    return hash_object(body)


def verify(body):
    return check(body,703,FILES)


def project(base,root):
    result=aggregate(base,root,703,FILES)
    verify(result)
    return result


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
