"""#698. Cross-month price/volume accounts by the current scheduling month."""
import argparse
from calendar import monthrange
from pathlib import Path
import numpy as np
from . import live_tree as _factory
from . import dispatch_ceiling_release as upper, schedule_signals as calendar
from .record import ROOT, read, require, write_json, fingerprints

REG=ROOT/'references/lc_evidence_dispatch_quarter_20261228.json'
PUBLIC=ROOT/'docs/validation/lc_evidence_dispatch_quarter_20261228.json'
FILES=list(dict.fromkeys([*upper.FILES,upper.PUBLIC,calendar.CAT/'summary.json',
                         Path(calendar.__file__).resolve(),REG,Path(__file__).resolve()]))
old=upper.earlier
proof=upper.proof
groups=dict(all=22,q1=6,rest=16,regular=20,regular_q1=5,regular_rest=15)
ARMS=('observed','D','S','A','A0')


def signature():
    return old.m.advance.hash_object(fingerprints(FILES))


def previous(day):
    y,m=map(int,day.split('-'))
    return f'{y-int(m==1):04d}-{(m-2)%12+1:02d}'


def adjustments(dates):
    require(len(set(dates))==len(dates) and sorted(dates)==list(dates),'Unique ordered months')
    before=[previous(d) for d in dates]
    require([calendar.following(v) for v in before]==list(dates),'Natural predecessor, including gaps')
    def n(day):
        return monthrange(*map(int,day.split('-')))[1]
    x=np.log(np.array([n(a)/n(b) for a,b in zip(before,dates,strict=True)]))
    old.same(x,[calendar.day_adjust(v)/100. for v in before])
    return x


def observed_and_model(base,root):
    actual,market,accounts=old.m.inputs(base,root)
    clock=old.m.clock.observed(base)
    prev,_=old.history.series(base,actual,clock)
    series=dict(observed=np.column_stack([actual[:,:2],prev,clock['plan']]))
    for a in ARMS[1:]:
        series[a]=np.column_stack([market[a][:,:2],accounts[a][:,[0,4]]])
    return series,clock


def describe(values,add):
    price,output,basis,plan=values.T
    r=old.history.joint(price,output+add,basis,plan+add)
    old.same(output-plan,(output+add)-(plan+add))
    r['plan_sd']=float((plan+add).std())
    r['execution_sd']=float((output-plan).std())
    return r


def bound(terms,dates,ix,add):
    corners,observed=[],[]
    for i,a in zip(ix,add,strict=True):
        t=terms[dates[i]]
        v,_=proof.projection(t)
        corners.append(tuple((g+proof.exact(a),b) for g,b in v))
        g,b=map(proof.exact,t['request'])
        observed.append((g+proof.exact(a),b))
    c,z=upper.optimizer.search(np.array(corners,dtype=float))
    return dict(actual=float(proof.cov(observed)),upper=proof.upward(proof.check(corners,c,z)))


def project(base,root):
    stamp=signature()
    upper.verify(read(upper.PUBLIC))
    dates=old.m.advance.DAYS
    data,clock=observed_and_model(base,root)
    terms,_=old.inputs.load(base,root,'B')
    old.same(data['observed'][:,[3,2]],[terms[d]['request'] for d in dates])
    early=np.array([int(s[5:])<=3 for s in dates])
    full=np.ones(len(dates),bool)
    regular=~clock['expanded']
    masks=dict(all=full,q1=early,rest=~early,regular=regular,
               regular_q1=regular&early,regular_rest=regular&~early)
    delta=adjustments(dates)
    result={}
    for key,mask in masks.items():
        ix=np.flatnonzero(mask)
        out={}
        for label,a in (('monthly',np.zeros(len(ix))),('daily',delta[mask])):
            out[label]=dict(support=bound(terms,dates,ix,a),
                            accounts={arm:describe(z[mask],a) for arm,z in data.items()})
        result[key]=dict(n=len(ix),**out)
    body=dict(id=698,source=stamp,panels=result)
    verify(body)
    return body


def verify(report):
    earlier=read(upper.PUBLIC)
    upper.verify(earlier)
    opening=read(old.PUBLIC)['panels']
    require(report['id']==read(REG)['id']==698 and report['source']==signature() and
            set(report['panels'])==set(groups) and read(REG)['count']==list(groups.values()),
            'Current month clock only')
    for label,row in report['panels'].items():
        require(row['n']==groups[label],'Fixed sample count')
        for side in ('monthly','daily'):
            block=row[side]
            panel=block['accounts']
            require(set(panel)==set(ARMS) and np.isfinite(block['support']['upper']),'Full set')
            for arm,z in panel.items():
                cross=np.array(z['cross'])
                require(cross.shape==(2,2) and np.isfinite(cross).all() and z['plan_sd']>=0.
                        and z['execution_sd']>=0.,'Price and volume moments')
                old.same(z['cov'],cross.sum())
                other=row['monthly']['accounts'][arm]
                old.same(z['execution_sd'],other['execution_sd'])
                old.same(cross[:,1],np.array(other['cross'])[:,1])
            old.same(block['support']['actual'],panel['observed']['cross'][0][0])
        if label in ('all','regular'):
            month=row['monthly']
            old.same(month['support']['upper'],earlier['groups'][label]['results']['tangent']['upper'])
            for arm,name in (('observed','observed'),('D','dispatch')):
                old.same(month['accounts'][arm]['cross'][0][0],opening[label]['moments'][name]['cov'])
    return old.m.advance.hash_object(report)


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
