"""#677. Hold active line schedules, dedicated cells and signed ore receipts fixed."""
import argparse
from pathlib import Path
import numpy as np
from . import dispatch_carry_release as carry
from .record import ROOT, read, require, write_json, fingerprints

REG=ROOT/'references/lc_evidence_dispatch_carry_lines_20261228.json'
PUBLIC=ROOT/'docs/validation/lc_evidence_dispatch_carry_lines_20261228.json'
FILES=list(dict.fromkeys([*carry.FILES,carry.PUBLIC,REG,Path(__file__).resolve()]))
CAPS=('open','slots','feed')
SERVICES=('frozen','updated')


def signature():
    return carry.advance.hash_object(fingerprints(FILES))


def revised(rows,data):
    """Only inherited free stock changes in the next marginal delivery service.

    Higher inventory weakly reduces each future rush charge. The conditional gap
    is therefore still increasing in stock at fixed q as well as along the
    lowest admissible production boundary q=max(qlo,s-cap).
    """
    r=carry.analytic.bounds(rows)
    lo=np.maximum(rows['slo'],rows['floor'])
    hi=np.minimum(rows['shi'],rows['qhi']+rows['cap'])
    i0=data['original']
    slope=data['unit'][:,None]
    index=data['index']
    weight=data['weight']
    require(index.shape==weight.shape==(len(lo),8) and np.all(weight>=0) and np.all(slope>=0),
            'All dated production paths')
    def service(i):
        return (weight*np.maximum(index-slope*i[:,None],0.)).sum(1)
    def gap(s,q,p):
        i=s-rows['floor']
        base=p+rows['offset']+rows['slope']*i-rows['rush']*np.maximum(q-s+rows['shift'],0.)
        return base+(service(i0)-service(i))
    lower=gap(lo,rows['qhi'],rows['plo'])
    upper=gap(hi,np.clip(hi-rows['cap'],rows['qlo'],rows['qhi']),rows['phi'])
    require(np.all(~r['base']|(lower<=upper+1.e-12)) and np.isfinite([lower,upper]).all(),
            'Ordered marginal return range')
    low=r['base']&(upper < -rows['gtol'])
    high=r['base']&(lower > rows['gtol'])&(lo-rows['floor']>rows['itol'])
    ok=r['base']&~(low|high)
    # When the minimum already exceeds the threshold the only possibility
    # is the lowest feasible stock itself being on the near-zero face.
    distance=np.where(low,-rows['gtol']-upper,np.where(high,lower-rows['gtol'],0.))
    require(np.all(~(r['high']&(lo-rows['floor']>=i0))|high)
            and np.all(~(r['low']&(hi-rows['floor']<=i0))|low),'One-sided envelope')
    return dict(base=r['base'],low=low,high=high,ok=ok,distance=distance)


def scalar(row,data,k):
    """Direct subtraction of each individual successor charge at both corners."""
    a={name:v[k] for name,v in row.items()}
    floor=a['floor']
    lo=max(a['slo'],floor)
    hi=min(a['shi'],a['qhi']+a['cap'])
    if lo>hi or a['qlo']>a['qhi'] or a['plo']>a['phi'] or lo-a['qhi']>a['cap']:
        return 'empty',0.
    def cost(stock,production,price):
        force=price+a['offset']+a['slope']*(stock-floor)
        force-=a['rush']*max(0.,production-stock+a['shift'])
        for weight,index in zip(data['weight'][k],data['index'][k],strict=True):
            force+=weight*max(0.,index-data['unit'][k]*data['original'][k])
            force-=weight*max(0.,index-data['unit'][k]*(stock-floor))
        return force
    bottom=cost(lo,a['qhi'],a['plo'])
    top=cost(hi,max(a['qlo'],hi-a['cap']),a['phi'])
    if top < -a['gtol']:
        return 'low',-a['gtol']-top
    if bottom > a['gtol'] and lo-floor>a['itol']:
        return 'high',bottom-a['gtol']
    return 'ok',0.


def project(base,root):
    stamp=signature()
    carry.verify(read(carry.PUBLIC))
    ledgers=carry.titles.panel(root)
    truth,_=carry.advance.trace.load(root)
    carry.titles.joint.stock._survey(base,truth)
    terms=carry.load(root)
    result={}
    checked=0
    for a in carry.ARMS:
        result[a]={}
        for label in carry.QUOTES:
            store={k:{m:[] for m in SERVICES} for k in CAPS}
            for i,(z,y,t) in enumerate(zip(ledgers[a],truth,terms[a],strict=True)):
                b=carry.bands.rows(z,y,a,t,label=='both')
                require(np.all(t['feed']<=t['slots']+1.e-10) and np.all(t['toll']<=b['qlo']+1.e-10)
                        and np.all(t['feed']>=t['toll']),'Dedicated cells kept separate')
                for j,cap in enumerate(CAPS):
                    r=b if not j else dict(b,qhi=np.minimum(b['qhi'],t[cap]))
                    frozen=carry.analytic.bounds(r)
                    update=revised(r,t)
                    for k in carry.orders.sample(i,len(z)):
                        reason,dist=scalar(r,t,k)
                        require((not update['base'][k] if reason=='empty' else update[reason][k]) and
                                abs(update['distance'][k]-dist)<=1.e-10,'Direct eight-branch recheck')
                        checked+=1
                    for service,entry in zip(SERVICES,(frozen,update),strict=True):
                        if j:
                            previous=store[CAPS[j-1]][service][-1]
                            require(all(np.all(~entry[key]|previous[key]) for key in ('base','ok')),
                                    'Adding capacity bounds cannot restore feasibility')
                        store[cap][service].append(entry)
            result[a][label]={k:{s:{g:carry.score(seq,carry.window(truth,g)) for g in carry.GROUPS}
                              for s,seq in pair.items()} for k,pair in store.items()}
    body=dict(id=677,source=stamp,checked=checked,panels=result)
    verify(body)
    return body


def verify(body):
    ref=read(carry.PUBLIC)
    carry.verify(ref)
    require(body['id']==read(REG)['id']==677 and body['source']==signature() and
            body['checked']==3*ref['lp'] and set(body['panels'])==set(carry.ARMS),'Registered recourse')
    for a,d in body['panels'].items():
        require(set(d)==set(carry.QUOTES),'Same quote screens')
        for label,k in d.items():
            require(k['open']['frozen']==ref['panels'][a][label] and set(k)==set(CAPS),
                    'No restrictions must reproduce #676')
            for i,cap in enumerate(CAPS):
                require(set(k[cap])==set(SERVICES),'Paired future services')
                for service,groups in k[cap].items():
                    require(set(groups)==set(carry.GROUPS),'Registered dates')
                    for g,n in carry.GROUPS.items():
                        r=groups[g]
                        carry.validate(r,n)
                        require(r['base']==k[cap]['frozen'][g]['base'],'Only the gradient changes')
                        if i:
                            prior=k[CAPS[i-1]][service][g]
                            require(all((np.asarray(r[s])<=prior[s]).all() for s in ('base','ok')),
                                    'Ordered aggregate support')
    return carry.advance.hash_object(body)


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
