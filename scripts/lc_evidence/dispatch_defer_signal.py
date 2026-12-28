"""#658. Single unexpected deferral right at target date. Test the old zero face."""
import argparse
from pathlib import Path
import numpy as np
from . import dispatch_joint_trace as trace, dispatch_defer_screen as gap, dispatch_defer_derivative as deriv
from .record import ROOT, read, write_json, fingerprints, require

REG=ROOT/'references/lc_evidence_dispatch_defer_screen_20261228.json'
PUBLIC=ROOT/'docs/validation/lc_evidence_dispatch_defer_screen_20261228.json'
FILES=list(dict.fromkeys([*trace.FILES,trace.PUBLIC,*gap.FILES,*deriv.FILES,REG,Path(__file__).resolve()]))
hash_object=trace.dist.clock.timing.prior.hash_object
TOL=read(REG)['tolerance']
market=trace.market
RULES=trace.dist.pool.RULES


def signature():
    return hash_object(fingerprints(FILES))


def compare(t,X,V,j):
    row=gap.screen(t,X,V,j)
    def allocate(k):
        return dict(t.allocation(X[k],V[k]),defer=np.zeros(len(X[k])),backlog=np.zeros(len(X[k])))
    z,f=allocate(j),allocate(j+1)
    g,errors=deriv.audit(t,X[j],z,f)
    residual=max(abs(g-row['g']).max(),*(a for k,a in errors.items() if k not in (
        'defer_lower','defer_upper','defer_kkt','defer_kkt_scaled')))
    require(residual<=TOL and (row['upper']>0.).all(),'Independent marginal incentives')
    # Inherited due and picked are predetermined across the target demand sign.
    data=np.column_stack([row[k] for k in ('g','now','discounted','due','picked','upper')])
    trace.same(trace.paired(data)[3:],0.)
    return data,float(residual)


def reduce(blocks):
    require(len(blocks)==22 and sorted(len(b) for b in blocks)==[64]*21+[512],
            'Every target and original probability')
    g=np.concatenate(blocks)[:,0]
    moments=np.array([b[:,:3].mean(0) for b in blocks])
    signs=np.array([trace.paired(b)[:3] for b in blocks])
    neg=[(b[:,0]<-TOL).mean() for b in blocks]
    plus,minus=[np.concatenate([b[:,0].reshape(-1,8)[:,i:i+4].ravel() for b in blocks])
                for i in (4,0)]
    return dict(n=len(g),profitable=int((g< -TOL).sum()),neutral=int((abs(g)<=TOL).sum()),
                opposite=int((g>TOL).sum()),by_demand=[int((v< -TOL).sum()) for v in (minus,plus)],
                dates_any=int(sum(v>0 for v in neg)),dates_all=int(sum(v==1 for v in neg)),
                probability=float(np.mean(neg)),average=moments.mean(0).tolist(),
                demand_gap=signs.mean(0).tolist(),gap_positive=int(sum(signs[:,0]>TOL)))


def project(base,root):
    trace.verify(read(trace.PUBLIC))
    stamp=signature()
    result={}
    for rule in RULES:
        panel={d:[] for d in market.DATES}
        error=0.
        for d,k,j,t,_,(X,V) in trace.dist.clock.inputs.generate(base,root,rule):
            with market.model.installed(t,'both'):
                b,e=compare(t,X,V,j)
                require(k==len(panel[d]) and b.shape==(8**j,6),'No selection')
                panel[d].append(b)
                error=max(error,e)
        require(all(len(v)==8 for v in panel.values()),'No missing openings')
        result[rule]=dict(error=error,**reduce([np.concatenate(v) for v in panel.values()]))
        print(rule,result[rule],flush=True)
    body=dict(id=658,source=stamp,series=result)
    verify(body)
    return body


def verify(body):
    trace.verify(read(trace.PUBLIC))
    require(body['id']==658 and body['source']==signature() and TOL==1.e-8
            and set(body['series'])==set(RULES),'Enrolled design')
    for row in body['series'].values():
        require(row['n']==1856 and 0.<=row['error']<=TOL and
                sum(row[k] for k in ('profitable','neutral','opposite'))==row['n']
                and all(type(row[k]) is int and row[k]>=0 for k in ('profitable','neutral','opposite'))
                and len(row['by_demand'])==2 and sum(row['by_demand'])==row['profitable']
                and all(0<=v<=928 for v in row['by_demand']) and 0<=row['gap_positive']<=22
                and 0<=row['dates_all']<=22*row['probability']+1.e-12<=row['dates_any']+2.e-12<=22+2.e-12,
                'All delivered addresses and equal-date rates')
        for k in ('average','demand_gap'):
            g,now,later=row[k]
            trace.same(g,now-later)
    return hash_object(body)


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
