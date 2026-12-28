"""#687. Necessary upward spot-price support with all future storage choices free."""
import argparse
import json
from pathlib import Path
import numpy as np
from . import dispatch_storage_path as path, dispatch_storage_envelope as envelope
from .record import ROOT, read, write_json, require, fingerprints

REG=ROOT/'references/lc_evidence_dispatch_storage_prices_20261228.json'
PUBLIC=ROOT/'docs/validation/lc_evidence_dispatch_storage_prices_20261228.json'
FILES=list(dict.fromkeys([*path.FILES,path.PUBLIC,*envelope.FILES,REG,Path(__file__).resolve()]))
ARMS=path.titles.ARMS
GRID=(0.,.01,.05,.1,.2,.3,.5,1.)
TOL=path.TOL


def signature():
    return path.advance.hash_object(fingerprints(FILES))


def corner(m,rows,stocks):
    """Only the new stock choices face the hypothetical upper prices."""
    require(np.array_equal(rows[-1]['inv'],stocks[-1]),'Same terminal stocks')
    k=m.factor*m.c0.spot/m.c0.q
    rush,_=path.verifier._physical(rows,stocks,m.loss,m.share,m.u)
    error,parity=path.verifier._audit(rows,stocks,rush,m.p,m.loss,m.share,k,m.qref,m.pref,m.prob)
    return dict(error=error,parity=parity)


def frontier(m,rows,b,u,s,values,qp,pp):
    I=(b['slo']-b['floor'])*qp
    P,Q=b['plo']*pp,b['qhi']*qp
    path.maximum_principle(m,I-rows[0]['inv'])
    slack,margin,pivot=envelope.bounds(m,rows)
    keep=[]
    worst=0.
    parity=0.
    for r in GRID:
        shifted=[rows[0],*(dict(z,spot=z['spot']*(1.+r)) for z in rows[1:])]
        stocks,_=path.block.solve(m,shifted,I)
        audit=path.verifier.verify(m,rows,stocks) if r==0. else corner(m,shifted,stocks)
        g,gap=path.raw(m,shifted,I,stocks[1],P,Q)
        worst=max(worst,audit['error'])
        parity=max(parity,gap,audit['parity'])
        # No capacity, shipment or pricing optimality has been imposed on
        # this comparison point. It is used only for a necessary rejection.
        optimistic=(g-slack)/pp-u['gtol']
        require(np.isfinite(optimistic).all(),'Finite envelopes')
        keep.append(optimistic)
    keep=np.stack(keep)
    require((np.diff(keep,axis=0)<=1.e-9).all() and worst<=TOL and parity<=TOL,
            'Monotone all-upper comparison and original stock tolerance')
    return keep,dict(margin=margin,pivot=pivot,worst=worst,parity=parity,
                     slack=float((slack/pp).max()),uncorrected=float((keep[0]+slack/pp+u['gtol']).mean()))


def summary(groups):
    days=sorted({d for d,j in groups})
    require(len(days)==11 and len(groups)==88,'Every build opening')
    scores=[np.column_stack([groups[d,j][0] for j in range(8)]) for d in days]
    status=[v for x,v in groups.values()]
    table=[]
    for j,r in enumerate(GRID):
        rows=[x[j] for x in scores]
        mass=[float(np.mean(x>0.)) for x in rows]
        table.append(dict(radius=r,all=sum(v==1. for v in mass),any=sum(v>0. for v in mass),
                          fraction=float(np.mean(mass)),minimum=float(min(x.min() for x in rows)),
                          average=float(np.mean([x.mean() for x in rows]))))
    audit={k:(min if k in ('pivot','margin') else max)(v[k] for v in status)
           for k in ('pivot','margin','worst','parity','slack')}
    audit['uncorrected']=float(np.mean([v['uncorrected'] for v in status]))
    return dict(table=table,audit=audit)


def project(base,root):
    stamp=signature()
    path.verify(read(path.PUBLIC))
    results={a:{} for a in ARMS}
    failed=[]
    for day,k,arm,*args in path.signed(base,root):
        try:
            results[arm][day,k]=frontier(*args)
        except Exception as exc:
            failed.append([str(day),k,arm,type(exc).__name__,str(exc)])
    if failed:
        with (root/'prices687_failures.jsonl').open('a',encoding='utf-8') as log:
            print(json.dumps(dict(source=stamp,failures=failed)),file=log)
        raise ValueError(f'{len(failed)} price blocks failed, first: {failed[0]}')
    result=dict(id=687,source=stamp,panels={a:summary(records) for a,records in results.items()})
    verify(result)
    return result


def verify(body):
    old=read(path.PUBLIC)
    path.verify(old)
    require(body['id']==read(REG)['id']==687 and read(REG)['tol']==TOL and
            tuple(read(REG)['radii'])==GRID and body['source']==signature() and
            set(body['panels'])==set(ARMS),'Registered stock price comparisons')
    for a,row in body['panels'].items():
        c=row['audit']
        t=row['table']
        require(tuple(x['radius'] for x in t)==GRID and np.isfinite(list(c.values())).all() and
                c['pivot']>0. and c['margin']>=0. and c['slack']>0. and
                0<=c['worst']<=TOL and 0<=c['parity']<=TOL and
                abs(c['uncorrected']-old['panels'][a]['means']['solved'])<=6.e-10 and
                0<=c['uncorrected']-t[0]['average']<=c['slack']+TOL+1.e-10,
                'Zero perturbation benchmark, lagged error and dominance')
        for v in t:
            require(type(v['all']) is type(v['any']) is int and 0<=v['all']<=v['any']<=11 and
                    v['all']/11-1.e-12<=v['fraction']<=v['any']/11+1.e-12 and
                    v['minimum']<=v['average'] and (v['minimum']>0.)==(v['all']==11),
                    'Observed-month support and strict exclusions')
        for field in ('minimum','average','fraction','all','any'):
            require((np.diff([v[field] for v in t])<=1.e-9).all(),'Weaker cap cannot exclude more')
    return path.advance.hash_object(body)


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
