"""#682. Reoptimize the remaining free-stock Euler equations at signed observation bands."""
import argparse
import json
from pathlib import Path
import numpy as np
from . import live_tree as _factory
from . import (dispatch_service_release as service, dispatch_storage_block as block,
               dispatch_storage_levels as state, dispatch_storage_verify as verifier)
from .record import ROOT, read, write_json, require, fingerprints

REG=ROOT/'references/lc_evidence_dispatch_storage_path_20261228.json'
PUBLIC=ROOT/'docs/validation/lc_evidence_dispatch_storage_path_20261228.json'
FILES=list(dict.fromkeys([*service.FILES,service.PUBLIC,*state.FILES,*block.FILES,
                         *verifier.FILES,REG,Path(__file__).resolve()]))
carry=service.carry
reserve=service.reserve
titles=carry.titles
advance=carry.advance
same=titles.same
TOL=1.e-8
MEANS=('frozen','rolled','solved','increase','next_increase','terminal_necessary')
PEAK=('error','parity','steps','ratio','fraction')
LOW=('minimum_shift','minimum_stock','minimum_ds','minimum_roll_gap','minimum_solved_gap')


def signature():
    return advance.hash_object(fingerprints(FILES))


def signed(base,root):
    ledger=titles.panel(root)
    truth,_=advance.trace.load(root)
    titles.joint.stock._survey(base,truth)
    terms=carry.load(root)
    detail=reserve.inputs.load(root,read(reserve.PUBLIC))
    a=advance.complete(advance.release,root)
    b=advance.complete(titles.revoke.release,root)
    s=titles.joint.release.review(root)
    seq=advance.release.stream(base,root,a)
    for i,day in enumerate(titles.DAYS):
        for k in range(8):
            date,pair,j,t,x,v,prob,tree=next(seq)
            require((date,pair)==(day,k),'Chronological pairing')
            if truth[i,2]<=advance.EPS:
                continue
            path,_,tag,_=s[day,k]
            dest,_,seal,_=b[day,k]
            surprise=titles.joint.solve.load(path,tag['sha'],4-j)
            revoke=titles.revoke.release.solve.load(dest,seal['sha'],j)
            groups=state.levels(t,x,v,j,prob,*tree,*surprise,*revoke)
            sl=slice(k*8**j,(k+1)*8**j)
            for arm in titles.ARMS:
                def part(data):
                    return {key:v[sl] for key,v in data[arm][i].items()}
                z,u,h=ledger[arm][i][sl],part(terms),part(detail)
                band=carry.bands.rows(z,truth[i],arm,u,False)
                values,events=service.record(band,u,h,z)
                require(events['rolled_possible'].all(),'Rollover feasible at every current branch')
                qp=groups[arm][0]['q']/z[:,12]
                pp=groups[arm][0]['spot']/h['spotratio']
                same(groups[arm][0]['inv']/qp,u['original'])
                yield day,k,arm,t.m,groups[arm],band,u,h,values,qp,pp
    require(next(seq,None) is None,'Complete tree count')


def maximum_principle(m,delta):
    a,d=m.loss,m.share
    k=m.factor*m.c0.spot/m.c0.q
    b=m.p.storage_quadratic
    cross=a*(1.-d)*d*m.u
    require(0.<a<=1. and 0.<d<=1. and k>cross>=0. and b>0. and
            np.isfinite(delta).all() and np.min(delta)>max(2*TOL,2*TOL/b),
            'Strict neighbour monotonicity and positive displacement above KKT slack')
    return float(cross/k)


def lower(delta,rolled,gtol,discount):
    # All arguments are in the parent's quantity or price units.
    # For H >= delta, even setting all next stocks to original + H
    # reduces the gradient by at most E[M]*k*(H-delta).
    require(all(np.isfinite(x).all() for x in (delta,rolled,gtol,discount))
            and (discount>0.).all() and (delta>0.).all() and (gtol>=0.).all(),
            'Positive adjustments and finite lower-bound inputs')
    return np.where(rolled>gtol,delta+(rolled-gtol)/discount,0.)


def raw(m,rows,I,J,P,Q):
    r,f=rows[:2]
    a,d=m.loss,m.share
    k=m.factor*m.c0.spot/m.c0.q
    def rush(y,q,i,prev):
        return m.u*np.maximum(d*(q-y['client']-y['earmarked']-i)-(1.-d)*a*prev,0.)
    u=rush(r,Q,I,r['prior'])
    w=rush(f,f['q'],J,np.repeat(I,8))
    sdf=m.p.beta*(r['producer'][:,None]/f['producer'].reshape(-1,8))**m.p.gamma[1]
    pay=(a*(f['spot']+(1.-d)*w)+k*J).reshape(-1,8)-k*I[:,None]
    direct=P+m.p.storage_linear+m.p.storage_quadratic*I+k*(I-r['prior'])-d*u
    e=sdf*pay
    full=np.repeat(e,2,axis=1)@m.prob
    return direct-full,float(np.max(abs(full-e.mean(1))))


def measure(m,rows,b,u,s,values,qp,pp):
    r,f=rows[:2]
    i=b['slo']-b['floor']
    I=i*qp
    delta=I-r['inv']
    ratio=maximum_principle(m,delta)
    Q,P=b['qhi']*qp,b['plo']*pp
    stocks,steps=block.solve(m,rows,I)
    result=verifier.verify(m,rows,stocks)
    ds=Q+m.loss*r['prior']-I-r['batch_new']
    require(result['error']<=TOL and result['parity']<=TOL,'All original and perturbed future KKT rows')
    future=stocks[1].reshape(-1,8)/qp[:,None]
    diff=values['frozen']+service.adjustments(s,u,i,future).sum(1)
    actual,parity=raw(m,rows,I,stocks[1],P,Q)
    old,parity0=raw(m,rows,r['inv'],f['inv'],r['spot'],r['q'])
    roll,parity1=raw(m,rows,I,f['inv']+np.repeat(delta,8),P,Q)
    same(diff,actual/pp)
    same(old/pp,values['old_gap'])
    same(roll/pp,values['rolled'])
    maximum=np.maximum.reduce([(z-y['inv']).reshape(len(i),-1).max(1)
                               for y,z in zip(rows[1:],stocks[1:],strict=True)])
    require((maximum<=delta+1.e-10).all() and (diff>=values['rolled']-1.e-10).all(),
            'Branchwise displacement and lower gradient comparison')
    bound=lower(delta/qp,values['rolled'],u['gtol'],s['discount'].mean(1))
    peaks=dict(error=result['error'],parity=max(result['parity'],parity,parity0,parity1),
               steps=steps,ratio=ratio,fraction=float((maximum/delta).max()),
               minimum_shift=float(delta.min()),minimum_stock=min(result['minimum_stock'],float(I.min())),
               minimum_ds=min(result['minimum_ds'],float(ds.min())),
               minimum_roll_gap=float((values['rolled']-u['gtol']).min()),
               minimum_solved_gap=float((diff-u['gtol']).min()))
    means=dict(frozen=values['frozen'],rolled=values['rolled'],solved=diff,increase=delta/qp,
               next_increase=(future-s['free_next']).mean(1),terminal_necessary=bound)
    dynamic=sum(len(z) for z in stocks[1:-1])
    return {k:float(v.mean()) for k,v in means.items()},peaks,len(i),dynamic,len(stocks[-1])


def summary(records):
    require(len(records)==88 and len({d for d,k in records})==11 and
            all((d,k) in records for d,_ in records for k in range(8)),'Every build and opening')
    avg,limits,n,active,leaves=zip(*records.values(),strict=True)
    return dict(roots=sum(n),dynamic=sum(active),leaves=sum(leaves),
                means={k:round(float(np.mean([r[k] for r in avg])),9) for k in MEANS},
                audit={k:(int if k=='steps' else float)((max if k in PEAK else min)(r[k] for r in limits))
                       for k in (*PEAK,*LOW)})


def project(base,root):
    stamp=signature()
    service.verify(read(service.PUBLIC))
    results={a:{} for a in titles.ARMS}
    failed=[]
    for day,k,arm,*args in signed(base,root):
        try:
            results[arm][day,k]=measure(*args)
        except Exception as exc:
            failed.append([str(day),k,arm,type(exc).__name__,str(exc)])
    if failed:
        with (root/'storage682_failures.jsonl').open('a',encoding='utf-8') as log:
            print(json.dumps(dict(source=stamp,failures=failed)),file=log)
        raise ValueError(f'{len(failed)} inventory blocks failed, first: {failed[0]}')
    result=dict(id=682,source=stamp,panels={a:summary(records) for a,records in results.items()})
    verify(result)
    return result


def verify(body):
    old=read(service.PUBLIC)
    service.verify(old)
    require(set(body)=={'id','source','panels'} and body['id']==read(REG)['id']==682 and
            read(REG)['tol']==TOL and body['source']==signature() and set(body['panels'])==set(titles.ARMS),
            'Correct storage audit sources')
    count=None
    for a,row in body['panels'].items():
        n=row['roots']
        count=n if count is None else count
        v=row['means']
        c=row['audit']
        require(set(row)=={'roots','dynamic','leaves','means','audit'} and
                all(type(row[k]) is int for k in ('roots','dynamic','leaves')) and
                n==count and n in (704,1152) and row['leaves']==11*8**5 and
                row['dynamic']==11*8**4+(11-int(n==1152))*8**3,
                'All build nodes in the depth-four archive')
        require(set(v)==set(MEANS) and set(c)==set((*PEAK,*LOW)) and
                all(type(x) in (int,float) and np.isfinite(x) for x in [*v.values(),*c.values()]),
                'Finite checks and mean contributions')
        for key in ('rolled','frozen'):
            require(abs(v[key]-old['panels'][a]['means'][key])<=6.e-9,'Reproduce prior carry diagnostic')
        require(0.<=c['error']<=TOL and 0.<=c['parity']<=TOL and type(c['steps']) is int and
                0<=c['steps']<=block.MAX_STEPS and 0.<=c['ratio']<1. and 0.<=c['fraction']<=1.+1.e-8
                and c['minimum_shift']>2*TOL and c['minimum_stock']>=-TOL and c['minimum_ds']>0.
                and c['minimum_solved_gap']>=c['minimum_roll_gap']-1.e-10 and
                v['solved']>=v['rolled']-1.e-9 and v['increase']>=v['next_increase']-1.e-9 and
                (c['minimum_roll_gap']<=0. or v['terminal_necessary']>=v['increase']-1.e-9),
                'Future KKT, physical dispatch, bound and rollover')
    return advance.hash_object(body)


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
