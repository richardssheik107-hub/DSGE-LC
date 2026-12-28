"""#673. Identify the dated price and output surprises without revising past plans."""
import argparse
from pathlib import Path
import numpy as np
from . import live_tree as _factory
from . import dispatch_spot_release as spot, dispatch_intent_parts as parts, dispatch_intent_null as null
from .record import (ROOT, read, digest, require, write_json, private_directory, fingerprints)

REG=ROOT/'references/lc_evidence_dispatch_intent_20261228.json'
PUBLIC=ROOT/'docs/validation/lc_evidence_dispatch_intent_20261228.json'
FILES=list(dict.fromkeys([*spot.FILES,spot.PUBLIC,*parts.FILES,*null.FILES,REG,Path(__file__).resolve()]))
titles=spot.titles
advance=spot.advance
ARMS=titles.ARMS
ROUTES=parts.state.ROUTES
NAMES=(*('p_'+s for s in parts.P),*('q_'+s for s in parts.Q),*ROUTES,'active')
NULL=('S_minus_D','A_minus_A0')
COUNT=('total','exact','tiny','other')
PEAK=('state','control','tiny_state','tiny_control')


def signature():
    return advance.hash_object(fingerprints(FILES))


def untouched(rows):
    out={}
    for k in NULL:
        a={s:sum(r[k][s] for r in rows) for s in COUNT}
        a.update({s:max(r[k][s] for r in rows) for s in PEAK})
        a['drift']=max(a[s] for s in PEAK)>1.e-8
        out[k]=a
    return out


def gather(base,root,market):
    d=advance.complete(advance.release,root)
    h=advance.complete(titles.revoke.release,root)
    o=titles.joint.release.review(root)
    seq=advance.release.stream(base,root,d)
    indexed={k:[] for k in ARMS}
    control=[]
    worst=0.
    for i,day in enumerate(titles.DAYS):
        rows=[]
        for k in range(8):
            date,pair,j,t,x,v,prob,tree=next(seq)
            require((day,k)==(date,pair),'Original chronology')
            b,_,c,_=o[day,k]
            e,_,f,_=h[day,k]
            arg=(t,x,v,j,prob,*tree,*titles.joint.solve.load(b,c['sha'],4-j),
                 *titles.revoke.release.solve.load(e,f['sha'],j))
            control.append(null.check(*arg))
            result=parts.compute(t.m.p,parts.state.levels(*arg))
            worst=max(worst,*(r['worst'] for r in result.values()))
            rows.append(result)
        for a in ARMS:
            advance.trace.same(np.concatenate([r[a]['market'] for r in rows]),market[a][i])
            indexed[a].append(np.concatenate([np.column_stack(
                [*(r[a]['price'][s] for s in parts.P),*(r[a]['quantity'][s] for s in parts.Q),
                 *(r[a]['route'][s] for s in ROUTES),r[a]['active']]) for r in rows]))
    require(next(seq,None) is None,'Exact tree count')
    return indexed,untouched(control),worst


def priors(root,rows,series):
    col=4+advance.trace.FIELDS.index('planned_prev')
    archived=advance.panel(root,665,read(advance.PUBLIC))
    ix=advance.KEYS.index('prev_planned')
    for i,z in enumerate(series['both_i1_near']):
        q=z[:,col]
        y=(q+archived['response'][i][:,ix])/archived['new_scale'][i]
        for a,r in zip(ARMS,(q,q,y,y),strict=True):
            advance.trace.same(rows[a][i][:,4],np.log(r))


def compute(data,market):
    def select(keys,left):
        return [dict(zip(keys,row[:,left:left+len(keys)].T,strict=True)) for row in data]
    p,q,r=select(parts.P,0),select(parts.Q,4),select(ROUTES,8)
    metrics=spot.stats.decompose(market,p,q)
    routes=spot.stats.decompose(market,p,r)
    out={'exercise':float(np.mean([z[:,-1].mean() for z in data]))}
    for key in spot.LAYERS:
        row=metrics[key]
        out[key]={s:row[s] for s in ('price','quantity','cross')}
        out[key]['routes']=routes[key]['quantity']
        if key!='mixed':
            out[key]['same']={side:{s:c['same'] for s,c in metrics['leave_one_out'][key][side].items()}
                              for side in ('price','quantity')}
    return out


def load(root):
    path=root/'joint673/panel.npz'
    require(read(path.parent/'summary.json')==dict(digest=digest(path),report=read(PUBLIC)),
            'Authenticated plan and process accounts')
    with np.load(path,allow_pickle=False) as saved:
        require(len(saved.files)==88,'Four panels')
        return {a:[saved[f'{a}_{i}'] for i in range(22)] for a in ARMS}


def project(base,root):
    stamp=signature()
    spot.verify(read(spot.PUBLIC))
    market,_=titles.inputs(root)
    truth,series=advance.trace.load(root)
    titles.joint.stock._survey(base,truth)
    rows,check,error=gather(base,root,market)
    priors(root,rows,series)
    body=dict(id=673,source=stamp,worst=error,controls=check,
              panels={a:compute(rows[a],market[a]) for a in ARMS})
    verify(body)
    folder=root/'joint673'
    path=folder/'panel.npz'
    arrays={f'{a}_{i}':v for a,seq in rows.items() for i,v in enumerate(seq)}
    if not folder.exists():
        with (private_directory(folder)/'panel.npz').open('xb') as f:
            np.savez_compressed(f,**arrays)
        write_json(folder/'summary.json',dict(digest=digest(path),report=body))
    require(read(folder/'summary.json')==dict(digest=digest(path),report=body),'Same input and output')
    with np.load(path,allow_pickle=False) as saved:
        require(set(saved.files)==set(arrays),'All saved accounts')
        for k,v in arrays.items():
            np.testing.assert_array_equal(saved[k],v)
    return body


def verify(body):
    ref=read(spot.PUBLIC)
    spot.verify(ref)
    require(body['id']==read(REG)['id']==673 and body['source']==signature() and
            0.<=body['worst']<=1.e-8 and set(body['controls'])==set(NULL)
            and tuple(parts.PARENT)==ARMS and set(body['panels'])==set(ARMS),'Plan checks')
    for k,n in zip(NULL,(944,1241),strict=True):
        r=body['controls'][k]
        require(all(type(r[s]) is int and r[s]>=0 for s in COUNT) and
                r['total']==1856==sum(r[s] for s in COUNT[1:]) and r['other']==n and
                all(np.isfinite(r[s]) and r[s]>=0 for s in PEAK) and
                r['drift'] is (max(r[s] for s in PEAK)>1.e-8),'All null branches retained')
    for arm,x in body['panels'].items():
        require(0.<=x['exercise']<=1. and (arm in ('A','S') or not x['exercise']),'Exercise probability')
        for kind in spot.LAYERS:
            pq=ref['panels'][arm][kind]['pq']
            row=x[kind]
            for group,keys in zip(('price','quantity','routes'),(parts.P,parts.Q,ROUTES),strict=True):
                require(set(row[group])==set(keys) and abs(sum(row[group].values())-pq)<=1.e-10,
                        'Same original covariance')
                if kind=='mixed':
                    require(all(abs(x['between'][group][s]+x['within'][group][s]-row[group][s])
                                <=1.e-12 for s in keys),'All covariance contributions add up')
            require(set(row['cross'])==set(parts.P) and
                    all(set(r)==set(parts.Q) for r in row['cross'].values()) and
                    all(abs(sum(row['cross'][s].values())-row['price'][s])<=1.e-10 for s in parts.P)
                    and all(abs(sum(d[s] for d in row['cross'].values())-row['quantity'][s])<=1.e-10
                            for s in parts.Q),'Cross accounts')
            if arm in ('D','A'):
                require(row['price']['rule']==row['quantity']['rule']==0.,'No surprise regime')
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
