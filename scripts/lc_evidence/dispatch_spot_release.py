"""#672. Co-movement at original probabilities, without attributing causal effects."""
import argparse
from pathlib import Path
import numpy as np
from . import live_tree as _factory
from . import (dispatch_titles_release as titles, dispatch_spot_covariance as stats,
               dispatch_spot_terms as price, dispatch_spot_states as states, dispatch_spot_split as split)
from .record import ROOT, digest, read, require, write_json, fingerprints

REG=ROOT/'references/lc_evidence_dispatch_spot_20261228.json'
PUBLIC=ROOT/'docs/validation/lc_evidence_dispatch_spot_20261228.json'
FILES=list(dict.fromkeys([*titles.FILES,titles.PUBLIC,*stats.FILES,*price.FILES,
                          *states.FILES,*split.FILES,REG,Path(__file__).resolve()]))
advance=titles.advance
ARMS=titles.ARMS
LAYERS=('between','within','mixed')


def signature():
    return advance.hash_object(fingerprints(FILES))


def parts(before,after):
    u=split.split(before,after)
    return dict(**u,production=split.production_split(before,after))


def combine(seq):
    require(len(seq)==8 and all(list(r)==list(seq[0]) for r in seq),'All eight paired openings')
    return {k:np.concatenate([r[k] for r in seq]) for k in seq[0]}


def gather(base,root):
    announced=advance.complete(advance.release,root)
    revoked=advance.complete(titles.revoke.release,root)
    original=titles.joint.release.review(root)
    seq=advance.release.stream(base,root,announced)
    data={k:dict(price=[],quantity=[],production=[]) for k in ARMS}
    for d in titles.DAYS:
        rows=[]
        for k in range(8):
            day,p,j,t,x,v,prob,tree=next(seq)
            require((d,k)==(day,p),'No reordered observations')
            s,_,u,_=original[d,k]
            b,_,w,_=revoked[d,k]
            surprise=titles.joint.solve.load(s,u['sha'],4-j)
            noopt=titles.revoke.release.solve.load(b,w['sha'],j)
            levels=states.levels(t,x,v,j,prob,*tree,*surprise,*noopt,price.terms)
            rows.append({a:parts(*levels[a]) for a in ARMS})
        for arm in ARMS:
            for key in data[arm]:
                data[arm][key].append(combine([z[arm][key] for z in rows]))
    require(next(seq,None) is None,'All 176 comparisons')
    return data


def compact(flow,manufacture):
    result={}
    for group in LAYERS:
        row=flow[group]
        independent=manufacture[group]
        np.testing.assert_allclose(row['cov'],independent['cov'],rtol=0.,atol=stats.COV_TOL)
        require(abs(row['pq']-independent['pq'])<=stats.COV_TOL and
                all(abs(v-independent['price'][k])<=stats.COV_TOL for k,v in row['price'].items()),
                'Independent quantity accounting')
        result[group]={k:row[k] for k in ('cov','pq','price','quantity')}
        result[group]['production']=independent['quantity']
    result['leave_one_out']={}
    for group in LAYERS[:2]:
        row=flow['leave_one_out'][group]
        result['leave_one_out'][group]=dict(same_pq=row['pq']['same'],
            **{k:{name:r['same'] for name,r in row[k].items()} for k in ('price','quantity')},
            production={name:r['same'] for name,r in manufacture['leave_one_out'][group]['quantity'].items()})
    return result


def project(base,root):
    stamp=signature()
    market,_=titles.inputs(root)
    truth,_=advance.trace.load(root)
    titles.joint.stock._survey(base,truth)
    data=gather(base,root)
    private={}
    for arm,y in data.items():
        private[arm]=[stats.decompose(market[arm],y['price'],y[k]) for k in ('quantity','production')]
    body=dict(id=672,source=stamp,panels={arm:compact(*v) for arm,v in private.items()})
    verify(body)
    # All component pairs and delete-one stability extrema stay in the private workspace.
    path=root/'covariance672.json'
    if not path.exists():
        write_json(path,private)
    require(read(path)==private,'Exact repetition of the private diagnosis')
    return body


def verify(body):
    titles.verify(read(titles.PUBLIC))
    require(body['id']==read(REG)['id']==672 and body['source']==signature()
            and set(body['panels'])==set(ARMS),'Same signed arms')
    base=read(titles.joint.PUBLIC)
    signs=dict(D=base['baseline'],S=base['revised'],A=read(advance.PUBLIC)['assessment'],
               A0=read(titles.revoke.PUBLIC)['assessment'])
    for arm,a in body['panels'].items():
        for group in LAYERS:
            r=a[group]
            cov=np.array(r['cov'])
            require(cov.shape==(2,2) and np.isfinite(cov).all() and
                    np.linalg.eigvalsh(cov).min()>=-stats.COV_TOL and
                    set(r['quantity'])=={'flex','picked',*split.TITLES,'prior_stock_change','storage_loss_change'}
                    and set(r['production'])=={'batch','unassigned'},'Registered variance accounts')
            require(cov[0,1]==cov[1,0]==r['pq'] and set(r['price'])==set(price.NAMES)|{'price_row_residual'},
                    'Price and output covariance in level-free units')
            tol=stats.bounds(cov)
            for name in ('price','quantity','production'):
                require(abs(sum(r[name].values())-r['pq'])<=tol['price' if name=='price' else 'quantity'],
                        'Separate accounts, same covariance')
            if group!='mixed':
                loo=a['leave_one_out'][group]
                vals=[loo['same_pq']]
                for k in ('price','quantity','production'):
                    require(set(loo[k])==set(r[k]),'Matched stability tests')
                    vals.extend(loo[k].values())
                require(all(type(y) is int and 0<=y<=22 for y in vals),'Delete one target, retain 21')
        np.testing.assert_allclose(np.array(a['between']['cov'])+a['within']['cov'],a['mixed']['cov'],
                                   atol=stats.COV_TOL,rtol=0.)
        for kind in ('price','quantity','production'):
            for k,v in a['mixed'][kind].items():
                require(abs(v-a['between'][kind][k]-a['within'][kind][k])<=stats.COV_TOL,
                        'Each contribution obeys total covariance')
        v=a['between']['pq']
        require(int(v>advance.EPS)-int(v< -advance.EPS)==signs[arm]['pq_sign'],'Same mean sign')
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
