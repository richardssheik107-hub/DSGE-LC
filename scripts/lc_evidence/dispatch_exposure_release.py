"""#714. Bind all original openings to two signs of the exposure check."""
from pathlib import Path
import argparse
import numpy as np
from . import dispatch_exposure_solve as solve, dispatch_exposure_review as second
from .record import ROOT, require, digest, read, write_json, fingerprints
from .dispatch_renew_release import canonical

REG=solve.REG
PUBLIC=ROOT/'docs/validation/lc_evidence_dispatch_exposure_20261228.json'
FILES=list(dict.fromkeys([*second.FILES,Path(__file__).resolve(),Path(__file__).with_name('dispatch_renew_release.py')]))


def signature():
    return canonical(fingerprints(FILES))


def audit(row,k):
    if 'error' in row:
        require(row['passed'] is False and type(row['error']) is str,'Retain every exception')
        return
    c=row['checks']
    signs=c['signs']
    require(len(signs)==2 and 1<=len(row['trace'])<=19 and row['trace'][0]['alpha']==0. and
            all(b['merit']<a['merit'] and b['alpha'] in [2.**(-j) for j in range(11)]
                for a,b in zip(row['trace'][:-1],row['trace'][1:],strict=True)),'Original descent')
    for s,sign in zip(signs,(2*k+1,2*k),strict=True):
        solve.testing._sign(s,sign)
    require(c['limit']==max(v['limit'] for v in signs) and
            c['edges']==sum(v['branches'] for v in signs)==18720 and
            c['failed']==sorted({n for v in signs for n in v['failed']}) and
            c['bad']==sorted({n for v in signs for n in v['bad']}) and
            c['passed']==all(v['passed'] for v in signs) and
            row['passed']==(c['passed'] and row['trace'][-1]['limit']<=solve.TOL),'Both signs and final verdict')


def review(root):
    stamp=fingerprints(solve.FILES)
    items={}
    for k in range(8):
        path=root/'runs714'/f'lane{k}'
        require(path.resolve()==root.resolve()/'runs714'/f'lane{k}','Original exposure roster')
        a,b=[],[]
        for day in solve.DAYS:
            folder=path/day
            header=read(folder/'registration.json')
            seal=header['original']
            limits=header['limits']
            require(header==solve.head(stamp,seal,limits) and 0.<limits['old']<limits['new'] and
                    seal['day']==day and seal['sign']==2*k+1 and seal['pair']==k and
                    seal['id']==607 and seal['arm']=='both' and seal['rule']==solve.inputs.RULE and
                    seal['layer'] in (1,2),'Exact dated starting tree')
            row=read(folder/'trial.json')
            require(read(folder/'review.json')==solve.receipt(folder,row),'Stored B review')
            audit(row,k)
            if 'sha' in row:
                require(digest(folder/'final.npz')==row['sha'],'Original policy payload')
            a.append(digest(folder/'trial.json'))
            b.append(digest(folder/'review.json'))
            items[day,k]=folder,header,row
        for name,hashes,edition in [('index',a,'A'),('review',b,'B')]:
            expected=dict(id=714,lane=k,edition=edition,records=hashes)
            if edition=='B':
                expected['source']=fingerprints(second.FILES)
            require(read(path/(name+'.json'))==expected,'Complete signed lane')
    require(len(items)==176,'All trees')
    return items


def summarize(items):
    valid=[r for _,_,r in items.values() if 'sha' in r]
    limits=[h['limits'] for _,h,_ in items.values()]
    require(all(item==limits[0] for item in limits),'Identical exposure limits')
    return dict(attempts=len(items),passed=sum(int(r['passed']) for r in valid),
                exceptions=len(items)-len(valid),edges=sum(r['checks']['edges'] for r in valid),
                largest=max((r['checks']['limit'] for r in valid),default=0.),
                solver=max((r['trace'][-1]['limit'] for r in valid),default=0.),
                steps=max((len(r['trace'])-1 for r in valid),default=0),limits=limits[0],
                failed=sorted({k for r in valid for k in (*r['checks']['failed'],*r['checks']['bad'])}))


def project(base,root):
    stamp=signature()
    items=review(root)
    checked=set()
    for day,k,j,t,(x,v),seal,r,key in solve.inputs.stream(base,root,'B',0,1):
        folder,h,row=items[day,k]
        with solve.model.installed(t,'both'),solve.rule.installed(t) as sizes:
            require(h['original']==seal and h['limits']==sizes,'Rebuild original opening and dynamic allowance')
            if 'sha' in row:
                X,V=solve.load(folder,row['sha'])
                np.testing.assert_array_equal(X[0],x[0])
        checked.add((day,k))
    require(checked==set(items),'Restored all D opening states')
    result=dict(id=714,source=stamp,summary=summarize(items))
    verify(result)
    return result


def verify(data):
    p=read(REG)
    r=data['summary']
    sizes=solve.rule.live_limits.sizes()
    factor=sizes['near','max']/sizes['near','median']
    require(data['id']==p['id']==714 and data['source']==signature() and p['tol']==solve.TOL and
            p['depth']==4 and p['iterations']==18 and p['internal']==1.e-10 and
            abs(r['limits']['new']/r['limits']['old']-factor)<1.e-12 and
            0.<r['limits']['old']<r['limits']['new'] and r['attempts']==176 and
            0<=r['steps']<=18 and 0<=r['passed']<=176-r['exceptions']<=176 and
            r['edges']==18720*(176-r['exceptions']) and min(r['largest'],r['solver'])>=0. and
            np.isfinite([r['largest'],r['solver']]).all(),'Original pre-window levels and entire roster')
    if r['passed']==176:
        require(not r['failed'] and max(r['largest'],r['solver'])<=p['tol'],'Full gate')
    return canonical(data)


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
