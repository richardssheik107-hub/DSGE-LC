"""#664. Matched audit of every announced tree, including all pre-exercise rows."""
import argparse
from pathlib import Path
import numpy as np
from . import live_tree as _factory
from . import dispatch_advance_solve as solve
from .record import ROOT, digest, read, write_json, require, fingerprints

PUBLIC=ROOT/'docs/validation/lc_evidence_dispatch_advance_20261228.json'
source=solve.source
s=solve.s
DAYS=source.DAYS
FILES=list(dict.fromkeys([*solve.FILES,Path(__file__).resolve()]))


def signature():
    return source.hash_object(fingerprints(FILES))


def validate(num,folder,head,j):
    announced=num==664
    depth=4 if announced else 4-j
    n=8**j
    trial=read(folder/'trial.json')
    audit=solve.receipt(folder,head,depth)
    require((('sha' in trial)!=('error' in trial)) and type(audit['passed']) is bool
            and trial['trace'][0]==dict(alpha=0.,**head['first']),'One trial at registered state')
    if 'error' in trial:
        require(not audit['passed'] and audit['error']==trial['error'],'Retained failure')
        return trial,audit
    c=audit['counts']
    parents=(4096-n)//7
    require(c['roots']==n and c['terminal_nodes']==16384 and c['nodes']==4*(parents+4096)-2*n
            and c['edges']==parents*32 and c['depth']==4-j and c['leaves']==4096
            and c['parents']==parents and c['signed_parents']==2*parents,'All signed suffixes')
    fields=['raw','scaled','ledger','transition','leaf_raw','leaf_scaled','dispatch_order']
    if announced:
        prior=(n-1)//7
        require(audit['early']==dict(roots=1,depth=j,parents=prior,signed_parents=2*prior,
                edges=32*prior,leaves=n) and c['option_endpoints']==2*n and c['option_edges']==32*n
                and set(audit['choice'])=={'lower','interior','upper'} and sum(audit['choice'].values())==n
                and all(type(z) is int and z>=0 for z in audit['choice'].values()),'Prefix and option census')
        fields.extend(['advance_order_raw','advance_order_scaled','advance_multiplier',
                       'advance_stationarity','advance_allocation','defer_kkt','defer_reversal'])
    else:
        fields.append('revoke_booked_delivery')
    hi,lo=audit['maxima'],audit['minima']
    require(all(k in hi for k in fields) and all(k in lo for k in
            ('strict','collateral','debt_W','debt_I','wealth')) and min(hi.values())>=0.
            and np.isfinite([*hi.values(),*lo.values()]).all(),'Audited fields')
    failed={k:v for k,v in hi.items() if v>s.limit(k)}
    bad={k:v for k,v in lo.items() if v<=0.}
    require((audit['failed'],audit['bad'])==(failed,bad) and audit['limit']==trial['trace'][-1]['limit']
            and audit['passed']==(not failed and not bad and audit['limit']<=s.TOL),'Same verdict')
    return trial,audit


def review_panel(root,num,files,parents,relation):
    require(num in (664,666) and not root.resolve().is_relative_to(ROOT),'Private verified archive')
    stamp=fingerprints(files)
    rows={}
    for k in range(solve.PARTS):
        location=root/f'runs{num}'/f'lane{k}'
        receipts=[]
        records=[]
        for d in DAYS:
            source_dir,origin,_,old=parents[d,k]
            path=location/d
            head=read(path/'registration.json')
            require(old['passed'] and head['parent']==origin['parent'] and head['sha256_lf']==stamp
                    and head['id']==num and head[relation]==digest(source_dir/'review.json'),
                    'Paired solutions, same registered date and shock')
            trial,audit=validate(num,path,head,head['parent']['layer'])
            rows[d,k]=path,head,trial,audit
            records.append(digest(path/'audit.json'))
            receipts.append(digest(path/'review.json'))
        require(read(location/'index.json')==dict(id=num,lane=k,sha256_lf=stamp,records=records)
                and read(location/'review.json')==dict(index=digest(location/'index.json'),receipts=receipts),
                'Ordered lane and reviews')
    require(len(rows)==176 and stamp==fingerprints(files),'Unchanged complete experiment')
    return rows


def review(root):
    ref=read(source.PUBLIC)
    source.verify(ref)
    earlier=source.review(root)
    require(source.tally(earlier)==ref['summary'],'Same signed surprise archive')
    return review_panel(root,664,solve.FILES,earlier,'surprise')


def tally(rows):
    passed=sum(a['passed'] for _,_,_,a in rows.values())
    valid=[a for _,_,_,a in rows.values() if 'limit' in a]
    choice=None
    if passed==176 and 'choice' in valid[0]:
        choice={k:sum(a['choice'][k] for a in valid) for k in ('lower','interior','upper')}
    return dict(attempts=len(rows),passed=passed,numerical_errors=len(rows)-len(valid),choice=choice,
                targets=sum(a['counts']['roots'] for a in valid),
                edges=sum(a['counts']['edges']+a.get('early',{}).get('edges',0) for a in valid),
                terminal_checks=sum(a['counts']['terminal_nodes'] for a in valid),
                max_steps=max(len(u['trace'])-1 for _,_,u,_ in rows.values()),
                internal=sum(a['limit']<=1.e-10 for a in valid),
                worst_residual=max((a['limit'] for a in valid),default=None),
                worst_check=max((max(a['maxima'].values()) for a in valid),default=None),
                strict_min=min((min(a['minima'].values()) for a in valid),default=None),
                failed_checks=sorted({k for a in valid for k in (*a['bad'],*a['failed'])}))


def check(summary,num):
    a=summary
    require(a['attempts']==176 and 0<=a['internal']<=176 and 0<=a['max_steps']<=18 and
            0<=a['passed']<=176-a['numerical_errors']<=176,'Complete sample accounting')
    if a['passed']<176:
        n=176-a['numerical_errors']
        deep,rem=divmod(a['targets']-8*n,56)
        require(a['internal']<=n and rem==0 and max(0,n-168)<=deep<=min(n,8)
                and a['terminal_checks']==n*16384 and
                a['edges']==(32*585*n if num==664 else 32*((4096*n-a['targets'])//7)),
                'All attempted and measured panels retained')
    if a['passed']==176:
        require(a['targets']==1856 and a['edges']==(32*585*176 if num==664 else 32*((4096*176-1856)//7))
                and a['terminal_checks']==4*4096*176 and not a['failed_checks']
                and 0<=a['worst_residual']<=s.TOL and 0<=a['worst_check']<=s.TOL
                and np.isfinite(a['strict_min']) and a['strict_min']>0.,'Complete admissible panel')
    if num==664 and a['passed']==176:
        c=a['choice']
        require(set(c)=={'lower','interior','upper'} and sum(c.values())==1856
                and all(type(v) is int and v>=0 for v in c.values()),'All announced choices')
    else:
        require(a['choice'] is None,'No partial comparison')


def stream(base,root,rows):
    stamp=fingerprints(solve.FILES)
    old=fingerprints(s.FILES)
    for d,k,j,t,(x,v),seal in s.inputs.generate(base,root,s.RULE,'B',0,1):
        folder,head,trial,audit=rows[d,k]
        with solve.model.prior.model.installed(t,'both'):
            prob,record=solve.create(root,d,k,j,t,x,v,seal,stamp,old)
            require(head==record,'Replay registered opening')
            tree=None
            if 'sha' in trial:
                tree=solve.load(folder,trial['sha'],prob)
                np.testing.assert_array_equal(tree[0][0],x[0])
            yield d,k,j,t,x,v,prob,tree


def project(base,root):
    stamp=signature()
    rows=review(root)
    require(sum(1 for _ in stream(base,root,rows))==176,'All openings verified')
    body=dict(id=664,source=stamp,summary=tally(rows))
    verify(body)
    return body


def verify(body):
    old=read(source.PUBLIC)
    source.verify(old)
    require(old['summary']['passed']==176 and body['source']==signature() and body['id']==664,
            'Signed announced series')
    check(body['summary'],664)
    return source.hash_object(body)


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
