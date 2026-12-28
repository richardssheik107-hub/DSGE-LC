"""#659. Reconcile 176 original instance identities, controls and A/B verdicts."""
import argparse
from pathlib import Path
import numpy as np
# Load the shared empirical factory before descending through the long audit chain.
from . import live_tree as _factory
from . import dispatch_defer_signal as signal, dispatch_defer_solve as solve
from .record import ROOT, read, require, write_json, digest, fingerprints

PUBLIC=ROOT/'docs/validation/lc_evidence_dispatch_defer_20261228.json'
FILES=list(dict.fromkeys([*signal.FILES,signal.PUBLIC,*solve.FILES,Path(__file__).resolve()]))
hash_object=signal.hash_object
DAYS=solve.inputs.market.DATES


def signature():
    return hash_object(fingerprints(FILES))


def check(audit,trial,header):
    depth=4-header['parent']['layer']
    n=8**(4-depth)
    require((('sha' in trial)!=('error' in trial)) and trial['trace'][0]==dict(alpha=0.,**header['first'])
            and 0.<=header['nested']<=1.e-11 and type(audit['passed']) is bool,'One attempt, exact provenance')
    solve.check_trace(trial['trace'],depth)
    if 'error' in trial:
        require(not audit['passed'] and trial['error']==audit['error'],'Retain numerical failures')
        return
    leaves=4096
    parents=(leaves-n)//7
    maximum,minimum=audit['maxima'],audit['minima']
    require(audit['branches']==dict(roots=n,depth=depth,parents=parents,signed_parents=2*parents,
                edges=32*parents,leaves=leaves) and audit['counts']['terminal_nodes']==4*leaves
            and audit['counts']['nodes']==4*(parents+leaves)-2*n
            and set(audit['choice'])=={'lower','interior','upper'} and sum(audit['choice'].values())==n
            and all(type(k) is int and k>=0 for k in audit['choice'].values()),'Complete signed census')
    require(all(k in maximum for k in ('raw','scaled','transition','defer_kkt','defer_kkt_scaled',
             'ledger','defer_gate','defer_reversal','dispatch_queue','dispatch_order','defer_derivative'))
            and all(k in minimum for k in ('strict','collateral','debt_W','debt_I','wealth'))
            and np.isfinite([*maximum.values(),*minimum.values()]).all() and min(maximum.values())>=0.,
            'Physical, derivative, finance and terminal checks')
    failed={k:u for k,u in maximum.items() if u>solve.limit(k)}
    bad={k:u for k,u in minimum.items() if u<=0.}
    require(audit['limit']==trial['trace'][-1]['limit'] and audit['failed']==failed and audit['bad']==bad
            and audit['passed']==(not bad and not failed and audit['limit']<=solve.TOL),
            'Independent verdict from original thresholds')


def review(root):
    require(not root.resolve().is_relative_to(ROOT),'Authorized private archive')
    directory=root/'runs659'
    stamp=fingerprints(solve.FILES)
    rows={}
    for k in range(solve.PARTS):
        folder=directory/f'lane{k}'
        records=[]
        reviews=[]
        for d in DAYS:
            path=folder/d
            head=read(path/'registration.json')
            info=head['parent']
            require(head['id']==659 and head['sha256_lf']==stamp and info['id']==607 and
                    (info['rule'],info['day'],info['arm'],info['pair'],info['sign'])==
                    (solve.RULE,d,'both',k,k*2+1) and info['layer'] in (1,2),'Ordered original case')
            trial=read(path/'trial.json')
            audit=solve.receipt(path,head)
            check(audit,trial,head)
            records.append(digest(path/'audit.json'))
            reviews.append(digest(path/'review.json'))
            rows[d,k]=(path,head,trial,audit)
        require(read(folder/'index.json')==dict(id=659,lane=k,sha256_lf=stamp,records=records)
                and read(folder/'review.json')==dict(index=digest(folder/'index.json'),receipts=reviews),
                'Lane fully reconciled')
    require(len(rows)==176 and stamp==fingerprints(solve.FILES),'Complete run on stable code')
    return rows


def tally(rows):
    outcomes=[a for _,_,_,a in rows.values()]
    measurements=[a for a in outcomes if 'limit' in a]
    choice=None
    passed=sum(a['passed'] for a in outcomes)
    if passed==176:
        choice={k:sum(a['choice'][k] for a in outcomes) for k in ('lower','interior','upper')}
    return dict(attempts=len(rows),passed=passed,numerical_errors=len(rows)-len(measurements),
        internal=sum(a['limit']<=1.e-10 for a in measurements),choice=choice,
        roots=sum(a['branches']['roots'] for a in measurements),
        edges=sum(a['branches']['edges'] for a in measurements),
        terminal_checks=sum(a['counts']['terminal_nodes'] for a in measurements),
        max_steps=max(len(trial['trace'])-1 for _,_,trial,_ in rows.values()),
        nesting=max(h['nested'] for _,h,_,_ in rows.values()),
        worst_residual=max((a['limit'] for a in measurements),default=None),
        worst_check=max((max(a['maxima'].values()) for a in measurements),default=None),
        strict_min=min((min(a['minima'].values()) for a in measurements),default=None),
        failed_checks=sorted({k for a in measurements for k in (*a['bad'],*a['failed'])}))


def project(base,root):
    stamp=signature()
    rows=review(root)
    # Generation authenticates every #571 and #607 parent with the B edition.
    for d,k,j,t,(x,v),seal in solve.inputs.generate(base,root,solve.RULE,'B',0,1):
        folder,head,trial,audit=rows[d,k]
        require(head['parent']==seal,'Match each receipt to the original dated tree')
        if 'sha' in trial:
            X,V=solve.load(folder,trial['sha'],4-j)
            np.testing.assert_array_equal(X[0],x[j])
    body=dict(id=659,source=stamp,summary=tally(rows))
    verify(body)
    return body


def verify(body):
    signal.verify(read(signal.PUBLIC))
    s=body['summary']
    require(body['id']==659 and body['source']==signature()
            and s['attempts']==176 and 0<=s['internal']<=176 and 0<=s['max_steps']<=18
            and 0<=s['nesting']<=1.e-11 and 0<=s['passed']<=176-s['numerical_errors']<=176,
            'All enrolled cases')
    if s['passed']==176:
        require(s['roots']==1856 and s['edges']==32*((4096*176-1856)//7)
                and s['terminal_checks']==4*4096*176 and not s['failed_checks']
                and 0<=s['worst_residual']<=solve.TOL and 0<=s['worst_check']<=solve.TOL
                and np.isfinite(s['strict_min']) and s['strict_min']>0.
                and set(s['choice'])=={'lower','interior','upper'} and sum(s['choice'].values())==1856
                and all(type(u) is int and u>=0 for u in s['choice'].values()),'Whole signed ensemble')
    else:
        require(s['choice'] is None,'No survivor sample')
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
