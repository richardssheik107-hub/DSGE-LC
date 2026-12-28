"""#689. Verify both one-date plan experiments and every independent review."""
import argparse
from pathlib import Path
import numpy as np
from . import live_tree as _factory
from . import dispatch_contingent_solve as solve, dispatch_advance_release as advance
from .record import ROOT, require, read, digest, write_json, fingerprints

PUBLIC=ROOT/'docs/validation/lc_evidence_dispatch_contingent_20261228.json'
FILES=list(dict.fromkeys([*solve.FILES,*advance.FILES,Path(__file__).resolve()]))
DAYS=solve.DAYS
ARMS=solve.ARMS
TOL=solve.s.TOL
hash_object=advance.source.hash_object


def signature():
    return hash_object(fingerprints(FILES))


def check_case(folder,head):
    j=head['parent']['layer']
    n=8**j
    trial=read(folder/'trial.json')
    audit=solve.baseline.receipt(folder,head)
    require(type(audit['passed']) is bool and (('sha' in trial)!=('error' in trial))
            and trial['trace'][0]==dict(alpha=0.,**head['first']) and 0<=head['nesting']<=1.e-11,
            'One original D attempt and no target edits')
    if 'error' in trial:
        require(not audit['passed'] and trial['error']==audit['error'],'Retained numerical failure')
        return trial,audit
    c=audit['counts']
    before=(n-1)//7
    remaining=(4096-n)//7
    require(c['roots']==n and c['terminal_nodes']==16384 and c['nodes']==4*(remaining+4096)-2*n
            and c['edges']==remaining*32 and c['depth']==4-j and c['leaves']==4096
            and c['parents']==remaining and c['signed_parents']==2*remaining and
            audit['early']==dict(roots=1,depth=j,parents=before,signed_parents=2*before,
                                 edges=32*before,leaves=n),'Unabridged original signed tree')
    hi,lo=audit['maxima'],audit['minima']
    require({'raw','scaled','ledger','transition','leaf_raw','leaf_scaled','dispatch_order',
             'menu_plan_raw','menu_plan_scaled','menu_allocation'}<=set(hi) and
            {'strict','collateral','debt_W','debt_I','wealth','menu_plan'}<=set(lo)
            and min(hi.values())>=0. and np.isfinite([*hi.values(),*lo.values()]).all(),
            'Original and contingent checks')
    failed={k:v for k,v in hi.items() if v>solve.limit(k)}
    bad={k:v for k,v in lo.items() if v<=0.}
    require((audit['failed'],audit['bad'])==(failed,bad) and audit['limit']==trial['trace'][-1]['limit']
            and audit['passed']==(not failed and not bad and audit['limit']<=TOL),'Same case verdict')
    return trial,audit


def review(root,arm,earlier):
    require(arm in ARMS and not root.resolve().is_relative_to(ROOT),'Private plan arm')
    stamp=fingerprints(solve.FILES)
    rows={}
    for k in range(8):
        directory=root/'runs689'/arm/f'lane{k}'
        receipts=[]
        records=[]
        for day in DAYS:
            folder=directory/day
            original=earlier[day,k][1]['parent']
            h=read(folder/'registration.json')
            require(h['id']==689 and h['parent']==original and h['sha256_lf']==stamp
                    and h['arm']==arm and original['day']==day and original['pair']==k,
                    'Same order, opening and D parent')
            trial,audit=check_case(folder,h)
            rows[day,k]=folder,h,trial,audit
            receipts.append(digest(folder/'review.json'))
            records.append(digest(folder/'audit.json'))
        require(read(directory/'index.json')==dict(id=689,lane=k,sha256_lf=stamp,records=records)
                and read(directory/'review.json')==dict(index=digest(directory/'index.json'),receipts=receipts),
                'Ordered lane and reviews')
    require(len(rows)==176 and stamp==fingerprints(solve.FILES),'Frozen experiment')
    return rows


def validate(summary):
    n=summary['attempts']-summary['numerical_errors']
    deep,rem=divmod(summary['targets']-8*n,56)
    require(summary['attempts']==176 and 0<=summary['internal']<=n and 0<=summary['max_steps']<=18
            and 0<=summary['passed']<=n<=176 and rem==0 and max(0,n-168)<=deep<=min(n,8)
            and summary['edges']==32*585*n and summary['terminal_checks']==16384*n
            and summary['choice'] is None,'Every opening and complete case count')
    if summary['passed']==176:
        require(not summary['failed_checks'] and 0<=summary['worst_residual']<=TOL
                and 0<=summary['worst_check']<=TOL and np.isfinite(summary['strict_min'])
                and summary['strict_min']>0.,'All original restrictions')
    else:
        require(summary['numerical_errors'] or summary['failed_checks'] or summary['worst_residual']>TOL,
                'Retain the reason for each failed arm')


def project(base,root):
    stamp=signature()
    earlier=advance.source.review(root)
    require(advance.source.tally(earlier)==read(advance.source.PUBLIC)['summary'],'Original D source receipts')
    summaries={a:advance.tally(review(root,a,earlier)) for a in ARMS}
    result=dict(id=689,source=stamp,panels=summaries)
    verify(result)
    return result


def verify(body):
    advance.source.verify(read(advance.source.PUBLIC))
    require(body['id']==solve.PLAN['id']==689 and body['source']==signature() and
            set(body['panels'])==set(ARMS),'Two separate contingent schedules')
    for result in body['panels'].values():
        validate(result)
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
