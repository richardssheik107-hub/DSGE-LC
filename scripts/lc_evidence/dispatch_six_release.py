"""#627–628. Verify every registered depth-six receipt before reducing it for release."""
import argparse
from collections import Counter
from pathlib import Path
import numpy as np
from . import (dispatch_roll_six as child, dispatch_six_replay as replay,
               dispatch_release as previous)
from .record import ROOT, digest, fingerprints, require, read, write_json

six=child.six
review=six.review
PUBLIC=ROOT/'docs/validation/lc_evidence_dispatch_six_20261228.json'
FILES=list(dict.fromkeys([*child.FILES,*replay.FILES,*previous.FILES,
                          previous.PUBLIC,Path(__file__).resolve()]))
ARMS=six.P['arms']
ROWS=review.rows.GROUPS


def code():
    signatures=fingerprints(FILES)
    return dict(files=len(signatures),sha256_lf=previous.hash_object(signatures))


def margins_check(chk):
    require(type(chk['sign']) is int and type(chk['branches']) is int and
            chk['branches']==six.EDGES and type(chk['passed']) is bool and
            np.isfinite(chk['limit']) and chk['limit']>=0.,'Integer branches and finite norm')
    margins=chk['margins']
    require(len(margins)==7,'Each signed tree has seven dated margin rows')
    for j,row in enumerate(margins):
        require(set(row)=={'month','n','net','gross','min_debt','binding','over','nonpositive','zero'}
                and all(type(row[k]) is int for k in ('month','n')) and
                (row['month'],row['n'])==(j,8**j) and
                all(np.isfinite(v) for v in row.values()) and
                all(type(row[k]) is int and 0<=row[k]<=8**j for k in
                    ('zero','binding','nonpositive','over')),'Full finite layer census')
    a,b=chk['maxima'],chk['minima']
    require({'budget','resources','settlement','raw','scaled'}<=set(a)
            and {'collateral','strict','wealth'}<=set(b) and
            all(np.isfinite(v) and v>=0. for v in a.values()) and
            all(np.isfinite(v) for v in b.values()),'Signed diagnostic inputs')
    aliases=child.guard.prior.STATE_ROWS
    limit=child.guard.screen.ck.threshold
    require(chk['failed']=={k:v for k,v in a.items() if v>limit(aliases.get(k,k))} and
            chk['bad']=={k:v for k,v in b.items() if v<=0.},'Derived checks')


def trace_record(folder,header,start):
    record=six.signed(folder,header)
    trial=read(folder/'trial.json')
    six.trace(trial)
    kernel=read(folder/'kernel.json')
    counts=kernel['counts']
    steps=len(trial['trace'])-1
    require(kernel['workers']==counts['workers'] in range(1,9)
            and steps<=counts['updates']<=steps+1,'Consistent update count')
    if counts['updates']:
        require(counts['parity_blocks']==12 and counts['shared_bytes']>0,'Audited first elimination')
    result=dict(steps=steps,full=sum(x['alpha']==1. for x in trial['trace'][1:]),
                parity=counts['parity_blocks'],passed=record['passed'])
    if 'error' in trial:
        require(not record['passed'] and record['error']==trial['error'],'Signed numerical failure')
        return result,record,None
    require(review.check_pair(record['checks'],0,six.EDGES)==record['passed'],'Two verified signs')
    checks=record['checks']
    require(checks[0]['limit']==trial['trace'][-1]['limit'],'Same measured final residual')
    for chk in checks:
        margins_check(chk)
        ok=(not chk['failed'] and not chk['bad'] and
            chk['limit']<=child.guard.screen.ck.threshold('raw') and
            all(not u['nonpositive'] and not u['over'] for u in chk['margins']))
        require(chk['passed']==ok,'Full inequalities, native and scaled tolerance')
    x,v=six.load(folder/'tree.npz',trial['sha'])
    np.testing.assert_array_equal(x[0],start)
    result['limit']=max(chk['limit'] for chk in checks)
    return result,record,(x,v)


def stats(rows):
    passed=[r for r in rows if r['passed']]
    return dict(attempted=len(rows),accepted=len(passed),audited=sum('limit' in r for r in rows),
                steps={str(k):v for k,v in sorted(Counter(r['steps'] for r in rows).items())},
                full=sum(r['full'] for r in rows),parity=sum(r['parity'] for r in rows),
                peak=max((r['limit'] for r in passed),default=None))


def contrast(old,new):
    require(review.check_pair(old,0),'Original root accepted')
    accepted=review.check_pair(new,0)
    detail=review.rows.summarize([new])
    result={'stage':'consistent' if accepted else 'root_rejected'}
    for s in ('raw','scaled'):
        original,renewed=(np.array([k[s+'_rows'] for k in z]) for z in (old,new))
        require(original.shape==renewed.shape==(2,32),'Both sets of submitted equations')
        unchanged=(*ROWS['static'],*ROWS['capacity'])
        np.testing.assert_array_equal(original[:,unchanged],renewed[:,unchanged])
        values=np.max(abs(renewed),axis=0)
        peak=float(max(values))
        require(peak==detail[s]['peak_abs'],'Full row norms')
        result[s]=dict(peak=peak,original=float(np.max(abs(original))),
                       change=float(np.max(abs(renewed-original))),
                       rows=np.flatnonzero(values==peak).tolist(),
                       groups={k:v['peak_abs'] for k,v in detail[s]['groups'].items()})
    return result


def history(root,arm,head):
    record=read(root/'roll_review.json')
    require(record['sha256_lf']==fingerprints(review.FILES),'Bound prior comparison')
    pos=head['position']
    a=root/'runs618'/arm/'pair0'
    b=root/'runs619'/arm/f'position{pos}'
    for folder,receipt in [(a,f'roll_{arm}_0'),(b,f'long_{arm}_{pos}')]:
        require(record['receipts'][receipt]==digest(folder/'review.json') and
                read(folder/'review.json')['index']==digest(folder/'index.json'),
                'Signed earlier roller')
    day=head['day']
    item=read(a/'index.json')['entries'][pos]
    require(item['day']==day and item['sha']==digest(a/day/'audit.json') and
            head['reference']==digest(b/'review.json'),'Same opening and pair')
    four=read(a/day/'audit.json')
    five=read(b/'index.json')['record']
    for z,deep in [(four,False),(five,True)]:
        review.adjudicate(z,0,deep)
        require(z['stage']=='root_rejected','Reproduce earlier renewal classification')
    return dict(four=contrast(four['four'],four['renewed']),five=contrast(five['five'],five['renewed']))


def roots(base,root,arm):
    records,snapshots,order=[],[],[]
    for rank in range(7):
        t,key,seed,head=six.prepare(base,root,arm,rank,'B')
        del seed
        folder=root/'runs627'/arm/f'rank{rank}'
        result,record,tree=trace_record(folder,head,t.s[None])
        require(result['passed'],'Complete paired d6 study')
        with six.d5.model.installed(t,arm):
            require(six.d5.snapshot(t,*tree,key)==record['after'],'Same conditional statistics')
        records.append(result)
        order.append(head['position'])
        snapshots.append((head['before']['mean'],record['after']['mean']))
        if rank==0:
            opening=tree[0][1].copy()
            warm=tree[1][1].copy()
            earlier=history(root,arm,head)
        del tree
        print('verified root',arm,rank,flush=True)
    require(sorted(order)==list(range(7)),'Each matched opening exactly once')
    s=np.array(snapshots)
    require(s.shape==(7,2,4) and np.isfinite(s).all(),'Two depths of matched moments')
    direction=np.sign(s)*(abs(s)>1.e-10)
    changes=dict(switches=(direction[:,0]!=direction[:,1]).sum(0).tolist(),
                 draws=(direction[:,:,2]<0).sum(0).tolist(),
                 max_abs=np.max(abs(s[:,1]-s[:,0]),axis=0).tolist())
    return order,opening,warm,dict(parent=stats(records),changes=changes,renewals=earlier)


def successors(root,arm,pos,opening,warm,signed):
    head=dict(id=628,arm=arm,position=pos,origin=digest(root/'runs627'/arm/'rank0'/'review.json'),
              sha256_lf=fingerprints(child.FILES))
    require(head==signed['meta'] and len(signed['receipts'])==8,'Frozen corrected parent')
    trials=[]
    updated=0
    for k in range(8):
        sub=root/'runs628'/arm/f'child{k}'
        require(digest(sub/'review.json')==signed['receipts'][k],'Bound successor')
        trial,_,tree=trace_record(sub,dict(head,child=k),opening[k:k+1])
        trials.append(trial)
        if trial['passed']:
            updated+=int(not np.array_equal(warm[k],tree[1][0][0]))
        del tree
    info=stats(trials)
    require(info['accepted']==signed['accepted'],'Same eligible continuations')
    info.update(changed=updated)
    if info['accepted']!=8:
        require(signed['stage']=='child_rejected' and 'renewed' not in signed,'No partial reroll')
        return info,dict(stage='child_rejected')
    comparison=contrast(signed['original'],signed['renewed'])
    require(comparison['stage']==signed['stage'] and
            signed['detail']==review.rows.summarize([signed['renewed']]),'Signed renewal comparison')
    return info,comparison


def project(base,root):
    require(base.is_dir() and root.is_dir() and not root.resolve().is_relative_to(ROOT),
            'Existing authorized inputs')
    stamp=code()
    previous.verify(read(previous.PUBLIC))
    require((root/'roll628.json').is_file(),'Only after complete renewal')
    signed=read(root/'roll628.json')
    require(set(signed)==set(ARMS),'Both signed arms')
    order=None
    arms={}
    for arm in ARMS:
        for edition in ('A','B'):
            require(child.reconcile(base,root,arm,edition)==signed[arm],
                    'Recomputed renewal from the same signed successor states')
        rank,opening,warm,results=roots(base,root,arm)
        require(order is None or order==rank,'Same anchors across specifications')
        order=rank
        new,renewal=successors(root,arm,rank[0],opening,warm,signed[arm])
        results['children']=new
        results['renewals']['six']=renewal
        arms[arm]=results
    require(code()==stamp,'One registered method')
    return dict(id=628,source=stamp,design=dict(rule=six.P['rule'],pair=0,edges=six.EDGES,
                signs=2,threshold=review.rows.THRESHOLD),arms=arms)


def verify(data):
    require(data['id']==628 and data['source']==code() and set(data['arms'])==set(ARMS) and
            data['design']==dict(rule='i1_near',pair=0,edges=599184,signs=2,threshold=1.e-8),
            'Portable source and design')
    for entry in data['arms'].values():
        for key,n in [('parent',7),('children',8)]:
            info=entry[key]
            require(info['attempted']==sum(info['steps'].values())==n and
                    0<=info['accepted']<=info['audited']<=n and
                    0<=info['full']<=sum(int(j)*k for j,k in info['steps'].items())
                    and 0<=info['parity']<=12*n,'Paired coverage')
            if info['accepted']:
                require(0<=info['peak']<=child.guard.screen.ck.threshold('raw'),'Accepted residuals')
        require(entry['parent']['accepted']==7 and
                0<=entry['children']['changed']<=entry['children']['accepted'],'Paired observations')
        change=entry['changes']
        require(len(change['draws'])==2 and len(change['switches'])==len(change['max_abs'])==4 and
                all(0<=v<=7 for v in change['draws']+change['switches']) and
                all(0<=v<np.inf for v in change['max_abs']),'Same-pair moments')
        require(set(entry['renewals'])=={'four','five','six'},'Every renewal outcome')
        for depth,rec in entry['renewals'].items():
            if depth=='six' and entry['children']['accepted']<8:
                require(rec==dict(stage='child_rejected'),'Do not report an incomplete comparison')
                continue
            require(rec['stage'] in ('consistent','root_rejected'),'Complete diagnosis')
            for key in ('raw','scaled'):
                z=rec[key]
                require(z['rows'] and set(z['groups'])==set(ROWS) and
                        max(z['groups'].values())==z['peak'] and all(j in range(32) for j in z['rows'])
                        and all(z['groups'][k]==z['peak'] for k,index in ROWS.items()
                                if set(z['rows'])&set(index)),'Dominant equation group')
                if z['peak']>data['design']['threshold']:
                    require(rec['stage']=='root_rejected','An excessive row cannot pass')
    return previous.hash_object(data)


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('--base',type=Path)
    cli.add_argument('--private',type=Path)
    cli.add_argument('--publish',action='store_true')
    args=cli.parse_args()
    require(bool(args.base)==bool(args.private),'Both authorized directories')
    obj=project(args.base,args.private) if args.private else None
    if args.publish:
        require(obj is not None,'Private checks before publication')
        verify(obj)
        write_json(PUBLIC,obj)
    published=read(PUBLIC)
    if obj is not None:
        require(obj==published,'Reconstructed aggregate')
    print('Authorized recomputation' if obj else 'Public cross-checks',verify(published))
