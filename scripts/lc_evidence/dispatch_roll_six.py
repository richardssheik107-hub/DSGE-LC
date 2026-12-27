"""#628. Renew d6 using only the new successors induced by the corrected d6 root."""
from pathlib import Path
import argparse
import numpy as np
from . import dispatch_six as six, dispatch_six_guard as guard
from .record import ROOT, read, digest, require, fingerprints, private_directory, write_json

REG=ROOT/'references/lc_evidence_dispatch_roll_six_20261227.json'
P=read(REG)
FILES=list(dict.fromkeys([*six.FILES,*guard.FILES,REG,Path(__file__).resolve()]))
roll=six.roll


def seed(v,k):
    require(type(k) is int and k in range(8) and len(v)==7,'One of eight d6 continuations')
    out=[]
    for j,item in enumerate(v[1:]):
        require(item.shape==(8**(j+1),32),'Complete control layer')
        out.append(item[k*8**j:(k+1)*8**j].copy())
    return out


def source(base,root,arm,edition):
    require(not root.resolve().is_relative_to(ROOT) and not root.resolve().is_relative_to(base.resolve()),
            'Independent authorized folder')
    t,key,_,head=six.prepare(base,root,arm,0,edition)
    directory=root/'runs627'/arm/'rank0'
    record=six.signed(directory,head)
    require(record['passed'] and all(read(root/'runs627'/a/'rank0'/'review.json')['passed']
            for a in P['arms']),'Both corrected high-cover roots signed')
    x,v=six.load(directory/'tree.npz',read(directory/'trial.json')['sha'])
    require(key['sign']==1 and head['rank']==P['rank']==0,'First pair at registered high cover')
    np.testing.assert_array_equal(t.s,x[0][0])
    return t,key,x,v,dict(id=628,arm=arm,position=head['position'],origin=digest(directory/'review.json'),
                          sha256_lf=fingerprints(FILES))


def check(t,folder,opening):
    trial=read(folder/'trial.json')
    six.trace(trial)
    require(('sha' in trial)!=('error' in trial),'One successor verdict')
    z=dict(trial=digest(folder/'trial.json'),kernel=digest(folder/'kernel.json'),passed=False)
    if 'error' in trial:
        z.update(error=trial['error'])
        return z
    x,v=six.load(folder/'tree.npz',trial['sha'])
    checks=guard.child(t,x,v,opening,1)
    require([a['sign'] for a in checks]==[1,0] and all(c['branches']==six.EDGES for c in checks)
            and checks[0]['limit']==trial['trace'][-1]['limit'],'Two signs and all levels')
    return dict(z,passed=all(c['passed'] for c in checks),checks=checks)


def run(base,root,arm,child,action,workers):
    require(arm in P['arms'] and type(child) is int and child in range(8),'Registered child')
    verify=action=='verify'
    t,_,x,v,header=source(base,root,arm,'B' if verify else 'A')
    folder=root/'runs628'/arm/f'child{child}'
    require(folder.resolve()==root.resolve()/'runs628'/arm/f'child{child}','Dedicated output')
    head=dict(header,child=child)
    if not verify and not folder.exists():
        write_json(private_directory(folder)/'registration.json',head)
    require(read(folder/'registration.json')==head,'Signed start')
    opening=x[1][child].copy()
    warm=seed(v,child)
    del x,v
    with six.d5.model.installed(t,arm):
        t.s=opening.copy()
        if not verify and not (folder/'trial.json').exists():
            with six.parallel.installed(t,base,arm,workers) as counts:
                six.correct(t,folder,warm)
            write_json(folder/'kernel.json',dict(workers=workers,counts=counts))
        result=check(t,folder,opening)
    require(header['sha256_lf']==fingerprints(FILES),'Stable program')
    if not verify and not (folder/'audit.json').exists():
        write_json(folder/'audit.json',result)
    require(read(folder/'audit.json')==result,'Independent reconstruction')
    if verify:
        if not (folder/'review.json').exists():
            write_json(folder/'review.json',dict(edition='B',source=digest(folder/'registration.json'),
                       audit=digest(folder/'audit.json'),passed=result['passed']))
        six.signed(folder,head)
    print('complete',arm,child,action,result['passed'],flush=True)


def reconcile(base,root,arm,edition):
    t,key,x,v,head=source(base,root,arm,edition)
    receipts,actions=[],[]
    for k in range(8):
        folder=root/'runs628'/arm/f'child{k}'
        r=six.signed(folder,dict(head,child=k))
        receipts.append(digest(folder/'review.json'))
        if r['passed']:
            tx,tv=six.load(folder/'tree.npz',read(folder/'trial.json')['sha'])
            np.testing.assert_array_equal(tx[0][0],x[1][k])
            actions.append(tv[0].copy())
            del tx,tv
    data=dict(meta=head,receipts=receipts,accepted=len(actions),stage='child_rejected')
    if len(actions)!=8:
        return data
    # This two-layer evaluator accepts a d4 or d5 prefix only. No leaf equations
    # are invoked here. Full d6 audits were completed before this calculation.
    with six.d5.model.installed(t,arm):
        old=roll.root_audit.roots(t,x[:6],v[:6],key)
        require(all(a['passed'] for a in old),'Original d6 root still passes')
        updated=[v[0],np.vstack(actions),*v[2:6]]
        revised=roll.root_audit.roots(t,x[:6],updated,key)
        detail=six.review.rows.summarize([revised])
        require(all(a['raw_rows'][j]==b['raw_rows'][j] for a,b in zip(old,revised,strict=True)
                    for j in (0,1,2,26,27,28,29,30,31)),'Static conditions unchanged')
        data.update(stage='consistent' if all(z['passed'] for z in revised) else 'root_rejected',
                    original=old,renewed=revised,detail=detail)
    return data


def summary(base,root):
    result={}
    for arm in P['arms']:
        a,b=[reconcile(base,root,arm,v) for v in 'AB']
        require(a==b and a['meta']['sha256_lf']==fingerprints(FILES),'Same independent roots')
        result[arm]=a
        print(arm,a['stage'],a['accepted'])
    out=root/'roll628.json'
    if not out.exists():
        write_json(out,result)
    require(read(out)==result,'Stable high-cover checks')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for name in ('root','base'):
        p.add_argument('--'+name,required=True,type=Path)
    p.add_argument('--arm',choices=P['arms'])
    p.add_argument('--child',type=int,choices=range(8))
    p.add_argument('--workers',type=int,default=6)
    p.add_argument('--action',choices=('run','verify','summary'),required=True)
    args=p.parse_args()
    if args.action=='summary':
        summary(args.base,args.root)
    else:
        run(**vars(args))
