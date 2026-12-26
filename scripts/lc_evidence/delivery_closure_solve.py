"""#495. Joint predecessor correction for each intact #489 family, with frozen replay."""
import argparse
from datetime import datetime
from itertools import product
from pathlib import Path

import numpy as np

from . import delivery_closure as c
from .record import (ROOT, digest, fingerprints, private_directory, read, require, write_json)

a,b,r,op,s,rr,ck = c.a,c.b,c.r,c.op,c.s,c.rr,c.a.ck
K = c.K
H = K['depth']
FILES = [*c.FILES,Path(__file__).resolve()]
EPS = K['required']


def independent(t,x,v):
    """This separately enforces one-sided price gaps even at nearly active quotas."""
    return op.necessary(t,c.twins(x[0],t),np.repeat(v[0],2,axis=0))


def good_prior(stat):
    return (not stat['plan_outside'] and
            max(abs(stat['plan']),stat['all_owners'],stat['kkt'])<=EPS)


def stop(t,x,v):
    try:
        return good_prior(independent(t,x,v))
    except (AssertionError,ValueError):
        return False


def all_signs(t,cover,first):
    """Compare *levels*, not just centered shocks. Only hI,hD,F,H can be changed."""
    require(first.shape==(8,27) and t.lam==1.,'Full support')
    base = ck.timed.center(t).copy()
    require(not base[:4].any() and not base[23:25].any(),'No double counting')
    m = t.m
    base[18] = cover*m.c0.q-m.e*m.c0.commitment/m.p.inventory_survival
    signed = np.tile(base,(16,1))
    factors = [m.primitive[0]*m.now,*m.primitive[1:]]
    signed[:,:4] = np.array(list(product((-1.,1.),repeat=4)))*factors
    for k in range(16):
        rr.close(signed[k],a.root(t,cover,k,1.),1.e-12)
    signed[:,c.SUB] = first[0,c.SUB]
    twins = c.twins(first,t)
    rr.close(twins,signed,1.e-12)
    return twins,float(np.max(abs(twins-signed)))


def rescan(t,x,v,cover):
    """Replay explicitly at all 16 roots; the stored controls use the collateral symmetry."""
    first,initial = all_signs(t,cover,x[0])
    require(len(v)==len(x)==H+1,'Full depth')
    U = [np.repeat(u.reshape(8,8**j,32),2,axis=0).reshape(-1,32) for j,u in enumerate(v)]
    y = c.rebuild(t,first,U)
    maximum,minimum = dict(initial=initial),{}
    for j,(a0,u) in enumerate(zip(y,U,strict=True)):
        n = 8**j
        positive = a0.reshape(16,n,27)[1::2]
        rr.close(positive.reshape(-1,27),x[j],1.e-11)
        diff = np.zeros(27)
        diff[3] = 2.*t.m.p.shock_scales[3]*t.m.p.shock_persistence[3]**j
        rr.close(positive-a0.reshape(16,n,27)[::2],np.broadcast_to(diff,positive.shape),1.e-11)
        size = 80 if j<H else 768
        for start in range(0,len(a0),size):
            last = min(len(a0),start+size)
            state,choice = a0[start:last],u[start:last]
            z,errors,room,*_ = ck.credit.controls(t,state,choice)
            ck.combine(maximum,errors)
            ck.combine(minimum,room,True)
            if j==H:
                ck.combine(maximum,ck.combined.leaf(t,state,choice,z))
            else:
                nxt = slice(start*8,last*8)
                errors,room = ck.parent(t,state,z,y[j+1][nxt],U[j+1][nxt],j==H-1)
                ck.combine(maximum,errors)
                ck.combine(minimum,room,True)
    limit = t.measure(y,U)['limit']
    stats = dict(failed={k:u for k,u in maximum.items() if not u<=ck.threshold(k)},
                 bad={k:u for k,u in minimum.items() if not u>0.},minimum=min(minimum.values()),
                 raw=maximum['raw'],scaled=maximum['scaled'],initial=initial,
                 branches=16*16*(8**H-1)//7)
    margins = s.d.margins(t,y,U)
    dynamic = s.d.accepted(stats,limit) and all(not (w['nonpositive'] or w['over']) for w in margins)
    metrics = c.scores(t,x,v)
    trial = dict(scan=stats,limit=limit,margins=margins,dynamic=bool(dynamic),metrics=metrics)
    try:
        prior = independent(t,x,v)
        trial.update(prior=prior,price_plan=good_prior(prior))
    except (ValueError,AssertionError) as exc:
        trial.update(price_plan=False,issue=str(exc)[:192])
    trial['passed'] = bool(dynamic and trial['price_plan'] and metrics['limit']<=EPS)
    return trial


def seed(t,archive,month,item,indices):
    """Load all layers from the final accepted, full-scale root pairs of ONE design."""
    parts,roots,hashes = [],[],[]
    amount = item['amount']
    for j,index in enumerate(indices):
        cell = index['ledger'][month]
        require(cell['dates']==item['dates'],'Same balance and observation months')
        if cell['attempt'] is None:
            return None
        k = 2*j+1
        where = a.group(archive,t.ix,t.mode,j)/month/cell['attempt']
        event, = [y for y in index['events'] if y['month']==month and y['attempt']==cell['attempt']]
        require(event['stamp']==digest(where/'audit.json'),'Authenticated sign')
        note,u = a.load(t,where,amount,k,1.,event['previous'])
        require(note['passed'] and note['artifact']==cell['artifact']==event['artifact'],'Signed seed')
        parts.append(u)
        roots.append(a.root(t,amount,k,1.))
        hashes.append(note['artifact'])
    states = np.stack(roots)
    all_signs(t,amount,states)
    v = [np.vstack(y) for y in zip(*parts,strict=True)]
    x = c.rebuild(t,states,v)
    require(t.measure(x,v)['limit']<=EPS,'Rebuilt initial families')
    return x,v,hashes


def one(t,folder,month,item,initial,stamp):
    private_directory(folder)
    record = dict(**stamp,month=month,inputs=None,passed=False,trace=[],cause='missing_pair')
    if initial is not None:
        x,v,record['inputs'] = initial
        record['before'] = independent(t,x,v)
        t.trace = []
        record['cause'] = 'solver_failed'
        try:
            with np.errstate(all='raise',under='ignore'):
                x,v = c.solve(t,x,v,month,stop)
                record['artifact'] = s.deep.snapshot(folder/'solution.npz',x,v)
                record['cause'] = 'verification_failed'
                check = rescan(t,x,v,item['amount'])
                record.update(check=check,passed=check['passed'])
                if record['passed']:
                    record['cause'] = 'accepted'
                elif check['dynamic'] and not check['price_plan']:
                    record['cause'] = 'prior_condition'
                elif not check['dynamic']:
                    record['cause'] = 'future_condition'
        except (ValueError,ArithmeticError,RuntimeWarning,np.linalg.LinAlgError,AssertionError) as exc:
            record.update(error=type(exc).__name__,info=str(exc)[:250])
        record['trace'] = t.trace
    write_json(folder/'audit.json',record)
    print('closure',month,t.ix,t.mode,record['cause'],len(record['trace']),
          datetime.now().isoformat(),flush=True)


def frozen(t,folder,month,item,initial,stamp,verify):
    note = read(folder/'audit.json')
    require({k:note[k] for k in stamp}==stamp and note['month']==month and
            note['inputs']==(None if initial is None else initial[2]) and
            note['passed']==(note['cause']=='accepted') and
            (note['cause']=='missing_pair')==(initial is None),'Trial provenance')
    if initial is not None:
        require(note['before']==independent(t,*initial[:2]),'Same predecessor restriction')
    if 'artifact' not in note:
        require(not note['passed'] and not (folder/'solution.npz').exists() and
                (initial is None or 'error' in note),'No unreported solution')
        return note,None,None
    require(note['artifact']==digest(folder/'solution.npz') and initial is not None,'Frozen tree')
    with np.load(folder/'solution.npz',allow_pickle=False) as data:
        x,v = [[data[z+str(j)] for j in range(H+1)] for z in ('x','v')]
    all_signs(t,item['amount'],x[0])
    if 'check' in note:
        actual = note['check']
        require(note['trace'][-1]['limit']==actual['metrics']['limit'] and
                actual['passed']==note['passed'] and len(note['trace'])-1<=K['iterations'],
                'Final iterate')
        if verify:
            require(actual==rescan(t,x,v,item['amount']),'Replay every signed continuation')
        if note['passed']:
            require(good_prior(actual['prior']) and actual['metrics']['limit']<=EPS
                    and s.d.accepted(actual['scan'],actual['limit']) and actual['dynamic']
                    and all(not (w['nonpositive'] or w['over']) for w in actual['margins']),
                    'All final conditions')
    else:
        require(not note['passed'] and 'error' in note,'No undocumented failure')
    return note,x,v


def inputs(study,base,version,ix,mode):
    t,info = a.setup(study,base,version,ix,mode)
    cert = r.validate()
    archive = base/'首月创新A'
    indices = op.indices_for(t,archive,cert)
    stamp = dict(ix=ix,mode=mode,depth=H,actual_rule=t.stamp['actual_rule'],
                 source=t.artifact,origin=t.origin,sha256_lf=fingerprints([*FILES,a.OUT]))
    return t,info,archive,indices,stamp


def stream(study,base,archive,version,ix,mode,action='read',limit=None):
    t,info,src,indices,stamp = inputs(study,base,version,ix,mode)
    path = b.group(archive,ix,mode,H)
    require(not path.resolve().is_relative_to(ROOT) and (action!='run' or not path.exists())
            and version==('B' if action=='verify' else 'A'),'Frozen design and action')
    log = []
    for i,(month,item) in enumerate(sorted(info.items())):
        if limit is not None and i>=limit:
            return
        initial = seed(t,src,month,item,indices)
        p = path/month
        if action=='run' or (action=='resume' and not (p/'audit.json').is_file()):
            one(t,p,month,item,initial,stamp)
        rec,x,v = frozen(t,p,month,item,initial,stamp,action=='verify')
        log.append(dict(month=month,dates=item['dates'],cause=rec['cause'],passed=rec['passed'],
                        audit=digest(p/'audit.json'),artifact=rec.get('artifact')))
        yield t,month,item,rec,x,v
    report = dict(**stamp,events=log)
    require({path/y['month']/'audit.json' for y in log}==set(path.rglob('audit.json')) and
            {path/y['month']/'solution.npz' for y in log if y['artifact']}==set(path.rglob('solution.npz')),
            'Complete closure attempts')
    if action in ('run','resume') and not (path/'index.json').exists():
        write_json(path/'index.json',report)
    require(report==read(path/'index.json'),'Index and all witnesses')
    print('summary',ix,mode,version,action,len(log),sum(z['passed'] for z in log),flush=True)


def control(study,t,depth):
    """Test all four common decisions away from their optimum in an actual #441 subtree."""
    path = s.folder(study/'实据校核_20261225'/'提前兑现A',t.ix,t.mode,5)
    t.s = t.center.copy()
    rec,states,pol = s.read_solution(t,path,5)
    require(rec['artifact']==t.origin and depth in (2,4),'Positive reference')
    layer = 5-depth
    x = [z[:8**(j+1)].copy() for j,z in enumerate(states[layer:])]
    v = [z[:8**(j+1)].copy() for j,z in enumerate(pol[layer:])]
    old = x[0][0,c.SUB].copy()
    known = c.scores(t,x,v)
    require(known['limit']<=EPS and stop(t,x,v),'Certified control')
    parent = t.allocation(states[layer-1][:1],pol[layer-1][:1])
    rr.close(c.twins(x[0],t),t.m.successors(states[layer-1][:1],parent)[0])
    q = t.m.c0.q
    size = t.volume if t.mode=='near' else q
    # Convex combination with a strictly feasible zero-net position.
    x[0][:,14:16] = old[:2]*(1.-1.e-5)+size*1.e-5*np.array([.15,-.35])
    x[0][:,16] += 1.e-5*t.m.c0.spot
    x[0][:,17] -= 1.e-5*q
    start = c.rebuild(t,x[0],v)
    y,w = c.solve(t,start,v,'known',stop)
    score = c.scores(t,y,w)
    err = max(float(np.max(abs(u-z))) for u,z in zip(v,w,strict=True))
    policy = float(max(abs(y[0][0,c.SUB]-old)))
    require(stop(t,y,w) and len(t.trace)>1 and max(err,policy,score['limit'])<=EPS,
            'Return to both common and continuation controls')
    return dict(ix=t.ix,mode=t.mode,depth=depth,artifact=t.origin,known=known['limit'],
                start=t.trace[0]['limit'],steps=len(t.trace)-1,limit=score['limit'],
                policy=policy,controls=err)


if __name__=='__main__':
    p = argparse.ArgumentParser()
    for name in ('study','base','archive'):
        p.add_argument('--'+name,required=True,type=Path)
    p.add_argument('--ix',required=True,type=int,choices=b.P['timings'])
    p.add_argument('--mode',required=True,choices=b.P['positions'])
    p.add_argument('--action',choices=('run','resume','read','verify','control'),default='run')
    p.add_argument('--limit',type=int)
    p.add_argument('--depth',type=int,choices=(2,4),default=2)
    args = p.parse_args()
    if args.action=='control':
        tree,_ = a.setup(args.study,args.base,'A',args.ix,args.mode)
        result = control(args.study,tree,args.depth)
        file = b.group(args.archive,args.ix,args.mode,args.depth)/'positive.json'
        require(not file.resolve().is_relative_to(ROOT),'Private control')
        write_json(file,dict(sha256_lf=fingerprints(FILES),**result))
        print(result,flush=True)
    else:
        version = 'B' if args.action=='verify' else 'A'
        for _ in stream(args.study,args.base,args.archive,version,args.ix,args.mode,
                        args.action,args.limit):
            pass
