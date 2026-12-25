"""Independent reconstruction of stored capacity, continuation and constrained conditional trees."""
import argparse
from pathlib import Path
import numpy as np

from . import live_continuation as co,live_arc as arc,live_floor as floor,live_quota as quota
from . import live_floor_verify as invcheck,live_quota_verify as quotacheck
from .record import VERIFY,digest,require,read,private_directory,check_hashes,fingerprints,finish,write_json

MODULES = {372:co.root,373:co,375:floor,378:arc,380:quota}
TOL = co.root.cap.t.STOP


def files(part):
    return list(dict.fromkeys([*MODULES[part].FILES,*co.audit.FILES,
                      *(invcheck.FILES if part==375 else []),
                      *(quotacheck.FILES if part==380 else []),Path(__file__).resolve()]))


def report(part):
    return VERIFY/f'lc_evidence_live_conditional_{part}_20261225.json'


def priced(t,x,v,child,part):
    m = t.m
    z = t.allocation(x,v)
    y = m.successors(x,z)
    if part in (373,375,378):
        y[:,:,:2] += m.eps[None,:,:2]*(t.lam-1.)*t.change
    f = t.allocation(y.reshape(-1,t.ns),np.repeat(child,2,axis=0))
    truth = {k:u.reshape(len(x),16,*u.shape[1:]) for k,u in f.items()}
    for key in ('spot','forward','q','consumption','inv','physical','next_bonds','raw_use'):
        item = truth[key]
        np.testing.assert_allclose(item[:,::2],item[:,1::2],atol=1e-11,rtol=0)
    p = f['collateral']*f['spot']*abs(f['h'][:,2])
    collateral = f['next_bonds'][:,3]*f['bond_price']-p
    require(np.all(collateral[::2]>=collateral[1::2]-1e-13),'Worst collateral twin')
    e = m.conditions(x,z,truth,False).reshape(len(x),m.nu)
    norms = [abs(e)]
    # The original inventory row becomes a complementarity row in 375/380.
    if part in (375,380):
        g = e[:,19].copy()
        e[:,19] = 0.
        norms.append(abs(np.minimum(g,z['inv']))[:,None])
        norms.append(abs(g*z['inv'])[:,None])
    if part==380:
        e[:,10:13] = 0.
        # Check each agent separately from original discounted payoffs.
        for j in range(3):
            owner = j+1
            c = truth['consumption'][:,:,owner]/z['consumption'][:,None,owner]
            w = m.p.beta*m.prob*c**(-m.p.gamma[owner])
            gain = (w*(truth['spot']-z['forward'][:,None])).sum(1)/w.sum(1)
            h = z['h'][:,j]
            norms.append(np.abs(np.stack([np.minimum(t.volume-h,np.maximum(gain,0.)),
                            np.minimum(t.volume+h,np.maximum(-gain,0.))],axis=1)))
    norms[0] = abs(e)
    return max(float(a.max()) for a in norms),float(collateral.min())


def one(part,t,folder,info):
    require(info['sha256_lf']==fingerprints(MODULES[part].FILES) and
            (info['policy']==t.artifact if 'policy' in info else
             part==372 and 'error' in info and 'artifact' not in info) and
            info['closure']==t.closure and info['case']==t.id,'Signed problem')
    if part==380:
        require(t.position_source==info['position'] and t.kind==info['kind'],'Price rule')
    d = info.get('depth',4)
    lam = info.get('lam',1.)
    if part!=372:
        t.lam = lam
    entry = dict(case=t.id,closure=t.closure,depth=d,lam=lam,kind=info.get('kind',''),
                 label=folder.name,archive=digest(folder/'audit.json') if (folder/'audit.json').exists()
                 else digest(folder/'failure.json'),iterations=max(0,len(info.get('trace',[]))-1))
    if 'artifact' not in info:
        return dict(entry,exception=info.get('error',info.get('exception')),numeric=False,feasible=False,
                    passed=False),None
    f = folder/'solution.npz'
    require(digest(f)==info['artifact'],'Archive integrity')
    with np.load(f,allow_pickle=False) as ar:
        v = [ar[f'v{j}'] for j in range(d+1)]
        x = t.state(v)
        err = max(float(abs(u-ar[f'x{j}']).max()) for j,u in enumerate(x))
    require(err<1.e-11 and all(a.shape==(8**j,t.nu) for j,a in enumerate(v)),'States and timing')
    record = t.errors(x,v)
    cap = co.root.levels(t,x,v)
    require(cap==info['levels' if part==372 else 'active'],'Capacity witness')
    if part in [375,380]:
        levels = floor.review(t,x,v)
    else:
        levels = co.accounts(t,x,v)
    if part!=372:
        require(levels==info['levels'],'Reconstructed accounts')
    gap = max(a['gap'] for a in cap)
    raw = max(record['raw'])
    scaled = max(record['score'])
    full = 0.
    least = np.inf
    for j in range(d):
        for k in range(0,len(v[j]),128):
            sl = slice(k,k+128)
            a,b = priced(t,x[j][sl],v[j][sl],v[j+1][8*k:8*(k+128)],part)
            full,least = max(full,a),min(least,b)
    numeric = bool(max(raw,gap,full)<=TOL['raw'] and scaled<=TOL['normalized'])
    if part==378:
        # In addition to the economic equations the solver requires a
        # residual on the oriented plane of the numerical continuation.
        numeric = numeric and abs(info['trace'][-1].get('plane',0.))<=TOL['raw']
    if part in (375,380):
        numeric = numeric and max(a['stock_error'] for a in levels)<=TOL['raw']
    feasible = all(a['bad']==0 for a in levels) and least>0.
    passed = bool(numeric and feasible and lam==1.)
    if part==380:
        risk = quota.check(t,x,v)
        require(risk==info['risk'],'Price and quantity limits')
        passed &= all(a['kkt']<=1.e-8 and a['clearing']<=1.e-12 for a in risk)
        entry['positions'] = [a['active'] for a in risk]
        entry['kkt'] = max(a['kkt'] for a in risk)
    if part==372:
        require(numeric==info['solved'],'Numeric classification')
    elif part==378:
        require(numeric==info['converged'] and (numeric and feasible)==info['feasible'],'Arc classification')
    elif part==373:
        require(numeric==info['nominal'] and passed==info['target_passed'],'Continuation classification')
    elif part==375:
        require(numeric==info['solved'] and (numeric and feasible)==info['passed'],'Floor stage')
    else:
        require(passed==info['passed'],'Acceptance')
    z = t.allocation(x[0],v[0])
    child = t.allocation(x[1],v[1])
    stocks = [a.get('zero',0) for a in levels]
    first = next((dict(layer=j,**a['first']) for j,a in enumerate(levels) if a['first']),None)
    close = dict(cap=[a['active'] for a in cap],upper=[a['any'] for a in cap],zero=stocks,
                 floors=[a['minimum'] for a in levels],bad=[a['bad'] for a in levels],
                 first=first,peak=max(a.get('acc',a.get('peak',0.)) for a in levels),
                 settlement=max(a['settlement'] for a in levels))
    if part in [375,380]:
        close.update(stock_min=[a['stock_min'] for a in levels],dual_max=[a['dual_max'] for a in levels],
                     positive_dual=[a['positive_dual'] for a in levels],
                     errors=[a['stock_error'] for a in levels])
    line = dict(case=t.id,closure=t.closure,depth=d,lam=lam,kind=entry['kind'],step=folder.name,
                numeric=numeric,feasible=feasible,raw=raw,scaled=scaled,full=full,
                upper_pre=sum(close['upper'][:-1]),upper_leaf=close['upper'][-1],
                zero_pre=sum(stocks[:-1]),zero_leaf=stocks[-1],expanded=16*(8**d-1)//7)
    measure = dict(spot=float(z['spot'][0]),forward=float(z['forward'][0]),q=float(z['q'][0]),
                   upstream=float(z['inv'][0]),gross=float(z['physical'][0]),
                   holdings=float(abs(z['h'][0]).max()/z['q'][0]),
                   downstream=float(z['down'][0]) if t.extra else None,
                   premium=float(child['spot'].mean()-z['forward'][0]))
    entry.update(line,passed=passed,levels=close,root=measure,artifact=info['artifact'],
                 replay=err,collateral=least,capacity_error=gap)
    if part==378:
        entry.update(normal=info['normal'],step_size=info['step'],
                     tangent=next((a['tangent'] for a in reversed(info['trace']) if 'tangent' in a),None))
    return entry,line


def catalog(part,folder):
    paths = sorted([*folder.rglob('audit.json'),*folder.rglob('failure.json')])
    entries = [(p.parent,read(p)) for p in paths]
    require(entries,'Empty experiment')
    return entries


def collect(part,run,local,parts,hedges,folder,dest):
    private_directory(dest)
    records,results,checks = [],[],[]
    t = key = None
    for directory,x in catalog(part,folder):
        current = x['case'],x['closure'],x.get('kind','')
        if current!=key:
            key = current
            i,name,kind = key
            args = (run,local,parts,i,name)
            if part==380:
                t = quota.Quota(*args,hedges,kind)
            elif part==375:
                t = floor.Floor(*args)
            elif part==372:
                t = co.root.cap.Cap(*args)
            else:
                t = co.Continuation(*args)
        entry,line = one(part,t,directory,x)
        if line:
            results.append(line)
        if part in (375,380) and entry['passed']:
            extra = (invcheck if part==375 else quotacheck).verify(t,directory)
            require(extra['verified'],'Independent re-expansion')
            checks.append(extra)
        records.append(entry)
        print(key,directory.name,entry['depth'],entry['numeric'],entry['feasible'],flush=True)
    write_json(dest/'verification.json',checks)
    return finish(dest,dict(sha256_lf=fingerprints(files(part)),part=part,rows=records,estimated=False,
                      independent=digest(dest/'verification.json'),verified=len(checks)),
                  {'trees.csv':results})


def validate(x):
    part = x['part']
    check_hashes(x,files(part))
    names = ['worker','shared']
    rows = x['rows']
    require(not x['estimated'] and len(rows)>0,'Scope')
    for z in rows:
        if z['passed']:
            require(z['numeric'] and z['feasible'] and z['lam']==1 and
                    max(z['raw'],z['full'],z['scaled'])<=1e-8 and z['collateral']>0 and
                    not any(z['levels']['bad']),'Exact scenario and original tolerances')
    if part==380:
        require(x['verified']==sum(z['passed'] for z in rows),'Portfolio cross-checks')
    if part in [372,380]:
        cases = co.root.P['ids'] if part==372 else quota.P['cases']
        for i in cases:
            for name in names:
                for k in ([''] if part==372 else quota.P['settings']):
                    seq = [a for a in rows if (a['case'],a['closure'],a['kind'])==(i,name,k)]
                    require(1<=len(seq)<=5 and [a['depth'] for a in seq]==list(range(1,len(seq)+1))
                            and all(a['numeric' if part==372 else 'passed'] for a in seq[:-1])
                            and (len(seq)>=(5 if part==372 else 4) or
                                 not seq[-1]['numeric' if part==372 else 'passed']),'Depth progression')
    if part==375:
        require(x['verified']==sum(z['passed'] for z in rows) and
                all(any(z['case']==6 and z['closure']==n and z['depth']==4 and z['passed']
                        for z in rows) for n in names),'Floor checks')
    if part in [373,378]:
        for n in names:
            subset = [z for z in rows if z['case']==16 and z['closure']==n]
            require(subset and any(z['numeric'] for z in subset),'Two distinct terminal tests')
    return x


if __name__=='__main__':
    p = argparse.ArgumentParser()
    for key in ('run','local','hedges','folder','dest'):
        p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--parts',type=int,required=True)
    p.add_argument('--part',type=int,choices=list(MODULES),required=True)
    p.add_argument('--public',action='store_true')
    args = vars(p.parse_args())
    public = args.pop('public')
    s = validate(collect(**args))
    if public:
        write_json(report(s['part']),s)
