"""#906. Nonlinear two-layer match with the original grandchild controls fixed."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
from . import dispatch_industry_parent_remainder as f, dispatch_screen as screen
from .record import ROOT, VERIFY, read, write_json, require, digest, fingerprints

old, peak = f.old, f.peak
REG = ROOT/'references/lc_evidence_dispatch_hours_splice_20261230.json'
PUBLIC = VERIFY/REG.name
FILES = [*f.FILES,f.PUBLIC,REG,Path(__file__).resolve(),ROOT/'tests/test_lc_dispatch_hours_splice.py']
TOL, TARGET = 1.e-8,1.e-10
BONDS = old.E35


def norm(t,x,v,w,u):
    return max(peak(old.local(t,x,v,w,u,s)) for s in (True,False))


def dense(t,x,v,w,u):
    """Independently seed all 288 controls without a propagation matrix."""
    r = old.local(t,x,v,w,u)
    n = r.size
    seed = np.eye(n)*(1j*old.EPS)
    jac = np.empty((n,n))
    for j,b in enumerate(seed):
        jac[:,j] = old.local(t,x,v+b[:32],w+b[32:].reshape(8,32),u).imag/old.EPS
    dv = np.linalg.solve(jac,-r)
    return dv[:32][None],dv[32:].reshape(8,32)


def descend(t,x,v,w,u,dv,dw,status):
    tried = []
    for j in range(11):
        alpha = 2.**-j
        vv,ww = v+alpha*dv,w+alpha*dw
        try:
            changes = sum(f.quota.bounded(b,t.m.npositive,t.volume) for b in (vv,ww))
            score = norm(t,x,vv,ww,u)
        except (ValueError,ArithmeticError,RuntimeWarning) as e:
            tried.append(dict(alpha=alpha,error=type(e).__name__))
            continue
        tried.append(dict(alpha=alpha,limit=score,edits=changes))
        if score < status:
            return vv,ww,score,tried
    return v,w,status,tried


def solve(t,x,v,w,u,independent):
    history = []
    merit = norm(t,x,v,w,u)
    for i in range(12):
        if merit <= TARGET:
            break
        if independent:
            dv,dw = dense(t,x,v,w,u)
        else:
            dv,dw = f.direction(t,x,v,old.advance(t,x,v),w,u)
        start = merit
        v,w,merit,tries = descend(t,x,v,w,u,dv,dw,start)
        history.append(dict(before=start,after=merit,attempts=tries))
        if not merit < start:
            break
    return v,w,history


def passage(t,x,v,w,u,later):
    rows = []
    controls = [v,w,u,later]
    for j in range(3):
        now,after = controls[j:j+2]
        y = old.advance(t,x,now)
        z,acc,low,*_ = screen.accounts.controls(t,x,now)
        # Record successor accounting separately. It is not part of the current Euler residual.
        cross,floor = screen.parent(t,x,z,y,after,False)
        raw,scaled = [t.residual(x,now,after,s) for s in (False,True)]
        rr = f.resource(t,x,z)
        require(peak(rr-old.resources(t,x,now))<1.e-10 and
                abs(cross['raw']-peak(raw))<1.e-10 and abs(cross['scaled']-peak(scaled))<1.e-10,
                'Dynamic rows on 8 and 16 successors, resource ledger')
        rows.append(dict(n=len(x),raw=peak(raw),scaled=peak(scaled),
                         raw_count=int((abs(raw).max(1)>TOL).sum()),
                         scaled_count=int((abs(scaled).max(1)>TOL).sum()),
                         raw_worst=old.address(raw),scaled_worst=old.address(scaled),
                         bonds=abs(raw[:,BONDS]).max(0).tolist(),
                         E38=peak(rr),E38_scaled=peak(rr/t.m.c0.output),
                         physical=peak(screen.accounts.detail(t,x,z)['errors']['gate_balance']),
                         E33_38=acc['ledger'],low=min(low.values()),next_low=min(floor.values()),
                         worst_current=max(acc.values()),worst_including_next=max(cross.values()),
                         issues={k:v for k,v in acc.items() if v>TOL}))
        x = y
    return rows


def case(lab,ed):
    ref = read(f.PUBLIC)
    t,x,v,y,w,u,later,proof,_,seal = old.archive(lab,ed)
    require(seal==ref['controls'],'Exact #865 input')
    with f.quota.old.tp.parallel.model.installed(t,'both'),f.quota.old.tp.terminal(t):
        require(np.array_equal(old.advance(t,x,v),y),'Same #722 controls')
        vv,ww,log = solve(t,x,v,w,u,ed=='B')
        signed = []
        for i,s in enumerate(old.SIGNS):
            ctx = old.patch.renew._context(t,x,y,v,s)
            require(old.patch.renew._evaluate(t,ctx,v,w,s)==proof['renewed'][i],
                    'Exact parent before correction')
            inputs = ctx[0]
            start = passage(t,inputs,v,w,u,later)
            end = passage(t,inputs,vv,ww,u,later)
            frame = old.patch.renew._context(t,x,old.advance(t,x,vv),vv,s)
            checked = old.patch.renew._evaluate(t,frame,vv,ww,s)
            signed.append(dict(sign=s,start=start,end=end,root=checked['passed']))
        z0,z1 = (t.allocation(x,b) for b in (v,vv))
        shifts = {k:float(np.log(z1[k][0]/z0[k][0])) for k in
                  ('q','spot','forward','planned','plant_stock','c','gate_out','bond_price')}
    return dict(signs=signed,log=log,shifts=shifts,source=seal), vv,ww


def private(lab):
    a,va,wa = case(lab,'A')
    b,vb,wb = case(lab,'B')
    err = max(peak(va-vb),peak(wa-wb))
    require(a['source']==b['source'] and err<1.e-10,'Block and full Jacobian solution')
    out = lab/'结构续验_20261230'/'局部接回'
    require(not out.resolve().is_relative_to(ROOT),'Authorized directory')
    for ed,row,v,w in [('A',a,va,wa),('B',b,vb,wb)]:
        dest = out/(ed+'.npz')
        if not dest.exists():
            with dest.open('xb') as fp:
                np.savez(fp,v=v,w=w)
        with np.load(dest,allow_pickle=False) as z:
            require(np.array_equal(z['v'],v) and np.array_equal(z['w'],w),'Saved controls')
        row['controls'] = digest(dest)
        path = out/(ed+'.json')
        if not path.exists():
            write_json(path,row)
        require(read(path)==row,'Same registered replay')
    return a,b,err



def signature():
    spec = read(REG)
    require(spec['id']==906 and spec['variables']==288 and spec['limit']==TOL
            and spec['internal']==TARGET and spec['updates']==12 and spec['halvings']==10,
            'Fixed local registration')
    return f.canonical(fingerprints(FILES))


def release(lab):
    seal = signature()
    ref = read(f.PUBLIC)
    f.verify(ref)
    a,b,err = private(lab)
    spec = read(REG)
    path = lab/'结构续验_20261230'/'局部接回'
    require([digest(path/n) for n in ('登记.md','A.json','B.json')]==spec['private']
            and seal==signature(), 'Original design, histories and frozen controls')
    rows = [s for item in (a,b) for s in item['signs']]
    initial = max(z['start'][0]['raw'] for z in rows)
    tail = [z['end'][-1] for z in rows]
    local = [r for z in rows for r in z['end'][:2]]
    require(all(z['root'] for z in rows) and all(z['raw_count']==z['scaled_count']==64
            and z['scaled_worst']==[27,23] for z in tail),'Only a restricted match')
    return dict(id=906,source=seal,data=f.canonical(spec['private']),
                before=initial,methods=[a['log'],b['log']],disagreement=err,
                local_max=max(max(r[k] for k in ('raw','scaled','worst_current')) for r in local),
                local_room=min(r['low'] for r in local),bonds=max(max(r['bonds']) for r in local),
                raw=max(r['raw'] for r in tail),scaled=max(r['scaled'] for r in tail),
                count=64,passed=False,E35=max(max(r['bonds']) for r in tail),
                resource=max(r['E38'] for r in tail),budget=max(r['issues']['budget'] for r in tail),
                physical=max(r['physical'] for r in tail+local),shifts=a['shifts'])


def verify(doc):
    require(doc['id']==906 and doc['source']==signature()
            and doc['data']==f.canonical(read(REG)['private']),'Both signed archives')
    require(0.0159<doc['before']<.0161 and 0.<=doc['disagreement']<1.e-10 and doc['local_room']>0
            and all(0.<=doc[k]<TOL for k in ('bonds','local_max','physical','E35'))
            and doc['count']==64 and not doc['passed']
            and doc['scaled']>doc['raw']>doc['resource']>doc['budget']>TOL,
            'Current E35 does not certify successor resources')
    require(len(doc['methods'])==2, 'Two independent directions')
    for steps in doc['methods']:
        require(len(steps)==3 and .034<steps[0]['before']<.035 and steps[-1]['after']<TARGET,
                'Three updates')
        for i,row in enumerate(steps):
            require(row['before']>row['after'] and (not i or row['before']==steps[i-1]['after'])
                    and row['attempts']==[dict(alpha=1.,edits=0,limit=row['after'])],
                    'Strict local descent, no retry')
    return {k:doc[k] for k in ('local_max','raw','scaled','resource','passed')}


if __name__=='__main__':
    cli = ArgumentParser()
    cli.add_argument('--lab',type=lambda p:Path(p).resolve())
    cli.add_argument('--publish',action='store_true')
    args = cli.parse_args()
    require(args.lab or not args.publish,'Both private editions required')
    report = release(args.lab) if args.lab else read(PUBLIC)
    print(verify(report))
    if args.publish and not PUBLIC.exists():
        write_json(PUBLIC,report)
    if PUBLIC.exists():
        require(read(PUBLIC)==report, 'Exact public receipt')
