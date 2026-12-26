"""#601. A single predeclared six-step extension for every capped #592 pair."""
import argparse
import json
from pathlib import Path
import numpy as np

from . import delivery_worker_horizon as prior
from .record import ROOT, read, require, fingerprints, check_hashes, private_directory, digest, write_json

REG = ROOT/'references/lc_evidence_delivery_worker_extra_20261226.json'
PUBLIC = ROOT/'docs/validation/lc_evidence_delivery_worker_extra_20261226.json'
FILES = list(dict.fromkeys([*prior.FILES,prior.PUBLIC,REG,Path(__file__).resolve()]))
p = read(REG)
run,w,g = prior.run, prior.w, prior.g
N = p['extra']


def eligible(rec,status):
    return ('artifact' in rec and status=='numerical' and rec['limit']>w.RAW
            and len(rec['trace'])==run.P['iterations']+1)


def prepare(base,index,edition):
    require(base.is_dir() and not base.is_relative_to(ROOT) and index in p['slots'],'Private capped trials')
    t,meta,_ = run.prepare(base,index,edition)
    src = base/'终端后移592'/f'slot{index}'
    dest = base/'末期续算601'/f'slot{index}'
    require(dest.resolve().is_relative_to(base),'No redirected folder')
    a,stamp = g.receipt(src/'audit.json')
    b,proof = g.receipt(src/'review.json')
    check_hashes(b,prior.test.FILES)
    require(all(a[k]==v for k,v in meta.items()) and b['source']==stamp and
            eligible(a,prior.status(a,b['checks'])) and a['artifact']==digest(src/'five.npz'),
            'Original #592 signed archive and numeric status')
    with np.load(src/'five.npz',allow_pickle=False) as f:
        x,v = [[f[k+str(i)] for i in range(6)] for k in 'xv']
    for actual,old in zip(t.state(v),x,strict=True):
        require(np.array_equal(actual,old),'Source trajectory and controls')
    info = dict(id=601,slot=index,source=stamp,initial_review=proof,key=a['key'],initial=a['limit'],
                sha256_lf=fingerprints(FILES))
    return t,info,x,v,dest


def extend(t,info,x,v,dest):
    private_directory(dest)
    rec = dict(info)
    with w.kkt.installed(t),np.errstate(all='raise',under='ignore'):
        trace = [dict(alpha=0.,step=0.,**t.measure(x,v))]
        require(trace[0]['limit']==info['initial'],'Unchanged initial residual')
        try:
            with w.fast.accelerated(t):
                for j in range(N):
                    if trace[-1]['limit']<=run.P['internal']:
                        break
                    x,v,entry = w.trial(t,x,v,t.eliminate(x,v))
                    trace.append(entry)
                    print('Extra',j+1,entry['limit'],flush=True)
        except (ValueError,ArithmeticError,RuntimeWarning,np.linalg.LinAlgError) as error:
            rec.update(failure=type(error).__name__,detail=str(error)[:200])
        else:
            rec.update(limit=t.measure(x,v)['limit'],artifact=w.src.old.a.s.deep.snapshot(dest/'five.npz',x,v))
            require(rec['limit']==trace[-1]['limit'],'Same endpoint')
    check_hashes(info,FILES)
    write_json(dest/'audit.json',dict(**rec,trace=trace))


def assessment(a,b):
    trace = a['trace']
    require(1<=len(trace)<=N+1 and a['initial']==trace[0]['limit']>w.RAW,'Original capped trace')
    for j,r in enumerate(trace):
        require(len(r['raw'])==len(r['score'])==6 and
                all(np.isfinite(z) and z>=0 for z in (*r['raw'],*r['score'])) and
                r['limit']==max(*r['raw'],*r['score']) and
                (j==len(trace)-1 or r['limit']>run.P['internal']) and 0<=r['step']<=1. and
                (r['alpha'] in [2.**-k for k in range(11)] if j else r['alpha']==r['step']==0.),
                'Six original levels and bounded updates')
    if 'failure' in a:
        require(not b and 'artifact' not in a,'Keep numerical failures without controls')
        return 'numerical',None
    require(a['limit']==trace[-1]['limit'] and (len(trace)==N+1 or a['limit']<=run.P['internal']),
            'Complete continuation block')
    sign = a['key']['sign']
    require([s['sign'] for s in b]==[sign,sign-1],'Same high and low collateral')
    for s in b:
        z,r = s['scan'],s['margins']
        good = (s['limit']<=w.RAW and not z['bad'] and not z['failed']
                and all(not e[k] for e in r for k in g.FLAGS))
        require(z['branches']==prior.test.BRANCHES and len(r)==6
                and all(v['n']==v['worker_nodes']==8**j and v['month']==j for j,v in enumerate(r))
                and s['passed']==good and (not good or (z['minimum']>0 and
                all(0<=z[k]<=g.threshold(k) for k in g.SCANS))),'Independent original gates')
    peak = max(a['limit'],*(s['limit'] for s in b))
    if peak>w.RAW:
        return 'numerical',None
    if not all(s['passed'] for s in b):
        return 'other_checks',None
    return 'accepted',dict(peak=peak,dynamic=int(any(s['scan']['worker_dynamic_binding'] for s in b)),
                           fourth=int(any(s['margins'][4]['worker_binding'] for s in b)),
                           terminal=int(any(s['scan']['worker_leaf_binding'] for s in b)))


def execute(base,index,action):
    t,info,x,v,dest = prepare(base.resolve(),index,'A' if action=='run' else 'B')
    if action=='run':
        extend(t,info,x,v,dest)
    else:
        with w.kkt.installed(t):
            require(t.measure(x,v)['limit']==info['initial'],'Recomputed inherited residual')
        run.review(t,dest,info)


def summary(rows):
    ok = [z for k,z in rows if k=='accepted']
    return dict(attempts=len(rows),**{k:sum(u==k for u,_ in rows) for k in prior.STATUS},
                **{k:sum(z[k] for z in ok) for k in ('dynamic','fourth','terminal')},
                peak=max((z['peak'] for z in ok),default=None))


def portable(q):
    check_hashes(q,FILES)
    initial = read(prior.PUBLIC)
    prior.portable(initial)
    require(q['id']==p['id']==601 and set(q)=={'id','groups','sha256_lf'}
            and set(q['groups'])==set(prior.GROUPS) and N==6, 'Separate preselected rule')
    for j,k in enumerate(prior.GROUPS):
        a = q['groups'][k]
        n = initial['groups'][k]['numerical']
        require(set(a)=={'attempts',*prior.STATUS,'dynamic','fourth','terminal','peak'} and
                all(type(v) is int and 0<=v<=n for key,v in a.items() if key!='peak') and
                n==a['attempts']==sum(a[r] for r in prior.STATUS)==sum(s%2==j for s in p['slots'])
                and a['fourth']<=a['dynamic']<=a['accepted'] and a['terminal']<=a['accepted'] and
                ((type(a['peak']) in (int,float) and 0<=a['peak']<=w.RAW) if a['accepted']
                 else a['peak'] is None),'Complete follow-up without cross-group replacement')


def release(base):
    base = Path(base).resolve()
    proof = fingerprints(FILES)
    records = {}
    for index in p['slots']:
        _,info,_,_,dest = prepare(base,index,'B')
        a,stamp = g.receipt(dest/'audit.json')
        b,_ = g.receipt(dest/'review.json')
        check_hashes(b,prior.test.FILES)
        require(b['source']==stamp and all(a[k]==v for k,v in info.items())
                and (dest/'five.npz').is_file()==('artifact' in a)
                and ('artifact' not in a or digest(dest/'five.npz')==a['artifact']),
                'Frozen continuation identity')
        records[index] = assessment(a,b['checks'])
    groups = {k:summary([r for i,r in records.items() if i%2==j]) for j,k in enumerate(prior.GROUPS)}
    q = dict(id=601,groups=groups,sha256_lf=proof)
    portable(q)
    return q


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--base',type=Path)
    cli.add_argument('--slot',type=int,choices=p['slots'])
    cli.add_argument('--action',choices=('run','verify'))
    cli.add_argument('--check',action='store_true')
    args = cli.parse_args()
    if args.action or args.slot is not None:
        require(args.base and args.slot is not None and args.action and not args.check,'Private run or review')
        execute(args.base,args.slot,args.action)
    else:
        require(args.base or args.check,'Authorized archive or portable check required')
        q = release(args.base) if args.base else read(PUBLIC)
        portable(q)
        if args.check:
            g.same(q,read(PUBLIC))
            print('Verified #601','authorized' if args.base else 'portable')
        else:
            print(json.dumps(q,indent=2,allow_nan=False))
