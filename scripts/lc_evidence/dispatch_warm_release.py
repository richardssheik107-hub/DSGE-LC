"""#655. Complete signed projected sample or retain the unsuccessful cases separately."""
import argparse
from pathlib import Path
import numpy as np

from . import dispatch_warm_tree as run, dispatch_warm_pool as group, dispatch_warm_census as worker
from .record import ROOT, read, write_json, fingerprints, require

REG = ROOT/'references/lc_evidence_dispatch_warm_pool_20261228.json'
PUBLIC = ROOT/'docs/validation/lc_evidence_dispatch_warm_pool_20261228.json'
FILES = list(dict.fromkeys([*run.FILES,*group.FILES,*worker.FILES,REG,Path(__file__).resolve()]))
hash_object = group.previous.release.previous.hash_object
six = run.six
ERR = ('initial_error','transition_error','inheritance_error','budget_error','face_error','floor_error')


def signature():
    pins = fingerprints(FILES)
    return dict(files=len(pins),sha256_lf=hash_object(pins))


def census(base,root,k):
    t,key,_,header = group.old.run.prepare(base,root,k,'B')
    origin = root/'runs636'/f'pair{k}'
    require(header==read(origin/'registration.json'),'Independent original instance')
    folder = root/'runs654'/f'pair{k}'
    new = read(folder/'registration.json')
    trial = read(folder/'trial.json')
    warm = dict(new['initialization'])
    warm.pop('control_sha')
    trace = trial['trace']
    require(trace[0]==dict(alpha=0.,**new['first']),'No silent continuation')
    data = dict(pair=k,initialization=warm,limits=[u['limit'] for u in trace],
                steps=[u['alpha'] for u in trace[1:]],internal=trace[-1]['limit']<=run.warm.TOL,
                worker=None)
    if 'sha' in trial:
        ids = [r['issues']['debt_W']['6']['rows'] for r in read(root/f'violation637_{k}.json')['results']]
        require(len(ids)==2 and ids[0]==ids[1] and len(ids[0])==new['offending'],'Complete old violation addresses')
        x,v = six.load(folder/'tree.npz',trial['sha'])
        with six.d5.model.installed(t,'both'),run.tp.terminal(t),np.errstate(all='raise',under='ignore'):
            data['worker'] = worker.audit(t,key,x,v,ids[0])
    return data


def project(base,root):
    require(read(REG)['id']==655 and not root.resolve().is_relative_to(ROOT),'Authorized local inputs')
    source = signature()
    result,mean = group.pool(root,run.FILES)
    _,_,_,header = group.old.run.prepare(base,root,0,'B')
    require(read(root/'high636.json')['cases'][0]['means'][:2]==
            [header[k]['mean'] for k in ('four','five')],'Rebuild original four-step rank zero')
    result.update(source=source,replay=[census(base,root,k) for k in group.WARM])
    require((mean is None)==(result['passed']<8) and source==signature(),'No partial means, no code change')
    verify(result)
    return result


def validate(row,attempt):
    init = row['initialization']
    a = init['active']
    limits = np.asarray(row['limits'])
    require(set(row)=={'pair','initialization','limits','steps','internal','worker'}
            and type(row['internal']) is bool and np.isfinite(init['initial'])
            and set(init)=={'nodes','initial','steps','active','limit','converged','stop'}
            and row['pair']==attempt['pair'] and init['nodes']==8**6 and init['converged'] is True
            and init['stop']=='internal' and 0<=init['limit']<=1.e-10<init['initial']
            and len(a)==len(init['steps'])+1<=19 and a[-1]==0
            and all(type(k) is int and 0<=k<=8**6 for k in a)
            and a==sorted(a,reverse=True) and 1<=len(limits)==len(row['steps'])+1<=19
            and np.isfinite(limits).all() and (limits>=0.).all()
            and all(v in [2.**(-j) for j in range(11)] for v in init['steps']+row['steps'])
            and row['internal']==bool(limits[-1]<=1.e-10),'Exact solver and initialization gates')
    c = row['worker']
    if c is None:
        require(not attempt['passed'],'Missing signed policy')
        return
    integers={'nodes','transitions','leaves','previous','retained','freed','still_below',
              'added','bound','leaf_breaches','dynamic_nonpositive'}
    require(set(c)==integers|set(ERR)|{'dynamic_min','leaf_min'} and np.isfinite(list(c.values())).all()
            and all(type(c[k]) is int for k in integers)
            and c['nodes']==c['transitions']+1==299593 and c['leaves']==8**6
            and c['previous']==c['retained']+c['freed']+c['still_below']>0
            and c['bound']==c['retained']+c['added'] and all(type(c[k]) is int and 0<=c[k]<=8**6
              for k in ('retained','freed','still_below','added','bound','leaf_breaches','dynamic_nonpositive'))
            and c['floor_error']==max(0.,-c['leaf_min']) and c['still_below']<=c['leaf_breaches']
            and c['bound']+c['leaf_breaches']<=c['leaves']
            and c['dynamic_nonpositive']<=c['nodes']-c['leaves']
            and all(np.isfinite(c[k]) and c[k]>=0. for k in ERR),'Complete worker census')
    if attempt['passed']:
        require(c['bound']==attempt['bound'] and c['dynamic_min']>0. and c['leaf_min']>=-1.e-8
                and c['leaf_breaches']==c['dynamic_nonpositive']==c['still_below']==0
                and max(c[k] for k in ERR)<=1.e-8 and limits[-1]<=1.e-8,'Independent worker check')


def verify(report):
    old = read(group.prior.INTERIOR)
    group.prior.verify(old,interior_only=True)
    a = report['attempts']
    require(set(report)=={'id','source','signs_per_pair','edges_per_sign','attempts','passed','uniform','replay'}
            and all(set(r)<={'pair','route','passed','peak','bound','strict_min','worker'} for r in a)
            and report['id']==655 and report['source']==signature() and report['signs_per_pair']==2
            and report['edges_per_sign']==599184 and [c['pair'] for c in a]==list(range(8))
            and [c for c in a if c['pair'] not in group.WARM]==old['attempts']
            and report['passed']==sum(c['passed'] for c in a),'All eight decisions recorded')
    for j,item in zip(group.WARM,report['replay'],strict=True):
        attempt=a[j]
        require(attempt['route']=='resolved' and type(attempt['passed']) is bool,'Full re-solve')
        if attempt['passed']:
            require(0<=attempt['worker']<=1.e-8 and 0<=attempt['peak']<=1.e-8
                    and np.isfinite(attempt['strict_min']) and attempt['strict_min']>0.,'Signed gate')
        validate(item,attempt)
    u=report['uniform']
    if report['passed']==8:
        s,d,c = (np.asarray(u[k]) for k in ('signs','draws','changes'))
        require(set(u)=={'signs','draws','changes'} and s.shape==(3,4) and np.isin(s,[-1,0,1]).all()
                and d.shape==(3,) and d.dtype.kind=='i'
                and (d>=0).all() and (d<=8).all() and c.shape==(2,4)
                and np.isfinite(c).all() and (c>=0.).all(),'Pooled signs and absolute changes')
    else:
        require(u is None,'No pooling failed pairs')
    return hash_object(report)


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
    print('Signed trees and ledger verified' if data else 'Portable checks',verify(result))
