"""#649. Move the fixed entry back two steps, with all 64 descendants per entry."""
import argparse
from pathlib import Path
import numpy as np
from . import dispatch_boundary_seed as seed
from .record import ROOT, read, digest, require, fingerprints, write_json

base = seed.base
REG = ROOT/'references/lc_evidence_dispatch_boundary_depth_20261228.json'
PUBLIC = ROOT/'docs/validation/lc_evidence_dispatch_boundary_depth_20261228.json'
FILES = [*seed.FILES, seed.PUBLIC, REG, Path(__file__).resolve()]


def code():
    f = fingerprints(FILES)
    return dict(files=len(f),sha256_lf=base.verified.release.previous.hash_object(f))


def addresses(ids):
    rows = np.asarray(ids)
    require(rows.ndim==1 and rows.size and rows.dtype.kind in 'iu'
            and np.array_equal(np.unique(rows),rows) and rows.min()>=0 and rows.max()<8**6,
            'Valid original reduced addresses')
    blocks = np.unique(rows//64)
    all_leaves = (blocks[:,None]*64+np.arange(64)).ravel()
    return np.isin(all_leaves,rows)


def diagnose(t,x,v,ids):
    mask = addresses(ids)
    require(len(mask)==len(x[-1])==64*len(x[0]) and len(x)==len(v)==3 and len(x[1])==8*len(x[0]),
            'All descendants of each distinct grandparent')
    w,diag = seed.initialize(t,x,v)
    room = t.allocation(x[-1],w)['next_bonds'][:,0]-t.m.p.debt_floors[0]
    bound = np.abs(room)<=1.e-8
    result = dict(roots=len(x[0]),leaves=len(mask),initializer=diag,
                  retained=int((mask & bound).sum()), added=int((~mask & bound).sum()),combined=None)
    if diag['limit']<=base.P['internal']:
        warm = [*v[:-1],w]
        result['frozen'] = base.check(t,x,warm)
        result['combined'] = base.solve(t,x,warm)
    return result


def project(prior,root):
    seed.verify(read(seed.PUBLIC))
    stamp = code()
    t = base.six.parallel.live_arrival.system(prior.parent,1,'near','B')
    out = {}
    for k in (4,5):
        record = read(root/f'violation637_{k}.json')
        folder = root/'runs636'/f'pair{k}'
        head = read(folder/'registration.json')
        audit,sha = base.verified.record(folder,head,k)
        require(not audit['passed'] and head['sha256_lf']==fingerprints(base.verified.alt.high.FILES)
                and record['receipt']==digest(folder/'review.json')
                and record['sha256_lf']==fingerprints(base.verified.alt.check.FILES)
                and record['summary']==base.verified.alt.check.summarize(record['results']),'Same signed inputs')
        ids,other = [a['issues']['debt_W']['6']['rows'] for a in record['results']]
        require(ids==other and len(ids)=={4:254,5:285}[k],'Whole original tail')
        x,v = base.subset(*base.six.load(folder/'tree.npz',sha),ids,2)
        with base.six.d5.model.installed(t,'both'),base.verified.alt.tp.terminal(t),np.errstate(all='raise',under='ignore'):
            out[str(k)] = diagnose(t,x,v,ids)
        print(k,out[str(k)],flush=True)
    require(stamp==code(),'Stable local diagnostics')
    return dict(id=649,source=stamp,groups=out)


def steps(path):
    require(len(path)<=18 and all(a in {2.**(-j) for j in range(11)} for a in path),
            'Original iteration cap and step grid')


def finite(item,n,depth):
    level,kind,row = item['peak_at']
    require(0<=level<=depth and kind in ('raw','score') and 0<=row<32 and
            0<=item['bound']<=n and np.isfinite([item['limit'],item['leaf_min']]).all() and
            item['limit']>=0. and (item['dynamic_min'] is None if not depth else
                                  np.isfinite(item['dynamic_min'])), 'Finite local diagnostics')


def matched(case,depth,original):
    size = case['leaves']
    require(case['roots' if depth==2 else 'parents']==original['roots'] and
            size==original['leaves'] and depth==original['depth'], 'Same ancestor set sizes')
    init = case['initializer']
    finite(init,size,0)
    steps(init['steps'])
    trial = case['combined']
    key = 'frozen' if depth==2 else 'frozen_parent'
    require((trial is not None)==(init['limit']<=1.e-10)==(key in case), 'Respect failed initialization')
    if trial is None:
        return
    finite(case[key],size,depth)
    steps(trial['steps'])
    if trial['first_full'] is not None:
        finite(trial['first_full'],size,depth)
    finite(trial['final'],size,depth)
    require(trial['stop'] in ('cap','internal','backtrack') and case[key]['limit']==trial['initial']
            and (trial['stop']!='internal' or trial['final']['limit']<=1.e-10)
            and (trial['stop']!='cap' or len(trial['steps'])==18),'Reconcile internal stopping')


def verify(data):
    a,b = read(base.PUBLIC),read(seed.PUBLIC)
    base.verify(a)
    seed.verify(b)
    require(data['id']==649 and data['source']==code() and set(data['groups'])=={'4','5'},'Both new blocks')
    for k,c in data['groups'].items():
        old = a['groups'][k]
        matched(b['groups'][k],1,old[1])
        matched(c,2,old[2])
        require(0<=c['retained']<=old[0]['leaves'] and 0<=c['added']<=c['leaves']-old[0]['leaves']
                and c['retained']+c['added']==c['initializer']['bound'],'Initial binding overlap')
    return base.verified.release.previous.hash_object(data)


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--base',type=Path)
    cli.add_argument('--private',type=Path)
    cli.add_argument('--publish',action='store_true')
    args=cli.parse_args()
    require(bool(args.base)==bool(args.private),'Both private archives')
    data=project(args.base,args.private) if args.private else None
    if args.publish:
        require(data is not None,'Private replay required')
        verify(data)
        write_json(PUBLIC,data)
    signed=read(PUBLIC)
    if data is not None:
        require(signed==data,'Same initialization diagnostic')
    print('Private numerical checks' if data else 'Portable checks',verify(signed))
