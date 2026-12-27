"""#648. Compare a uniform projected leaf initialization locally, never edit a saved tree."""
import argparse
from pathlib import Path
import numpy as np
from . import dispatch_boundary_blocks as base
from .record import ROOT,read,digest,require,fingerprints,write_json

REG = ROOT/'references/lc_evidence_dispatch_boundary_seed_20261228.json'
PUBLIC = ROOT/'docs/validation/lc_evidence_dispatch_boundary_seed_20261228.json'
FILES = [*base.FILES, REG, Path(__file__).resolve()]
P = base.P


def code():
    f = fingerprints(FILES)
    return dict(files=len(f),sha256_lf=base.verified.release.previous.hash_object(f))


def initialize(t,x,v):
    """Use the same Newton step and merit at every leaf, including the siblings."""
    a,b = [x[-1]],[v[-1].copy()]
    state = t.measure(a,b)
    steps = []
    for i in range(P['iterations']):
        if state['limit']<=P['internal']:
            break
        update = t.eliminate(a,b)
        for j in range(P['backtrack']+1):
            alpha = 2.**(-j)
            try:
                y,w = t.trial(a,b,update,alpha)
                trial = t.measure(y,w)
            except (ValueError,ArithmeticError,RuntimeWarning):
                continue
            if trial['merit']<state['merit']:
                steps.append(alpha)
                a,b,state = y,w,trial
                break
        else:
            break
    np.testing.assert_array_equal(x[-1],a[0])
    return b[0],dict(steps=steps,**base.check(t,a,b))


def diagnose(t,x,v):
    new,diag = initialize(t,x,v)
    result = dict(parents=len(x[0]),leaves=len(x[-1]),initializer=diag,combined=None)
    if diag['limit']<=P['internal']:
        warm = [v[0],new]
        result['frozen_parent'] = base.check(t,x,warm)
        result['combined'] = base.solve(t,x,warm)
    return result


def project(prior,root):
    base.verified.verify(read(base.verified.BASELINE),baseline=True)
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
                and record['summary']==base.verified.alt.check.summarize(record['results']),'Same original decisions')
        ids,other = [a['issues']['debt_W']['6']['rows'] for a in record['results']]
        require(ids==other and len(ids)=={4:254,5:285}[k],'Original block selection')
        x,v = base.subset(*base.six.load(folder/'tree.npz',sha),ids,1)
        with base.six.d5.model.installed(t,'both'),base.verified.alt.tp.terminal(t),np.errstate(all='raise',under='ignore'):
            out[str(k)] = diagnose(t,x,v)
        print(k,out[str(k)],flush=True)
    require(stamp==code(),'Stable local diagnostics')
    return dict(id=648,source=stamp,groups=out)


def verify(data):
    require(data['id']==648 and data['source']==code() and set(data['groups'])=={'4','5'},'Both panels')
    for k,c in data['groups'].items():
        require(c['parents']=={'4':96,'5':111}[k] and c['leaves']==8*c['parents'] and
                (c['combined'] is not None)==(c['initializer']['limit']<=P['internal']) and
                len(c['initializer']['steps'])<=P['iterations'],'Complete sibling set and initial gate')
        if c['combined'] is not None:
            require(c['frozen_parent']['limit']==c['combined']['initial'] and
                    np.isfinite(c['combined']['final']['limit']) and
                    c['combined']['final']['limit']>=0.,'Complete re-solve at the same parent state')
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
