"""#647. Locate boundary stiffness without writing back any subtree."""
from pathlib import Path
import argparse
import numpy as np
from . import dispatch_terminal_release as verified, live_continuation as dynamic
from .record import ROOT, read, require, digest, fingerprints, write_json

REG = ROOT/'references/lc_evidence_dispatch_boundary_blocks_20261228.json'
PUBLIC = ROOT/'docs/validation/lc_evidence_dispatch_boundary_blocks_20261228.json'
FILES = list(dict.fromkeys([*verified.FILES,verified.BASELINE,*dynamic.FILES,REG,Path(__file__).resolve()]))
six = verified.six
P = dynamic.P


def source():
    f = fingerprints(FILES)
    return dict(files=len(f),sha256_lf=verified.release.previous.hash_object(f))


def subset(x,v,indices,depth):
    require(depth in (0,1,2) and len(x)==len(v)==7 and len(indices)>0
            and list(indices)==sorted(set(indices)) and min(indices)>=0 and max(indices)<8**6,
            'Original complete address list')
    rows = np.unique(np.asarray(indices)//8**depth)
    states,controls = [],[]
    for j in range(6-depth,7):
        states.append(x[j][rows].copy())
        controls.append(v[j][rows].copy())
        if j<6:
            rows = (rows[:,None]*8+np.arange(8)).ravel()
    require(np.isin(indices,rows).all(),'Every initial violation included')
    return states,controls


def check(t,x,v):
    record = t.measure(x,v)
    maximum, binding, slack, room = 0.,0,None,None
    where = None
    for j,(a,b) in enumerate(zip(x,v,strict=True)):
        z = t.allocation(a,b)
        margin = z['next_bonds'][:,0]-t.m.p.debt_floors[0]
        if j==len(v)-1:
            room = float(margin.min())
            binding = int((abs(margin)<=1.e-8).sum())
            errors = [t.residual(a,b,scaled=d) for d in (False,True)]
        else:
            slack = float(margin.min()) if slack is None else min(slack,float(margin.min()))
            np.testing.assert_allclose(t.move(a,z).reshape(-1,t.ns),x[j+1],atol=1.e-11,rtol=0.)
            later = t.allocation(x[j+1],v[j+1])
            errors = [t.equations(a,z,later,d) for d in (False,True)]
        for kind,e in zip(('raw','score'),errors,strict=True):
            values = abs(e.reshape(len(a),32)).max(0)
            peak = float(values.max())
            require(abs(peak-record[kind][j])<=1.e-11,'Independent maximum on the entire level')
            if peak>maximum:
                maximum = peak
                where = [j,kind,int(values.argmax())]
    require(abs(maximum-record['limit'])<=1.e-11,'Native and normalized peak')
    return dict(limit=record['limit'],peak_at=where,dynamic_min=slack,leaf_min=room,bound=binding)


def solve(t,x,v):
    require((P['iterations'],P['backtrack'],P['internal'])==(18,10,1.e-10),'Unchanged #373 criteria')
    status = t.measure(x,v)
    origin = status['limit']
    full,accepted,stop = None,[],'cap'
    for i in range(P['iterations']):
        if status['limit']<=P['internal']:
            stop='internal'
            break
        step = t.eliminate(x,v)
        for j in range(P['backtrack']+1):
            alpha = 2.**(-j)
            try:
                a,b = t.trial(x,v,step,alpha)
                trial = t.measure(a,b)
            except (ValueError,ArithmeticError,RuntimeWarning):
                continue
            if i==0 and j==0:
                full = check(t,a,b)
            if trial['merit']<status['merit']:
                accepted.append(alpha)
                x,v,status = a,b,trial
                break
        else:
            stop='backtrack'
            break
    return dict(initial=origin,first_full=full,steps=accepted,stop=stop,final=check(t,x,v))


def pair_test(base,root,k):
    file = root/f'violation637_{k}.json'
    diag = read(file)
    folder = root/'runs636'/f'pair{k}'
    head = read(folder/'registration.json')
    audit, sha = verified.record(folder,head,k)
    require(head['sha256_lf']==fingerprints(verified.alt.high.FILES)
            and head['pair']==k and not audit['passed'] and diag['receipt']==digest(folder/'review.json')
            and diag['sha256_lf']==fingerprints(verified.alt.check.FILES)
            and diag['summary']==verified.alt.check.summarize(diag['results']),'Original rejection')
    a,b = [q['issues']['debt_W']['6']['rows'] for q in diag['results']]
    require(a==b and len(a)=={4:254,5:285}[k],'Same two original signs')
    x,v = six.load(folder/'tree.npz',sha)
    samples = [subset(x,v,a,h) for h in range(3)]
    del x,v
    t = six.parallel.live_arrival.system(base.parent,1,'near','B')
    results = []
    with six.d5.model.installed(t,'both'),verified.alt.tp.terminal(t),np.errstate(all='raise',under='ignore'):
        for depth,(x,v) in enumerate(samples):
            ans = solve(t,x,v)
            results.append(dict(depth=depth,roots=len(x[0]),leaves=len(x[-1]),**ans))
            print(k,depth,ans['stop'],len(ans['steps']),ans['final'],flush=True)
    return results


def project(base,root):
    verified.verify(read(verified.BASELINE),baseline=True)
    code = source()
    groups = {str(k):pair_test(base,root,k) for k in (4,5)}
    require(code==source(),'Unchanged comparison')
    return dict(id=647,source=code,groups=groups)


def verify(body):
    require(body['id']==647 and body['source']==source() and set(body['groups'])=={'4','5'},
            'Two registered rejected candidates')
    for k,rows in body['groups'].items():
        require([z['depth'] for z in rows]==list(range(3)) and
                rows[0]['leaves']=={'4':254,'5':285}[k],'All terminal positions')
        for r in rows:
            require(r['roots']*8**r['depth']==r['leaves']>=rows[0]['leaves']
                    and r['stop'] in ('cap','internal','backtrack') and
                    r['initial']>1.e-8 and len(r['steps'])<=18 and
                    all(a in {2.**(-j) for j in range(11)} for a in r['steps']),
                    'Complete blocks and fixed search')
            for check in [r['final'],r['first_full']]:
                if check is None:
                    continue
                require(np.isfinite([check['limit'],check['leaf_min']]).all()
                        and 0<=check['bound']<=r['leaves'] and check['limit']>=0.
                        and (r['depth']==0)==(check['dynamic_min'] is None),
                        'Finite numerical diagnostics')
            if r['stop']=='internal':
                require(r['final']['limit']<=1.e-10,'Original stopping criterion')
    return verified.release.previous.hash_object(body)


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--base',type=Path)
    cli.add_argument('--private',type=Path)
    cli.add_argument('--publish',action='store_true')
    args = cli.parse_args()
    require(bool(args.base)==bool(args.private),'Both private archives')
    data = project(args.base,args.private) if args.private else None
    if args.publish:
        require(data is not None,'Private replay required')
        verify(data)
        write_json(PUBLIC,data)
    signed = read(PUBLIC)
    if data is not None:
        require(signed==data,'Same boundary diagnostic')
    print('Private numerical checks' if data else 'Portable checks',verify(signed))
