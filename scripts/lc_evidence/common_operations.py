"""Common-random-number comparison of three separately solved sixth-order policies."""
import argparse
import json
from pathlib import Path
import numpy as np

from . import revision_paths as rev
from .record import (VERIFY,read,rows,require,check_hashes,fingerprints,
                     digest,close,private_directory,finish,write_json)

op,rr = rev.op,rev.op.rr
FILES = list(dict.fromkeys([*rev.FILES,rev.OUT,rr.OUT,Path(__file__).resolve()]))
OUT = VERIFY/'lc_evidence_common_operations_20261220.json'
PLAN = dict(seed=op.PLAN['first_seed'],paths=32,months=69,level=6,window=[35,63],
            cases=['R26','O114','R116'],kernel=16,limit=1e-8,settle=1e-12,
            note='Same random tapes, order and dates, model-specific stationary portfolios. '
                 'Use original T6 levels, no denominator re-expansion, no numerical root corrections.')


def draw():
    return np.random.default_rng(PLAN['seed']).integers(16,size=(PLAN['paths'],PLAN['months']))


def policy(folder,name):
    if name=='R26':
        m = rr.guard.engine().load(folder)
        require(read(rr.OUT)['support']['weights']['6']==digest(folder),'R26')
        return m,rr.base.rat.Frozen(m,False),rr
    if name=='O114':
        m = op.jets.load(folder)
        mod = op.replay()
    else:
        require(name=='R116' and rev.validate(read(rev.OUT))['weights']==digest(folder),'R116')
        m = rev.rule.engine().load(folder)
        mod = op.replay()
        mod.au = rev.SimpleNamespace(audit=rev.audit,two_step=op.au.old.two_step)
        mod.FIELDS = [*mod.FIELDS,'revision']
    return m,op.au.rat.Frozen(m,False),mod


def files(base,e):
    return [base/'合同与生产_20261220/备货敏感性七阶/order6.npz',
            e/'产线政策/order6.npz',e/'改排政策/order6.npz']


def fields(trace):
    shape = draw().shape
    ordered = sorted(trace,key=lambda r:(int(r['path']),int(r['t'])))
    require(len(trace)==np.prod(shape) and all(int(r['t'])==j%shape[1] and
            int(r['path'])==j//shape[1] for j,r in enumerate(ordered)),'Path IDs')
    def values(name):
        return np.array([float(r[name]) for r in ordered]).reshape(shape)
    require(np.array_equal(values('sign'),draw()),'Sign sequence')
    return {k:values(k) for k in rr.FIELDS+['active','revision'] if k in ordered[0]}


def report(z):
    def diff(k,i=34,j=63):
        x = np.diff(np.log(z[k][:,i:j]),axis=1)
        return x-x.mean(axis=1,keepdims=True)
    p,l,q,K = diff('spot'),diff('spot',33,62),diff('q'),diff('capacity')
    f = np.log((z['revision'][:,35:63] if 'revision' in z else z['planned'][:,34:62])/z['q'][:,34:62])
    f -= f.mean(axis=1,keepdims=True)
    def scores(a):
        den = np.sqrt((q*q).sum(1)*(a*a).sum(1))
        def part(x):
            return float(np.sum(a*x)/(np.linalg.norm(a)*np.linalg.norm(q)))
        def per(x):
            return (a*x).sum(1)/den
        return dict(total=part(q),plan=part(f),miss=part(q-f),effective=part(K),load=part(q-K),
                    toll_log=part(diff('toll')),positive=int(sum(per(q)>0))),per(q)
    now,r = scores(p)
    lag,b = scores(l)
    n = np.sqrt(len(p)*(p.shape[1]-1))
    stock = {j:float(np.mean(z[j][:,35:63]/z['q'][:,35:63])) for j in
                 ('physical','inv','earmarked','client')}
    vals = dict(spot=float(np.linalg.norm(p)/n),quantity=float(np.linalg.norm(q)/n),
                price_ratio=float(np.linalg.norm(p)/np.linalg.norm(q)),now=now,lag=lag,
                inventory=stock,minimum=float(z['inv'].min()),
                lag_residual=float(np.sum(l*(q-f))/np.sum(q*q)))
    return vals,np.column_stack((r,b))


def margins(t):
    return dict(n=len(t),max=float(max(t)),min=float(min(t)),mean=float(np.mean(t)),
                median=float(np.median(t)),higher=int(np.sum(t>0)),
                mcse=float(np.std(t,ddof=1)/np.sqrt(len(t))))


def validate(v):
    check_hashes(v,FILES)
    require(v['plan']==PLAN and list(v['cases'])==PLAN['cases'],'Scope')
    ok = True
    for name,r in v['cases'].items():
        a = r['checks']
        require(a['requested']==2208==a['attempted']+a['after_stop'] and
                a['attempted']==a['passed']+a['failed_rows'],'Record')
        ok = ok and a['passed']==2208
        if a['passed']==2208:
            require(a['peak']<=1.e-8 and a['settlement']<=1.e-12 and a['minimum_slack']>0,'Domain')
            z = r['observations']
            for j in ('now','lag'):
                w = z[j]
                close(w['total'],w['plan']+w['miss'])
                close(w['total'],w['effective']+w['load'])
            i = z['inventory']
            close(i['physical'],i['inv']+i['earmarked']+i['client'])
    require(v['complete']==ok and len(v['paired'])==(3 if ok else 0),'Comparisons')
    return v


def run(base,e,out):
    private_directory(out)
    sig = fingerprints(FILES)
    tapes = draw()
    cases,paths,outputs,paired = {},{},{},{}
    reference = None
    for name,file in zip(PLAN['cases'],files(base,e),strict=True):
        m,f,mod = policy(file,name)
        require(len(m.real)==6 and np.array_equal(m.prob,np.ones(16)/16),'Degree or mass')
        key = [m.eps.tolist(),list(m.p.shock_scales),list(m.p.shock_persistence),
               m.base[:14].tolist(),m.base[17:20].tolist()]
        if reference is None:
            reference = key
        require(all(np.allclose(v,w,atol=1.e-12,rtol=0.) for v,w in zip(key,reference,strict=True)),
                'Matched physical states')
        history = []
        if name=='R116':
            prev = rev.validate(read(rev.OUT))
            file0 = e/'改排冻结/observations.csv'
            history = [r for r in rows(file0,prev['local_sha256'][file0.name]) if r['tag']=='fresh']
            check = prev['paths']['fresh']
        else:
            check = mod.follow(m,f,'fresh',1,tapes,history,[])
            for r in history:
                r['raw'] = json.dumps(r['raw'],allow_nan=False)
            outputs[name+'.csv'] = history
        cases[name] = dict(policy=digest(file),checks=check)
        if check['passed']==tapes.size:
            z,by = report(fields(history))
            cases[name]['observations'] = z
            paths[name] = by
            if name=='R116':
                for j in ('now','lag'):
                    close(z[j]['total'],check['projection'][j]['total'])
                    close(z[j]['plan'],check['projection'][j]['updated'])
            print(name,check['peak'],z['now']['total'],z['lag']['total'],flush=True)
    if len(paths)==3:
        for a,b in [('O114','R26'),('R116','O114'),('R116','R26')]:
            d = paths[a]-paths[b]
            paired[a+'_'+b] = dict(now=margins(d[:,0]),lag=margins(d[:,1]))
        outputs['pairs.csv'] = [dict(path=i,tape=json.dumps(tapes[i].tolist()),
            **{k+'_'+t:float(a[i,j]) for k,a in paths.items() for j,t in enumerate(['now','lag'])})
            for i in range(len(tapes))]
    v = validate(dict(sha256_lf=sig,plan=PLAN,complete=len(paths)==3,cases=cases,paired=paired))
    return finish(out,v,outputs)


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    for name in ('base','e','out'):
        cli.add_argument('--'+name,type=Path,required=True)
    cli.add_argument('--publish',action='store_true')
    a = cli.parse_args()
    v = run(a.base,a.e,a.out)
    if a.publish:
        write_json(OUT,validate(v))
