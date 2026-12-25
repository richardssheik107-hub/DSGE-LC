"""Complete inventory regression for the enriched projection with independent date shards."""
import argparse
from pathlib import Path

import numpy as np

from . import sc_rich as rich, sc_repeat as repeat
from .record import VERIFY,check_hashes,digest,fingerprints,finish,private_directory,read,require,write_json

end = repeat.end
PLAN = {"split":3,"states":20480,"limit":1e-8,"settlement":1e-12,"label":"separate","scope":"All inherited initial goods states from 269; compare 293 and the single enriched rule using the exact same states. Previously observed tests, no tuning."}
FILES = list(dict.fromkeys([*rich.FILES,*repeat.FILES,repeat.OUT,Path(__file__).resolve()]))
OUT = VERIFY/'lc_evidence_sc_rich_grid_20261225.json'
L = PLAN['label']


def shard(base,old,night,source,out,fit,index):
    folder = out/str(index)
    private_directory(folder)
    m,f,c = rich.frozen(base,old,night,fit)
    meta = dict(plan=PLAN,sha256_lf=fingerprints(FILES),part=index,policy=c['policy'],sample=c['sample'],
                correction=c['correction'])
    previous = end.old_group(L)['audit']
    for j,t in enumerate(end.ii.pb.dates()):
        if j%PLAN['split']!=index:
            continue
        orig = end.ii.pb.folder(source,4,L)/f't{t}.npz'
        sha = previous['dates'][str(t)]['file']
        require(sha==digest(orig),'Source')
        with np.load(orig,allow_pickle=False) as a:
            states,columns = a['state'],a['columns']
        require(states.shape==(8,16,16,27),'All states')
        names,v = end.ii.evaluate(m,f,states.reshape(-1,16,27))
        require(names==list(columns),'Ledger')
        data = {k:w.reshape(8,16,16,*w.shape[2:]) for k,w in v.items()}
        path = folder/orig.name
        with path.open('xb') as h:
            np.savez_compressed(h,state=states,columns=columns,**data)
        write_json(path.with_suffix('.json'),dict(meta=meta,t=t,file=digest(path),source=sha))
        u = end.verify(path,meta,orig,t)
        print(index,t,u['before'],u['after'],u['peak'],flush=True)
    write_json(folder/'done.json',meta)


def collect(source,prior,root,fit,out):
    private_directory(out)
    ref = repeat.validate(read(repeat.OUT))
    prev = next(v for v in ref['stress'] if v['label']==L)
    require(prev['after']==0 and prev['archive']==digest(prior/L/'index.json'),'Comparison')
    original = end.old_group(L)['audit']
    c = read(fit/'metadata.json')
    check_hashes(c,rich.FILES)
    require(digest(fit/'rule.npz')==c['correction'] and digest(fit/'training.npz')==c['sample']
            and prev['correction']==c['prior'][2] and prev['policy']==c['policy'],'Numerical lineage')
    table,errors = [],[]
    for j,t in enumerate(end.ii.pb.dates()):
        idx = j%PLAN['split']
        folder = root/str(idx)
        meta = read(folder/'done.json')
        check_hashes(meta,FILES)
        require(meta['plan']==PLAN and meta['part']==idx and
                all(meta[k]==c[k] for k in ('policy','sample','correction')),'One rule')
        orig = end.ii.pb.folder(source,4,L)/f't{t}.npz'
        a,b = prior/L/orig.name,folder/orig.name
        require(digest(orig)==original['dates'][str(t)]['file'] and
                digest(a)==read(prior/L/'index.json')['blocks'][j]['file'],'Archives')
        s = end.verify(b,meta,orig,t)
        with np.load(a,allow_pickle=False) as x,np.load(b,allow_pickle=False) as y:
            np.testing.assert_array_equal(x['state'],y['state'])
            np.testing.assert_array_equal(x['columns'],y['columns'])
            s['expanded'] = float(x['peak'].max())
            s['max_rel'] = {k:float(abs(y[k]/x[k]-1.).max()) for k in ('q','spot','forward','inv')}
            for arm,p,sign in np.argwhere(end.ii.flags(y)):
                k = arm,p,sign
                errors.append(dict(month=t,arm=arm,path=p,sign=sign,peak=y['peak'][k],
                                   column=y['columns'][abs(y['raw'][k]).argmax()]))
        table.append(s)
    v = validate(dict(plan=PLAN,sha256_lf=fingerprints(FILES),policy=c['policy'],correction=c['correction'],
                      sample=c['sample'],prior=prev['correction'],blocks=table,n=len(table)*2048,
                      peak=max(r['peak'] for r in table),failed=sum(r['after'] for r in table)))
    require(v['failed']==len(errors),'Failures')
    return finish(out,v,{'failures.csv':errors} if errors else {})


def validate(v):
    check_hashes(v,FILES)
    r = v['blocks']
    pub = next(x for x in read(repeat.OUT)['stress'] if x['label']==L)
    require(v['plan']==PLAN and [x['t'] for x in r]==list(end.ii.pb.dates()) and v['n']==20480
            and v['prior']==pub['correction']!=v['correction'] and v['policy']==pub['policy']
            and v['peak']==max(x['peak'] for x in r) and max(x['expanded'] for x in r)==pub['peak']
            and v['failed']==sum(x['after'] for x in r) and sum(x['before'] for x in r)==pub['before'],
            'Matching support')
    for x in r:
        require(0<=x['remained']<=x['before'] and sum(x['by_arm'])==x['after']==x['remained']+x['new']
                and len(x['by_arm'])==8 and max(x['by_arm'])<=256,'Grid')
        repeat.limits(x,'after')
    return v


if __name__=='__main__':
    p = argparse.ArgumentParser()
    for k in ('base','old','night','prior','out','source','fit','dest'):
        p.add_argument('--'+k,type=Path)
    p.add_argument('--shard',type=int,choices=range(PLAN['split']))
    p.add_argument('--publish',action='store_true')
    a = p.parse_args()
    if a.shard is not None:
        shard(a.base,a.old,a.night,a.source,a.out,a.fit,a.shard)
    else:
        v = collect(a.source,a.prior,a.out,a.fit,a.dest)
        if a.publish:
            write_json(OUT,v)
