"""#435. Earlier operating capacity versus current installed capital at the same plan."""
import argparse
from pathlib import Path

import numpy as np

from . import live_scale_decision as h
from .record import (ROOT, VERIFY, require, read, rows, months, check_hashes, fingerprints,
                     private_directory, digest, finish)

DOC = ROOT/'references/lc_evidence_live_running_lines_20261225.json'
P = read(DOC)
OUT = VERIFY/DOC.name
FILES = [*h.FILES,h.OUT,DOC,Path(__file__).resolve()]
same,src = h.same,h.src
DATES = months(*P['dates'])
OLD = ['plan_only','capital_plan']
FIELDS = [*h.names,'mica','salt','sc_mix']


def series(study,version):
    route = h.net.p.scale
    f = study/'真实校准_20261225'/('工艺'+version)/'routes.csv'
    pin = read(route.PRIOR['emp_routes'])['local_sha256']['routes.csv']
    data = rows(f,pin)
    require(route.ROUTES==['sc','mica','salt'] and [r['month'] for r in data][-24:]==
            ['2024-07',*DATES],'SC, mica, brine and calendar')
    q,u = [np.array([[float(r[k+s]) for k in route.ROUTES] for r in data]) for s in ['_t','_pct']]
    c = 100.*q/u
    b = (np.log(c[17:40])-np.log(c[5:28]))/12.
    same(b,np.stack([np.diff(np.log(c[t-14:t-1]),axis=0).mean(0) for t in range(19,42)]))
    inputs = h.inputs(study,version)
    y = np.diff(np.log(np.column_stack([c.sum(1),q.sum(1)/c.sum(1),q,q[:,0]/q[:,1:].sum(1)]))[-24:],axis=0)
    for a in inputs[1].values():
        same(a[:,1],y[:,0]+y[:,1])
    same(inputs[4],(np.log(c.sum(1)[17:40])-np.log(c.sum(1)[5:28]))/12.)
    return inputs,b,y


def active(w,g,route,arm):
    require(w.shape==route.shape==(3,) and w.min()>0. and arm in P['arms'],'Active slices')
    delta = np.full(3,g) if arm=='common' else route+g-np.log(w@np.exp(route)/w.sum())
    same(w@np.exp(delta)/w.sum(),np.exp(g))
    if arm=='routes':
        same(np.diff(delta),np.diff(route))
    return delta


def initial(t,g,plan,detail,arm):
    s = h.initial(t,g,plan)
    if arm not in OLD:
        m = t.m
        c = s[20:23].copy()
        w = c*m.shares
        previous = (c*(m.other+m.ded*m.mix)).sum()*m.usable
        same(previous,m.usable*w.sum())
        s[20:23] *= np.exp(active(w,g,detail,arm))
        now = (s[20:23]*(m.other+m.ded*m.mix)).sum()*m.usable
        same(np.log(now/previous),g)
        np.testing.assert_array_equal(np.delete(t.center,[6,17,20,21,22]),
                                      np.delete(s,[6,17,20,21,22]))
    return s


def projection(t,v):
    a = h.physical(t,v)
    (out,rate,stock,total),z = h.net.p.scale.allocations(t.m,t.s[None],v[0])
    y = out[0]
    same(y.sum(),a[1])
    same(a[4],np.sum(y/rate[0]))
    same(y[0],a[6])
    require(y.min()>0. and z['space'].min()>=-src.base.op.T['raw'],'Physical quantities')
    return a,np.r_[y[1:],y[0]/y[1:].sum()],int((abs(z['space'])<=src.base.op.T['raw']).sum())


def solve_root(t,b,ref,idx,arm,i,folder,g,signal,detail,solve):
    log,seed = [],b
    old = arm in OLD
    for stage,frac in [('direct',1.),('half',.5),('retry',1.)]:
        t.s = initial(t,g*frac,signal*frac,detail*frac,arm)
        path = folder/arm/f'm{i:02}'/stage
        meta = dict(index=idx,rule=arm,month=i,stage=stage,capital=g*frac,plan=signal*frac,
                    source=t.origin,policy=t.artifact,sha256_lf=fingerprints(h.FILES if old else FILES))
        if not old:
            meta['routes'] = (detail*frac).tolist()
        if solve and not old and not (path/'audit.json').exists():
            r,v = src.solve(t,path,meta,seed)
        else:
            r,v = src.recover(t,path,meta,True)
        log.append(dict(audit=digest(path/'audit.json'),seed=stage,**{k:r[k] for k in
                           ('check','limit','accepted','error') if k in r}))
        if stage=='half':
            if v is None:
                break
            seed = v
        elif v is not None:
            z,d,hits = projection(t,v)
            y = np.r_[h.values(ref[0],z,0.),np.log(d/ref[1])]
            same(y[9],g)
            same(y[1],y[4]+y[5])
            return y,hits,log
    return None,None,log


def run(study,idx,version,archive,solve):
    (plan,targets,windows,_,growth,_),detail,_ = series(study,version)
    t,b,*_ = src.build(study,idx,version)
    t.s = t.center.copy()
    ref = projection(t,b)
    home = study/'实据校核_20261225'
    folder = home/('扩张决策复核'+version)/f'c{idx}'
    prior = read(folder/'audit.json')
    h.check_hashes(prior,h.FILES)
    official = h.validate(read(h.OUT))['cases'][idx]
    require(prior['tests']==official['tests'] and prior['scores']==official['scores'],'#429 pair')
    previous = {(v['rule'],v['month']):v for v in rows(folder/'scale.csv',prior['local_sha256']['scale.csv'])}
    table,stats = [],{}
    for arm in [*OLD,*P['arms']]:
        calls = []
        history = (home/'扩张决策A' if arm in OLD else archive)/f'c{idx}'
        for i,m in enumerate(DATES):
            g = 0. if arm=='plan_only' else growth[i]
            y,hits,log = solve_root(t,b,ref,idx,arm,i,history,g,plan[i],detail[i],solve)
            calls.extend(log)
            if arm in OLD:
                old = previous[arm,m]
                require((old['passed']=='True')==(y is not None),'Same appointments')
                if y is not None:
                    same(y[:len(h.names)],[float(old[n]) for n in h.names])
            table.append(dict(arm=arm,month=m,capital=g,signal=plan[i],hits=hits,passed=int(y is not None),
                       **dict(zip(FIELDS,[None]*len(FIELDS) if y is None else y,strict=True))))
            print('Lines',idx,arm,i,y is not None,flush=True)
        stats[arm] = dict(**h.ref.panel.archive.stats.summary(calls),
                          targets=sum(r['passed'] for r in table if r['arm']==arm))
        if arm in OLD:
            require(stats[arm]==official['tests'][arm],'Unchanged baseline witnesses')
    return dict(index=idx,origin=t.origin,tests=stats,sha256_lf=fingerprints(FILES)),table


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--study',type=Path,required=True)
    p.add_argument('--version',choices=['A','B'],required=True)
    p.add_argument('--index',type=int,choices=P['cases'],required=True)
    p.add_argument('--archive',type=Path,required=True)
    p.add_argument('--dest',type=Path,required=True)
    p.add_argument('--solve',action='store_true')
    args = p.parse_args()
    require(not args.dest.resolve().is_relative_to(ROOT) and
            not args.archive.resolve().is_relative_to(ROOT),'Private diagnostics')
    folder = private_directory(args.dest/f'c{args.index}')
    result,table = run(args.study,args.index,args.version,args.archive,args.solve)
    finish(folder,result,{'decisions.csv':table})
