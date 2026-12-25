"""Same price, inventory and futures measurements under three distinct output mappings."""
import argparse
from pathlib import Path

import numpy as np

from . import sc_targets as t
from .record import (VERIFY,check_hashes,digest,fingerprints,finish,private_directory,
                     read,require,write_json)

OUT = VERIFY/'lc_evidence_sc_market_20261225.json'
FILES = [*t.FILES,Path(__file__).resolve()]
PLAN = t.PLAN
CONFIG = [(group,l) for group in PLAN['groups'] for l in PLAN['supply' if group=='supply' else 'tags']]
COLS = t.rm.PLAN['labels']


def destination(out,group,l):
    require((group,l) in CONFIG,'Declared')
    return out/group/l


def prepare(base,night,archive,expanded,supply,out,group,label):
    path = destination(out,group,label)
    private_directory(path)
    grid,origin = t.targets(base,night,archive)
    meta = dict(sha256_lf=fingerprints(FILES),plan=PLAN,group=group,label=label,origin=origin,
                columns=COLS,inputs={},error={},targets={})
    blocks = []
    for d in PLAN['designs']:
        h,z,m = t.frozen(night/'交互A',expanded,supply,group,label,d)
        a,b,err = t.model_windows(z,m,d)
        meta['inputs'][d] = {k:h[k] for k in ('archive','policy','correction','failures','points')}
        meta['error'][d] = err
        blocks.append((a,b))
    data = dict(flags=np.concatenate([b for a,b in blocks]))
    for (r,v),g in grid.items():
        key = r+'_'+v
        data[key] = g
        meta['targets'][key] = g[origin,0].tolist()
        for w in PLAN['stock']:
            data[key+'_'+str(w)] = np.vstack([a[r,v,w] for a,b in blocks])
    file = path/'windows.npz'
    with file.open('xb') as h:
        np.savez_compressed(h,**data)
    write_json(path/'summary.json',dict(**meta,sha=digest(file)))
    print(group,label,'prepared',flush=True)


def check_support(g,x,bad):
    lo,hi = g.min((0,1)),g.max((0,1))
    ok = (x>=lo)&(x<=hi)
    full = ok[:,:4].all(1)
    vol = ok[:,7:].all(1)
    scales = lo[7:]/x[:,7:]
    span = scales.max(1)/(hi[7:]/x[:,7:]).min(1)
    require(x.shape==(352,11) and np.all(x[:,7:]>0.) and np.isfinite(x).all(),'Fixed histories')
    tests = []
    for i in np.flatnonzero(full):
        r = t.mo.support(g[:,:,:4],x[i,:4])
        tests.append(dict(row=int(i),failed=bool(bad[i]),**r))
    inside = [r for r in tests if r['distance']<=t.mo.EPS]
    return dict(n=len(x),bad=int(bad.sum()),single=ok.sum(0).tolist(),joint=int(full.sum()),
                joint_bad=int((full&bad).sum()),volume=int(vol.sum()),eight=int((full&vol).sum()),
                hull=len(inside),hull_bad=sum(int(r['failed']) for r in inside),
                clock=sum(int(r['clocks']>0) for r in tests),common=int((span<=1.).sum()),
                best_ratio=float(span.min()),min_multiplier=scales.min(0).tolist(),
                med=np.median(x,axis=0).tolist()),tests


def verify(folder,group,label):
    path = destination(folder,group,label)
    rec = read(path/'summary.json')
    check_hashes(rec,FILES)
    f = path/'windows.npz'
    require((rec['group'],rec['label'])==(group,label) and rec['plan']==PLAN and rec['columns']==COLS
            and digest(f)==rec['sha'] and max(rec['error'].values())<1.e-12,'Frozen window data')
    return rec,f


def assemble(folder,groups=CONFIG):
    records,detail,inside,targets,first = [],[],[],{},{}
    for group,label in groups:
        rec,f = verify(folder,group,label)
        tag = dict(group=group,label=label)
        with np.load(f,allow_pickle=False) as a:
            bad = a['flags']
            for key,v in rec['targets'].items():
                g = a[key]
                np.testing.assert_array_equal(g[rec['origin'],0],v)
                if key not in first:
                    first[key] = g
                    targets[key] = dict(main=v,low=g.min((0,1)).tolist(),high=g.max((0,1)).tolist())
                np.testing.assert_array_equal(g,first[key])
                for w in PLAN['stock']:
                    x = a[key+'_'+str(w)]
                    stats,tests = check_support(g,x,bad)
                    item = dict(**tag,view=key,weight=w)
                    if w==.5:
                        records.append(dict(**item,source=rec['sha'],**stats))
                    detail.append(dict(**item,**stats))
                    for u in tests:
                        inside.append(dict(**item,**u))
                    if group.startswith('reference') and key=='primary_monthly':
                        base = [r['stats'] for r in read(t.mc.OUT)['reports'] if r['weight']==w
                                and r['label']==label and r['s']==int(group[-1])]
                        require(len(base)==2 and sum(o['joint'] for o in base)==stats['joint']
                                and np.sum([v['inside'] for v in base],axis=0).tolist()==stats['single'],
                                'Reconcile section 265')
        print(group,label,'compared',flush=True)
    return records,targets,detail,inside


def totals(tab):
    return {k:sum(r[k] for r in tab) for k in
            ('n','bad','joint','joint_bad','volume','eight','hull','hull_bad','common','clock')}


def validate(v):
    check_hashes(v,FILES)
    keys = [r+'_'+c for r in PLAN['outputs'] for c in PLAN['views']]
    require(v['plan']==PLAN and list(v['targets'])==keys and v['columns']==COLS,'All targets')
    ref = t.mc.validate(read(t.mc.OUT))
    require(len(ref['reports'])==36,'Original design')
    expected = [(g,l,k) for g,l in CONFIG for k in keys]
    require([(r['group'],r['label'],r['view']) for r in v['results']]==expected,'Order')
    for r in v['results']:
        require(r['weight']==.5 and r['n']==352 and 0<=r['hull_bad']<=r['hull']<=r['joint']
                <=min(r['single'][:4])<=r['n'] and 0<=r['hull_bad']<=r['joint_bad']<=r['bad']
                <=r['n'] and 0<=r['eight']<=min(r['joint'],r['volume']) and
                0<=r['volume']<=min(r['single'][7:]) and 0<=r['clock']<=r['joint']
                and r['best_ratio']>0 and (r['best_ratio']<=1.)==(r['common']>0),'Range')
    for k in keys:
        require(v['counts'][k]['0.5']==totals([r for r in v['results'] if r['view']==k]),'Totals')
        for w in PLAN['stock']:
            require(v['counts'][k][str(w)]['n']==352*len(CONFIG),'All weights')
    return v


def run(folder,out):
    private_directory(out)
    records,targets,detail,inside = assemble(folder)
    counts = {k:{str(w):totals([r for r in detail if r['view']==k and r['weight']==w])
                 for w in PLAN['stock']} for k in targets}
    v = validate(dict(plan=PLAN,columns=COLS,sha256_lf=fingerprints(FILES),
                      targets=targets,counts=counts,results=records))
    tables = {'comparisons.csv':detail}
    if inside:
        tables['support.csv'] = inside
    return finish(out,v,tables)


if __name__=='__main__':
    p = argparse.ArgumentParser()
    for k in ('base','night','archive','expanded','supply','dest'):
        p.add_argument('--'+k,type=Path)
    p.add_argument('--out',required=True,type=Path)
    p.add_argument('--group',choices=PLAN['groups'])
    p.add_argument('--label')
    p.add_argument('--publish',action='store_true')
    a = p.parse_args()
    if a.group:
        prepare(a.base,a.night,a.archive,a.expanded,a.supply,a.out,a.group,a.label)
    else:
        v = run(a.out,a.dest)
        if a.publish:
            write_json(OUT,v)
