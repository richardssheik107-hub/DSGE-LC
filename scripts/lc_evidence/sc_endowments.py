"""Fixed comparison on the entire historical inventory grid, including all former failures."""
import argparse
from pathlib import Path

import numpy as np

from . import sc_paths as sp, inherited_inventory_read as ir
from .record import (check_hashes,digest,fingerprints,private_directory,read,require,write_json)

ii = ir.ii
FILES = list(dict.fromkeys([*sp.FILES,*ir.FILES,ir.OUT,Path(__file__).resolve()]))
PLAN = dict(original=ii.PLAN,labels=sp.PLAN['labels'],s=4,
            scope='Same 20480 inputs per case. Conditional test, not paths under the new policy.')


def old_group(l):
    return next(c for c in ir.validate(read(ir.OUT))['cases'] if c['s']==4 and c['label']==l)


def flags(v):
    require(all(np.isfinite(a).all() for a in v.values()),'Finite rows')
    np.testing.assert_array_equal(np.max(abs(v['raw']),axis=-1),v['peak'])
    return ii.flags(v)


def verify(path,meta,source,t):
    rec = read(path.with_suffix('.json'))
    require(rec['meta']==meta and rec['file']==digest(path) and rec['t']==t
            and rec['source']==digest(source),'Checkpoint signature')
    with np.load(source,allow_pickle=False) as a,np.load(path,allow_pickle=False) as b:
        np.testing.assert_array_equal(a['state'],b['state'])
        np.testing.assert_array_equal(a['columns'],b['columns'])
        before,after = [flags({k:z[k] for k in ('raw','peak','floor','settlement')}) for z in (a,b)]
        require(after.shape==before.shape==(8,16,16),'All arms')
        stats = dict(peak=float(b['peak'].max()),floor=float(b['floor'].min()),cash=float(b['settlement'].max()),
                     before=int(before.sum()),after=int(after.sum()),new=int((~before&after).sum()),
                     remained=int((before&after).sum()),by_arm=after.sum((1,2)).tolist())
    return dict(t=t,file=rec['file'],**stats)


def run(base,old,root,bank,source,out,l,resume):
    ref = old_group(l)['audit']
    folder = out/l
    if not resume or not folder.exists():
        private_directory(folder)
    require(not (folder/'index.json').exists(),'Already complete')
    m,f,info = sp.frozen(base,old,root,bank,l)
    meta = dict(label=l,plan=PLAN,sha256_lf=fingerprints(FILES),**info)
    rec = []
    for t in ii.pb.dates():
        orig = ii.pb.folder(source,4,l)/f't{t}.npz'
        path = folder/orig.name
        sha = ref['dates'][str(t)]['file']
        require(digest(orig)==sha,'Archived grid')
        if not (resume and path.with_suffix('.json').exists()):
            with np.load(orig,allow_pickle=False) as a:
                states,columns = a['state'],a['columns']
            require(states.shape==(8,16,16,27),'All original states')
            names,z = ii.evaluate(m,f,states.reshape(-1,16,27))
            require(names==list(columns),'Original equations')
            data = {k:v.reshape(8,16,16,*v.shape[2:]) for k,v in z.items()}
            flags(data)
            with path.open('xb') as a:
                np.savez_compressed(a,columns=columns,state=states,**data)
            write_json(path.with_suffix('.json'),dict(meta=meta,t=t,file=digest(path),source=sha))
        rec.append(verify(path,meta,orig,t))
        s = rec[-1]
        print(l,t,s['before'],s['after'],s['peak'],flush=True)
    write_json(folder/'index.json',dict(meta=meta,blocks=rec))


def summarize(source,out,l):
    ref = old_group(l)
    v = read(out/l/'index.json')
    meta = v['meta']
    check_hashes(meta,FILES)
    require(meta['plan']==PLAN and meta['label']==l,'Rule')
    rec = []
    for t in ii.pb.dates():
        orig = ii.pb.folder(source,4,l)/f't{t}.npz'
        require(digest(orig)==ref['audit']['dates'][str(t)]['file'],'Same origin')
        rec.append(verify(out/l/orig.name,meta,orig,t))
    require(rec==v['blocks'] and sum(s['before'] for s in rec)==ref['failed'],'All old flags')
    counts = {k:sum(s[k] for s in rec) for k in ('before','after','new','remained')}
    return dict(label=l,archive=digest(out/l/'index.json'),policy=meta['policy'],
                correction=meta['correction'],states=len(rec)*2048,**counts,
                peak=max(s['peak'] for s in rec),floor=min(s['floor'] for s in rec),
                cash=max(s['cash'] for s in rec),by_arm=np.sum([s['by_arm'] for s in rec],0).tolist())


if __name__=='__main__':
    p = argparse.ArgumentParser()
    for k in ('base','old','root','bank','source','out'):
        p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--label',required=True,choices=PLAN['labels'])
    p.add_argument('--resume',action='store_true')
    run(**{('l' if k=='label' else k):v for k,v in vars(p.parse_args()).items()})
