"""Look inside frozen D. A diagnostic information partition, no additional economic equation."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import time

import numpy as np

from . import turn_fit, turn_matched_report as same, pq_replay as replay
from .record import (HERE,VERIFY,check_hashes,digest,fingerprints,private_directory,read,require,write_json)


SPEC = HERE/'outlook_d_scope.json'
PLAN = read(SPEC)
FILES = list(dict.fromkeys([SPEC,Path(__file__).resolve(),*same.FILES,same.OUT,*replay.FILES]))
T = PLAN['bounds'][1]-PLAN['bounds'][0]


def projections(eps):
    w = replay.rc.e.walsh(eps)
    terms = replay.rc.e.TERMS
    ks,labels = [],[]
    for k in range(16):
        known = [i for i in range(4) if (k>>i)&1]
        eq = (eps[:,None,known]==eps[None,:,known]).all(axis=-1)
        proj = eq/eq.sum(axis=1,keepdims=True)
        keep = np.array([set(v).issubset(known) for v in terms])
        require(np.array_equal(proj,(w[:,keep]@w[:,keep].T)/16),'Equivalent partition')
        labels.append('+'.join(PLAN['known'][i] for i in known) or 'prior')
        ks.append(proj)
    return np.stack(ks),labels


def init(base,old,out):
    global m,source,dest,operators
    m,meta = turn_fit.load(base,old)
    same.suite.replay.check_model(m,meta)
    require(meta['weights']==PLAN['weights'],'Wrong policy')
    operators,_ = projections(m.eps)
    source = old/'同路径比较'
    dest = out


def verify_one(m,z,states,signs,operators):
    """states and z cover h33 through h62. Local time 0 in archive is h3."""
    require(states.shape==(T+1,17) and signs.shape==(T,) and np.all(z['accepted']==1)
            and np.max(z['raw_max'])<=PLAN['raw_tolerance'] and np.max(abs(z['settlement']))<=PLAN['settlement']
            and np.array_equal(z['h'],np.arange(30,60)) and np.all(z['index']==0),'State coverage')
    c = replay.bounded(m,states)
    q = c['q']
    p = c['spot']
    all_states = m.successors(states[:-1],{k:v[:-1] for k,v in c.items()})
    nxt = replay.bounded(m,all_states.reshape(-1,17))
    pp = nxt['spot'].reshape(T,16)
    qq = nxt['q'].reshape(T,16)
    rows = np.arange(T)
    require(np.min(q)>0 and np.min(p)>0 and np.min(pp)>0 and np.min(qq)>0 and
            np.min(nxt['capacity']-nxt['q'])>0 and np.min(nxt['consumption'])>0,'Interior support')
    diffs = [all_states[rows,signs]-states[1:],p-z['P'],q-z['Q'],pp[rows,signs]-p[1:],
             qq[rows,signs]-q[1:],pp.mean(axis=1)-z['expected_spot'][:-1],nxt['settlement_error']]
    error = max(float(abs(v).max()) for v in diffs)
    require(error<=PLAN['state_tolerance'],'Changed transition or choice')
    changes = np.log(qq/q[:-1,None])
    f = np.einsum('itj,tj->it',operators[:,signs,:],changes)
    realized = np.diff(np.log(q))
    require(np.max(abs(f[0]-changes.mean(axis=1)))<1e-13 and
            np.max(abs(f[-1]-realized))<1e-13,'Revelation endpoints')
    return dict(x=np.diff(np.log(p)),y=realized,f=f,signs=signs,error=error,
                original=float(np.max(z['raw_max'])),branches=changes)


def job(task):
    arm,k,tape,sha = task
    part = source/f'paired{arm:02d}_0_{k:04d}'/'history.npz'
    require(digest(part)==sha,'Changed archive part')
    with np.load(part,allow_pickle=False) as ar:
        require(np.array_equal(tape,ar['seq']) and tuple(ar['fields'])==same.stock.rp.FIELDS,'Innovation match')
        chunk = ar['data'][30:60]
        signs = tape[0,31:60]
    path = dest/f'a{arm}_{k:03d}.npz'
    if path.exists():
        with np.load(path,allow_pickle=False) as ar:
            require(str(ar['parent'])==sha and np.array_equal(ar['signs'],signs),'Checkpoint')
    else:
        z = same.stock.au.table(chunk)
        ans = verify_one(m,z,chunk[:,-17:],signs,operators)
        with path.open('xb') as g:
            np.savez(g,parent=sha,**ans)
    return path.name,digest(path)


def run(base,old,out,workers):
    start = time.monotonic()
    src = old/'同路径比较/index.json'
    stamp = same.validate(read(same.OUT))
    require(stamp['accepted'] and stamp['D']==PLAN['weights'] and stamp['archive']==digest(src)
            and stamp['seed']==PLAN['seed'],'Matched validation')
    design = dict(sha256_lf=fingerprints(FILES),source=digest(src),plan=PLAN)
    if not (out/'design.json').exists():
        write_json(private_directory(out)/'design.json',design)
    require(read(out/'design.json')==design and not (out/'index.json').exists(),'Only identical checkpoint')
    parts = read(src)['parts']
    tasks = []
    for _,a,k,pk,sd,t in same.suite.tasks():
        entry = parts[f'paired{a:02d}_0_{k:04d}']
        require(pk==k and not entry['stats']['failed'] and sd==PLAN['seed'],'Unselected arms')
        tasks.append((a,k,t,entry['history']))
    result = {}
    with ProcessPoolExecutor(workers,initializer=init,initargs=(base,old,out)) as pool:
        for name,sha in pool.map(job,tasks):
            result[name] = sha
            if len(result)%256==0:
                print(len(result),round(time.monotonic()-start,2),flush=True)
    require(len(result)==1792 and fingerprints(FILES)==design['sha256_lf'],'Coverage')
    write_json(out/'index.json',dict(source=digest(out/'design.json'),parts=result))


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('base','old','out'):
        parser.add_argument('--'+key,type=Path,required=True)
    parser.add_argument('--workers',type=int,default=6)
    run(**vars(parser.parse_args()))
