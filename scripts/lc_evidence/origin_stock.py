"""Solve conditional cases in which manufacturing history and pre-orders differ at Iprev=0."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import monotonic

import numpy as np

from model.dsge.state import effective_capacity
from . import carry_tree as tree
from .record import HERE, check_hashes, digest, fingerprints, private_directory, read, require

d, c, s = tree.d, tree.c, tree.s
SCOPE = HERE/'origin_stock_scope.json'
PLAN = read(SCOPE)
FILES = [*tree.FILES,SCOPE,Path(__file__).resolve()]


def name(k):
    return f'initial_{k:02d}.json'


def state(m,k):
    q, u = PLAN['grid'][k]
    x = m.base.copy()
    x[4] *= q
    x[5] *= u
    st = m.unpack_state(x)
    require(st.inventory_prev==0. and 0 < st.q_prev <= effective_capacity(m.s0,m.p) and
            st.commitment_prev>0., 'Inherited physical support')
    return x[None]


def guess(m,x):
    diff = x[0,4:6]/m.base[4:6]-1.
    log = []
    for inc in PLAN['increments']:
        z, y = s.initial(m,None)
        n = int(np.ceil(max(abs(diff)/[PLAN['max_q_increment'],inc])))
        require(n>=1, 'No change')
        for i in range(1,n+1):
            z[0,4:6] = m.base[4:6]+(x[0,4:6]-m.base[4:6])*i/n
            if i==n:
                z = x.copy()
            r = s.solve(m,z,0.,y)
            log.append(dict(n=n,i=i,**r))
            if r['peak'] is None or r['peak']>s.TARGET:
                break
            y = np.array(r['vector'])
        else:
            return y,log
    return None,log


def prepare(m,x,rec):
    first, log = guess(m,x)
    rec['initialization'] = log
    require(first is not None,'No initial control')
    a = s.physical(m,x,0.,first)
    nxt = m.successors(x,a)[0]
    zero = d.solve(d.Bridge(m,x,0.),np.vstack([first,d.normalize(m,nxt)]))
    rec['zero'] = zero
    require(zero['target'], 'Liquidation reduced root')
    z = np.array(zero['controls'])
    u = np.r_[z[0],0.,z[1:].ravel()]
    fn = c.Joint(m,x,0.)
    gap = fn.top(u)[0][-1]*m.c0.spot
    rec['gap0'] = gap
    active = gap<0
    if active:
        interior = c.solve(fn,u)
        rec['interior'] = interior
        if interior['target'] and interior['controls'][tree.K]>0:
            u = np.array(interior['controls'])
    head,y = c.split(u)
    require(tree.peak(y[::2]-y[1::2])<1e-8,'Initial control symmetry')
    _, nxt, b = fn.top(u)
    x2 = m.successors(nxt,b)[::2,::2].reshape(-1,m.ns)
    leaf = np.vstack([d.normalize(m,x2[j:j+8]) for j in range(0,len(x2),8)])
    seed = np.vstack([head,np.c_[np.vstack([y[::2],leaf]),np.zeros(72)]])
    mask = tree.active_set(active,np.zeros(8,bool))
    return seed,mask


def init(base,root,source,sig):
    global model, prior, hashes
    model, prior = d.header(base,root,source)
    require(sig==fingerprints(FILES),'Worker source')
    hashes = sig


def solve(args):
    out,anchor,k = args
    start = monotonic()
    disk = out/name(k)
    x = state(model,k)
    row = dict(index=k, given=PLAN['grid'][k], x=x.tolist(), policy=prior['policy'], sha256_lf=hashes)
    if disk.exists():
        data = read(disk)
        require(all(data[key]==val for key,val in row.items()),'Checkpoint')
        row = data
    elif k==0:
        rec = read(anchor)
        check_hashes(rec,tree.FILES)
        require(rec['ratio']==0 and rec['policy']==prior['policy'] and rec['target'], 'Central reuse')
        row.update(seed=digest(anchor), trials=rec['trials'], target=rec['target'])
        d.dump(disk,row)
    else:
        try:
            with np.errstate(over='raise', invalid='raise', divide='raise'):
                seed,mask = prepare(model,x,row)
                row.update(tree.regime(model,x,0.,mask,seed))
        except (ValueError, OverflowError, FloatingPointError, ZeroDivisionError, np.linalg.LinAlgError) as ex:
            row.update(target=False,error=str(ex))
        d.dump(disk,row)
    v = row['trials'][-1]['margins'][0] if row.get('trials') else {}
    print(k,row['given'],round(monotonic()-start,2),row['target'],row.get('error'),row.get('gap0'),v,flush=True)
    return disk.name, digest(disk)


def run(base,root,source,anchor,out,workers):
    sig = fingerprints(FILES)
    require(not (out/'index.json').exists(), 'Output already sealed')
    if (out/'design.json').exists():
        require(read(out/'design.json')==sig,'Resuming a different job')
    else:
        private_directory(out)
        d.dump(out/'design.json',sig)
    order = [0,5,10,11,6,14,13,15,12,4,9,3,8,2,7,1]
    require(sorted(order)==list(range(len(PLAN['grid']))),'All cases')
    with ProcessPoolExecutor(max_workers=workers,initializer=init,initargs=(base,root,source,sig)) as pool:
        files = dict(pool.map(solve,((out,anchor,k) for k in order)))
    require(sig==fingerprints(FILES),'Drift')
    d.dump(out/'index.json',dict(files=files, sha256_lf=sig, anchor=digest(anchor)))


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('base','root','source','anchor','out'):
        p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--workers',type=int,default=2)
    run(**vars(p.parse_args()))
