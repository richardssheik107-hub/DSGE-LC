"""Fit and freeze candidate D on the registered post-switch development states."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import os
import tempfile
from time import monotonic

import numpy as np

from . import turn_grid as grid
from .record import check_hashes, digest, fingerprints, private_directory, read, require, write_json

PLAN,fit = grid.PLAN,grid.fit
FILES = [*grid.FILES,Path(__file__).resolve()]


def data(base,root,lab):
    old,probe,keys = grid.trainer.data(base,root,lab)
    folder = lab/'转向配点'
    result = read(folder/'index.json')
    check_hashes(result,grid.FILES)
    require(result['source']==read(grid.joint.OUT)['archive'] and result['n']==7168 and
            result['plan']==PLAN and digest(folder/'design.npz')==result['design'],'Turn design')
    with np.load(folder/'design.npz',allow_pickle=False) as f:
        require(np.array_equal(f['draws'],np.stack([g[3] for g in grid.schedules()])),'Signs')
        x = f['x']
    blocks = [old]
    for i in range(32):
        key = f'block{i:02d}.npz'
        require(digest(folder/key)==result['files'][key],'Turn derivative')
        with np.load(folder/key,allow_pickle=False) as f:
            blocks.append(list(f.values()))
    all_inputs = [np.concatenate(a) for a in zip(*blocks,strict=True)]
    require(np.array_equal(all_inputs[0][19000:],x),'Transition states')
    return all_inputs,probe,[*keys,digest(folder/'index.json')]


def train(base,root,lab,out,workers):
    target = private_directory(out)
    tic = monotonic()
    sig = fingerprints(FILES)
    (x,*lin),probe,keys = data(base,root,lab)
    n = len(x)
    require(n==26168,'Development count')
    variant = PLAN['variant']
    ridge = PLAN['ridge']
    print('Loaded',n,len(probe),round(monotonic()-tic,1),flush=True)
    coef = np.zeros(fit.size(variant))
    all_x = np.vstack([x,probe])
    os.environ['OPENBLAS_NUM_THREADS']='1'
    os.environ['MKL_NUM_THREADS']='1'
    report = []
    with tempfile.TemporaryFile(mode='w+b',dir=target) as cache:
        solve = fit.operator(lin,variant,ridge,cache)
        raw = lin[0]
        del lin
        print('Gram',round(monotonic()-tic,1),flush=True)
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for i in range(1,PLAN['steps']+1):
                d = solve(raw)
                coef += d
                jobs = [(base,v,variant,coef) for v in np.array_split(all_x,workers*2)]
                results = np.vstack(list(pool.map(fit.assess,jobs)))
                require(np.isfinite(results).all() and sig==fingerprints(FILES),'Training integrity')
                raw = results[:n]
                key = f'step{i}.npz'
                with (target/key).open('xb') as f:
                    np.savez(f,coef=coef,raw=results)
                row = dict(step=i,sha=digest(target/key),training=fit.peaks(raw),
                           probe=fit.peaks(results[n:]),update=float(abs(d).max()))
                report.append(row)
                print(i,round(monotonic()-tic,1),row['training']['peak'],row['probe']['peak'],flush=True)
    with (target/'weights.npy').open('xb') as f:
        np.save(f,coef,allow_pickle=False)
    _,parent,_ = fit.nodes.sn.locations(base)
    output = dict(sha256_lf=sig,weights=digest(target/'weights.npy'),plan=PLAN,parent=digest(parent/'policy.json'),
                  derivatives=keys,steps=report,training=n,probe=len(probe),workers=workers,
                  numpy=np.__version__,scipy=fit.scipy.__version__,model_change=False)
    write_json(target/'freeze.json',output)
    print('Frozen',output['weights'],flush=True)


def load(base,lab):
    target = lab/'转向训练'
    v = read(target/'freeze.json')
    check_hashes(v,FILES)
    src,parent,_ = fit.nodes.sn.locations(base)
    require(v['plan']==PLAN and v['parent']==digest(parent/'policy.json') and
            v['weights']==digest(target/'weights.npy') and len(v['steps'])==PLAN['steps'] and
            v['derivatives'][-1]==digest(lab/'转向配点/index.json') and v['training']==26168,'Frozen D')
    final = target/('step'+str(PLAN['steps'])+'.npz')
    require(digest(final)==v['steps'][-1]['sha'],'Final step')
    a = np.load(target/'weights.npy',allow_pickle=False)
    with np.load(final,allow_pickle=False) as result:
        require(np.array_equal(result['coef'],a) and np.isfinite(a).all(),'C coefficients')
    m = fit.Region(fit.w.original(src,parent),a,PLAN['variant'])
    require(m.branch_count==16 and np.all(m.prob==1/16) and
            list(m.p.shock_scales)==grid.policy.PLAN['scales'] and
            list(m.p.shock_persistence)==grid.policy.PLAN['persistence'],'Innovation law')
    return m,v


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ('base','root','lab','out'):
        cli.add_argument('--'+k,required=True,type=Path)
    cli.add_argument('--workers',type=int,default=10)
    train(**vars(cli.parse_args()))
