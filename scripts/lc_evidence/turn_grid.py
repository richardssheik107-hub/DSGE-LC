"""Extend common development support with C-generated joint transitions, never test tails."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import argparse
import numpy as np

from model.dsge.state import next_state
from . import stress_joint_report as joint, stress_fit as trainer
from .record import HERE, check_hashes, digest, fingerprints, private_directory, read, require, write_json

SCOPE = HERE/'turn_grid_scope.json'
PLAN = read(SCOPE)
FILES = list(dict.fromkeys([*joint.FILES,joint.OUT,SCOPE,Path(__file__).resolve()]))
fit,policy = trainer.fit,trainer.grid.policy


def schedules():
    rng = np.random.default_rng(PLAN['seed'])
    for h in PLAN['prefixes']:
        for arm in range(7):
            for i in range(1,16,2):
                yield h,arm,i,np.array([2*rng.permutation(8)+1 for _ in range(5)])


def states(base,lab):
    m,v = trainer.load(base,lab)
    src = joint.validate(read(joint.OUT))
    root = lab/'扩展重解/验证'
    require(digest(root/'index.json')==src['archive'] and v['weights']==src['weights']==PLAN['source'],
            'Source C')
    idx = read(root/'index.json')
    cache,draws,states = {},[],[]
    for h,arm,i,signs in schedules():
        tag = f'stress{arm:02d}_0_{i:04d}'
        if tag not in cache:
            p = root/tag/'history.npz'
            record = idx['parts'][tag]
            require(record['history']==digest(p) and record['stats']['failed']==0 and
                    record['spec']['weights']==v['weights'],'Constant C histories')
            with np.load(p,allow_pickle=False) as a:
                cols = list(a['fields'])
                require(np.all(a['seq'][0]==i),'Constant path')
                cache[tag] = a['data'][:66,[cols.index(f'state{k}') for k in range(m.ns)]]
        x = np.repeat(cache[tag][h-3][None,:],8,axis=0)
        for j,s in enumerate(signs,1):
            u = m.controls(None,x)
            children = []
            for n,branch in enumerate(s):
                z = trainer.grid.path.s.frozen.unpack(m,u,n)
                require(z.inventory==0 and z.collateral_multiplier==0,'Slack branch')
                children.append(m.pack_state(next_state(m.unpack_state(x[n]),z,m.eps[branch],m.p)))
            x = np.array(children)
            if j in PLAN['steps_after']:
                states.append(x)
        draws.append(signs)
    x = np.vstack(states)
    require(len(x)==7168 and len(cache)==56 and np.isfinite(x).all(),'Full added support')
    return x,np.array(draws),src['archive']


def generate(base,lab,out,workers):
    sig = fingerprints(FILES)
    private_directory(out)
    x,draws,archive = states(base,lab)
    print('New support',x.shape,flush=True)
    with (out/'design.npz').open('xb') as f:
        np.savez(f,draws=draws,x=x)
    with ProcessPoolExecutor(workers) as pool:
        blocks = dict(pool.map(fit.nodes.sn.part,[(base,out,i,a) for i,a in enumerate(np.array_split(x,32))]))
    require(sig==fingerprints(FILES) and len(blocks)==32,'Derivative grid')
    write_json(out/'index.json',dict(sha256_lf=sig,files=blocks,plan=PLAN,source=archive,
                                   design=digest(out/'design.npz'),n=len(x),workers=workers))


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ('base','lab','out'):
        cli.add_argument('--'+name,required=True,type=Path)
    cli.add_argument('--workers',type=int,default=8)
    generate(**vars(cli.parse_args()))
