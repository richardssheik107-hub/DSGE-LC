"""Matched C switch replay and exact conditional tail after an observed stress event."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from pathlib import Path

import numpy as np

from model.dsge.state import next_state
from . import stress_joint_check as joint
from .record import HERE,check_hashes,digest,fingerprints,private_directory,read,require,write_json

SCOPE = HERE/'stress_tail_scope.json'
PLAN = read(SCOPE)
FILES = [*joint.FILES,SCOPE,Path(__file__).resolve()]
old,path,st = joint.old,joint.path,joint.st


def tasks():
    items = [z for z in old.tasks() if z[0]=='switch']
    require(len(items)==448,'Original switch design')
    return sorted(items,key=lambda z:z[2]!=1013)


def init(base,lab,out,sig):
    global model,prefixes,folder
    require(fingerprints(FILES)==sig,'Source')
    model,v = joint.new.trainer.load(base,lab)
    original = read(lab/'扩展重解/验证/design.json')
    check_hashes(original,joint.FILES)
    require(original['weights']==v['weights']==PLAN['weights'],'Candidate')
    prefixes,folder = original['cases'],out
    st.model,st.info,st.sig = model,v,digest(Path(__file__))


def matched(item):
    mode,arm,k,pair,seed,tape = item
    st.starts = [prefixes[f'{arm}_{pair}']]
    return st.track((folder,f'{mode}{arm:02d}_0',k,seed,tape))


def inspect(m,s):
    c,r,err = path.s.frozen.at_point(m,s)
    v = path.check.audit.inspect(m,s,c,r,False,False,err)
    require(not r['domain_errors'] and c.collateral_multiplier==0. and v['margin']['collateral']>0.,
            'Slack collapse cannot be used')
    return c,v


def record(m,child,pathcode,h,arm,rows,failed,first):
    z,ans = inspect(m,child)
    item = (pathcode,h,ans['passed'],ans['peak'],ans['settlement'],ans['margin']['collateral'],
            ans['margin']['consumption'],ans['margin']['wealth'],ans['E24'])
    rows.append(item)
    if not ans['passed']:
        first = min(first,h)
        failed.append(dict(arm=arm,h=h,tail=pathcode,check=ans))
    return z,first


def prefix(model,key):
    x = np.array(prefixes[key]['state'])
    g = PLAN['fixed']
    x[:4] = x[:4]*model.p.shock_persistence+model.eps[g]*model.p.shock_scales
    state = model.unpack_state(x)
    peak = 0.
    for h in range(3,PLAN['cut']+2):
        if h>3:
            i = g if h<=PLAN['cut'] else PLAN['turn']
            state = next_state(state,z,model.eps[i],model.p)
        z,v = inspect(model,state)
        require(v['passed'],'Prefix failure retained in matched audit')
        peak = max(peak,v['peak'])
    return state,z,peak


def tree(arm):
    # Hold the first turn fixed. Only the four remaining collateral signs are collapsed.
    state,z,peak = prefix(model,f'{arm}_{17*PLAN["fixed"]}')
    require(model.p.shock_persistence[3]>0 and np.array_equal(model.eps[1::2,:3],model.eps[::2,:3])
            and np.all(model.eps[1::2,3]==1) and np.all(model.eps[::2,3]==-1),'Pair identity')
    rows,failed,losses = [],[],[]
    def branch(st0,z0,code,h,first):
        for j in range(1,16,2):
            child = next_state(st0,z0,model.eps[j],model.p)
            key = code*8+j//2
            c,bad = record(model,child,key,h,arm,rows,failed,first)
            if h==PLAN['h']:
                losses.append(bad)
            else:
                branch(child,c,key,h+1,bad)
    branch(state,z,0,PLAN['cut']+2,99)
    require(len(rows)==4680 and len(losses)==4096,'Complete four-date tail')
    p = folder/f'arm{arm}.npz'
    with p.open('xb') as f:
        np.savez(f,rows=np.array(rows),first=np.array(losses))
    q = folder/f'loss{arm}.json'
    path.d.dump(q,failed)
    print('Tree',arm,peak,len(failed),sum(k<99 for k in losses),flush=True)
    return str(arm),dict(tape=digest(p),bad=digest(q),peak=peak)


def run(base,lab,out,workers):
    tic = datetime.now().astimezone().isoformat()
    sig = fingerprints(FILES)
    source = lab/'扩展重解/验证/design.json'
    private_directory(out)
    write_json(out/'design.json',dict(sha256_lf=sig,source=digest(source),plan=PLAN))
    jobs = tasks()
    blocks = {}
    with ProcessPoolExecutor(workers,initializer=init,initargs=(base,lab,out,sig)) as pool:
        blocks.update(pool.map(matched,jobs[:7]))
        print('Event',sum(t['stats']['failed'] for t in blocks.values()),flush=True)
        trees = dict(pool.map(tree,range(7)))
        for tag,v in pool.map(matched,jobs[7:]):
            blocks[tag] = v
            if len(blocks)%100==0:
                print(tag,len(blocks),datetime.now().isoformat(),flush=True)
    require(len(blocks)==448 and source.is_file() and sig==fingerprints(FILES),'Coverage')
    write_json(out/'index.json',dict(design=digest(out/'design.json'),parts=blocks,trees=trees,
               start=tic,end=datetime.now().astimezone().isoformat()))


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ('base','lab','out'):
        cli.add_argument('--'+name,type=Path,required=True)
    cli.add_argument('--workers',type=int,default=2)
    run(**vars(cli.parse_args()))
