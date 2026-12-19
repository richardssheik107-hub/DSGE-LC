"""Paired continuation of a one-time initial endowment. No stock arrivals after h0."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from pathlib import Path

import numpy as np

from . import open_stock as op,region_states as st
from .record import (HERE,check_hashes,digest,read,require,write_json,fingerprints,private_directory)

SCOPE=HERE/'release_scope.json'
PLAN=read(SCOPE)
rp=st.rp
FILES=list(dict.fromkeys([*op.FILES,*st.FILES,op.OUT,SCOPE,Path(__file__).resolve()]))


def inputs(base,root,source):
    s=op.s
    z=op.validate(read(op.OUT))
    m,info=rp.policy.load(base,root)
    index,recs=op.load(source,s.FILES)
    require(digest(source/'index.json')==z['index'] and info['weights']==z['policy']==PLAN['weights'],
            '34d inputs or B mismatch')
    cases=[]
    for name,j,x in op.design():
        if x not in PLAN['common'] and not (j is None and x in PLAN['additional']):
            continue
        r=recs[name]
        start,y=s.initial(m,j)
        decision=np.asarray(r['attempts'][r['best']]['vector'])
        data=s.physical(m,start,r['opening'],decision)
        successors=m.successors(start,data)[0]
        checked=s.audit(m,start,r['opening'],decision)
        require(r['passed'] and checked['current']['passed'] and all(v['passed'] for v in checked['successors'])
                and checked['choice']==r['choice'],'Replayed start')
        pre=successors[0].copy()
        pre[:4]=start[0,:4]
        direct=np.tile(pre,(16,1))
        direct[:,:4]=direct[:,:4]*m.p.shock_persistence+m.eps*m.p.shock_scales
        require(np.max(abs(direct-successors))<1e-13,'First step')
        cases.append(dict(draw=j,ratio=x,file=name,sha=index['files'][name],state=pre.tolist(),
            peak=checked['current']['peak'],choice=r['choice'],opening=r['opening']))
    require([(r['draw'],r['ratio']) for r in cases]==[(j,x) for j in PLAN['draws']
            for x in PLAN['common']+(PLAN['additional'] if j is None else [])],'Common support')
    return cases


def streams():
    H=PLAN['H']
    constant=np.repeat(np.arange(16)[:,None],H,axis=1)
    turn=constant.copy()
    turn[:,H//2:]=15-turn[:,H//2:]
    for j,a in enumerate(np.split(np.vstack([constant,turn]),4)):
        yield 'stress',j,0,a
    for j,seed in enumerate(PLAN['seeds']):
        x=np.random.default_rng(seed).integers(16,size=(PLAN['per'],H))
        blocks=PLAN['per']//PLAN['chunk']
        for k,a in enumerate(np.split(x,blocks)):
            yield 'iid',j*blocks+k,seed,a


def jobs():
    for mode,g,seed,a in streams():
        for arm in range(16):
            yield mode,arm,g,seed,a


def init(base,root,items,sig):
    global prefixes
    require(fingerprints(FILES)==sig,'Source changed')
    prefixes=items
    st.init(base,root,items,fingerprints(st.FILES),digest(Path(__file__)))
    require(np.all(st.model.eps[::-1]==-st.model.eps),'Sign order')


def job(path,mode,arm,g,seed,tape):
    tag=f'{mode}{arm:02d}_0'
    st.starts=[prefixes[arm]]
    return st.track((path,tag,g,seed,tape))


def run(base,root,source,out,workers):
    start=datetime.now().astimezone().isoformat()
    sig=fingerprints(FILES)
    cases=inputs(base,root,source)
    design=dict(sha256_lf=sig,plan=PLAN,cases=cases)
    if (out/'design.json').is_file():
        require(read(out/'design.json')==design and not (out/'index.json').exists(),'Checkpoint identity')
    else:
        private_directory(out)
        write_json(out/'design.json',design)
    parts={}
    tasks=list(jobs())
    print('Transition paths',start,len(tasks),workers,flush=True)
    visited=failed=0
    with ProcessPoolExecutor(max_workers=workers,initializer=init,
                             initargs=(base,root,cases,sig)) as pool:
        for tag,res in pool.map(dispatch,((out,*t) for t in tasks)):
            parts[tag]=res
            visited+=res['stats']['n']
            failed+=res['stats']['failed']
            if len(parts)%64==0 or (res['stats']['failed'] and failed<=12):
                print(tag,len(parts),visited,failed,datetime.now().isoformat(),flush=True)
    require(len(tasks)==len(parts) and sig==fingerprints(FILES),'Coverage')
    record=dict(**design,start=start,workers=workers,parts=parts,visited=visited,failed=failed,
                end=datetime.now().astimezone().isoformat())
    write_json(out/'index.json',record)
    print(record['end'],visited,failed,flush=True)


def dispatch(task):
    return job(*task)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    for key in ('base','root','source','out'):
        cli.add_argument('--'+key,type=Path,required=True)
    cli.add_argument('--workers',type=int,default=7)
    x=cli.parse_args()
    run(x.base,x.root,x.source,x.out,x.workers)
