"""Validate the re-solved three-date C system, including the handover to the common C rule."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from datetime import datetime
from pathlib import Path

import numpy as np

from model.dsge.state import next_state
from . import stress_joint as new, stress_recheck as old
from .record import check_hashes,digest,fingerprints,private_directory,read,require,write_json

FILES = list(dict.fromkeys([*new.FILES,*old.FILES,Path(__file__).resolve()]))
PLAN,path,t,st = new.PLAN,new.path,new.t,old.st
EXPECTED = {'stress':32,'switch':32,'iid':64}


def reconstructed(m,source):
    # Current, next and next-after-next controls are supplied as one tree,
    # with h3+ taken exclusively from the unchanged, newly frozen policy.
    idx = read(source/'联立/index.json')
    check_hashes(idx,new.FILES)
    require(idx['policy']==PLAN['weights'] and len(idx['files'])==7,'Joint solutions')
    rules,initial = [],{}
    for arm,ratio in enumerate(new.GRID):
        key = new.d.name(None,ratio)
        p = source/'联立'/key
        rec = read(p)
        require(digest(p)==idx['files'][key] and rec['policy']==PLAN['weights'] and rec['target']
            and rec['arm']==arm and rec['ratio']==ratio,'Unsolved joint system, retain failures')
        last = rec['trials'][-1]
        u,mask = np.array(last['controls']),np.array(last['start_active'])
        fn = t.Tree(m,m.base[None],ratio*m.c0.q,mask)
        loss = t.peak(fn(u))
        update,_ = fn.update(u)
        require(loss<=PLAN['scaled'] and abs(loss-last['history'][-1]['size'])<2e-12 and
                np.array_equal(mask,update) and np.array_equal(mask,last['requested']),'Replay')
        rules.append(dict(ratio=ratio,arm=arm,solution=idx['files'][key],scaled=loss,
                          initial=last['history'][0]['size'],steps=len(last['history'])-1,
                          jac=max(last['derivatives'],default=0.),regimes=len(rec['trials'])))
        layers,masks = t.layers(u),t.layers(mask)
        s0 = replace(m.unpack_state(m.base),inventory_prev=ratio*m.c0.q)
        c0 = path.check.choice(m,s0,(),layers,masks)
        for i,e in enumerate(m.eps):
            s1 = next_state(s0,c0,e,m.p)
            c1 = path.check.choice(m,s1,(i,),layers,masks)
            for j,g in enumerate(m.eps):
                s2 = next_state(s1,c1,g,m.p)
                c2 = path.check.choice(m,s2,(i,j),layers,masks)
                require(c2.inventory==0.,'C regime')
                x = m.pack_state(next_state(s2,c2,m.eps[0],m.p))
                x[:4] = s2.z
                levels = {k:[float(getattr(c,n)) for c in (c0,c1,c2)] for k,n in path.KEYS.items()}
                initial[f'{arm}_{16*i+j}'] = dict(pair=[i,j],arm=arm,state=x.tolist(),levels=levels)
    return rules,initial


def streams():
    for mode,k,pair,g,seq in path.streams():
        if mode!='stress':
            break
        yield mode,k,pair,g,seq
    rng = np.random.default_rng(PLAN['seed_release'])
    for h in PLAN['lengths']:
        for a in range(16):
            words = np.r_[np.full(h,a),rng.integers(16,size=68-h)]
            yield 'switch',16*h+a,17*a,PLAN['seed_release'],words[None,2:]
    rng = np.random.default_rng(PLAN['seed'])
    for i,row in enumerate(rng.integers(16,size=(PLAN['iid'],68))):
        yield 'iid',i,int(row[0]*16+row[1]),PLAN['seed'],row[None,2:]


def tasks():
    for mode,k,pair,g,tape in streams():
        for arm in range(len(new.GRID)):
            yield mode,arm,k,pair,g,tape


def init(base,lab,out,sig):
    require(fingerprints(FILES)==sig,'Source drift')
    m,info = new.trainer.load(base,lab)
    old.model,old.source,old.folder = m,lab/'扩展重解',out
    old.stamps = read(out/'design.json')
    require(info['weights']==old.stamps['weights']==PLAN['weights'] and
            old.stamps['sha256_lf']==sig,'Frozen C')
    st.model,st.info,st.sig = m,info,digest(Path(__file__))


def run(base,lab,out,workers):
    tic = datetime.now().astimezone().isoformat()
    sig = fingerprints(FILES)
    m,info = new.trainer.load(base,lab)
    rules,cases = reconstructed(m,lab/'扩展重解')
    design = dict(sha256_lf=sig,weights=info['weights'],rules=rules,cases=cases,
                  freeze=digest(lab/'扩展训练/freeze.json'),plan=PLAN)
    if not (out/'design.json').is_file():
        private_directory(out)
        write_json(out/'design.json',design)
    require(read(out/'design.json')==design and not (out/'index.json').exists(),'Restart')
    groups = {}
    n = failed = 0
    with ProcessPoolExecutor(workers,initializer=init,initargs=(base,lab,out,sig)) as pool:
        trees = dict(pool.map(old.bridge,range(7)))
        for tag,v in pool.map(old.work,tasks()):
            require(tag not in groups,'Duplicate tag')
            groups[tag] = v
            n += v['stats']['n']
            failed += v['stats']['failed']
            if len(groups)%100==0:
                print(tag,len(groups),n,failed,datetime.now().isoformat(),flush=True)
    require(fingerprints(FILES)==sig and len(groups)==784 and n==59136,'Coverage')
    write_json(out/'index.json',dict(design=digest(out/'design.json'),trees=trees,parts=groups,n=n,
               failed=failed,start=tic,end=datetime.now().astimezone().isoformat()))
    print('Joint C',n,failed,flush=True)


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ('base','lab','out'):
        cli.add_argument('--'+name,type=Path,required=True)
    cli.add_argument('--workers',type=int,default=2)
    run(**vars(cli.parse_args()))
