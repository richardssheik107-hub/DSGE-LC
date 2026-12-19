"""Out-of-process replay for C69. Recheck the bridge before evaluating unseen paths."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from datetime import datetime
from pathlib import Path

import numpy as np

from model.dsge.shocks import kernel
from model.dsge.state import Branch,next_state
from . import stress_fit as trainer
from .record import check_hashes,digest,fingerprints,private_directory,read,require,write_json

PLAN = trainer.PLAN
FILES = [*trainer.FILES,Path(__file__).resolve()]
path = trainer.grid.path
st,t,raw = path.st,path.t,path.check


def streams():
    for mode,k,pair,g,tape in path.streams():
        if mode!='stress':
            break
        yield mode,k,pair,g,tape
    rng = np.random.default_rng(PLAN['branch_seed'])
    for h in PLAN['lengths']:
        for a in range(16):
            seq = np.r_[np.full(h,a),rng.integers(16,size=68-h)]
            yield 'switch',16*h+a,17*a,PLAN['branch_seed'],seq[None,2:]
    gen = np.random.default_rng(PLAN['seed'])
    for i,row in enumerate(gen.integers(16,size=(PLAN['iid'],68))):
        yield 'iid',i,int(row[0]*16+row[1]),PLAN['seed'],row[None,2:]


def tasks():
    for mode,k,pair,g,tape in streams():
        for arm in range(len(PLAN['arms'])):
            yield mode,arm,k,pair,g,tape


def audit_entry(m,source,rule):
    ratio = rule['ratio']
    name = path.d.name(None,ratio)
    record = read(source/'联立'/name)
    require(digest(source/'联立'/name)==rule['solution'],'Bridge archive')
    controls = record['trials'][-1]
    layers = t.layers(np.array(controls['controls']))
    flags = t.layers(np.array(controls['start_active']))
    law = kernel(m.p)
    nodes = [{},{},{},{}]
    worst = {'peak':-1.}
    def visit(s,key):
        h = len(key)
        label = '_'.join(map(str,key)) or 'root'
        if h==3:
            require(s.inventory_prev==0.,'Inherited positive inventory outside C')
            z,r,err = path.s.frozen.at_point(m,s)
            v = raw.audit.inspect(m,s,z,r,False,False,err)
            if v.get('peak',-1.)>worst['peak']:
                worst.update(peak=v['peak'],state=s,label=label)
        else:
            z = raw.choice(m,s,key,layers,flags)
            children = []
            for j,(prob,e) in enumerate(law):
                ns = next_state(s,z,e,m.p)
                require(ns.inventory_prev==z.inventory,'Stock transition')
                nxt = visit(ns,key+(j,))
                children.append(Branch(prob,e,ns,nxt))
            v = raw.audit.raw_node(m,s,z,children,bool(flags[h][raw.key(key)]),h<2)
        nodes[h][label] = v
        return z
    visit(replace(m.unpack_state(m.base),inventory_prev=ratio*m.c0.q),())
    require([len(v) for v in nodes]==[1,16,256,4096],'Tree shape')
    probe = None
    if 'state' in worst:
        probe,_ = path.s.au.wealth_cross.scalar(m,worst['state'])
        require(abs(probe['max_raw']-worst['peak'])<2e-13,'Scalar error')
    return dict(arm=rule['arm'],nodes=nodes,probe=probe,rule=rule,
                bad=[sum(not v['passed'] for v in r.values()) for r in nodes])


def init(base,lab,out,sig):
    global model,source,folder,stamps
    require(fingerprints(FILES)==sig,'C replay code')
    model,record = trainer.load(base,lab)
    source,folder = lab/'三期复核',out
    stamps = read(out/'design.json')
    require(stamps['weights']==record['weights'] and stamps['sha256_lf']==sig,'Candidate mismatch')
    # region_states uses one per-process model reference. No changed controls.
    st.model,st.info,st.sig = model,record,digest(Path(__file__))


def bridge(arm):
    p = folder/f'tree{arm}.json'
    if p.is_file():
        z = read(p)
    else:
        z = audit_entry(model,source,stamps['rules'][arm])
        path.d.dump(p,z)
    require(z['rule']==stamps['rules'][arm],'Bridge restart')
    print('h0-3',arm,z['bad'],flush=True)
    return p.name,digest(p)


def work(task):
    mode,arm,k,pair,g,tape = task
    st.starts = [stamps['cases'][f'{arm}_{pair}']]
    return st.track((folder,f'{mode}{arm:02d}_0',k,g,tape))


def run(base,lab,out,workers):
    sig = fingerprints(FILES)
    m,info = trainer.load(base,lab)
    rules,cases = path.design(m,lab/'三期复核')
    design = dict(sha256_lf=sig,weights=info['weights'],rules=rules,cases=cases,
                  freeze=digest(lab/'扩展训练/freeze.json'),plan=PLAN)
    require(all(a['eligible'] for a in rules) and [a['ratio'] for a in rules]==PLAN['arms'],'Bridge cases')
    if not (out/'design.json').is_file():
        private_directory(out)
        write_json(out/'design.json',design)
    require(read(out/'design.json')==design and not (out/'index.json').exists(),'C paths restart')
    start = datetime.now().astimezone().isoformat()
    blocks = {}
    n = failed = 0
    # Diagnose suffixes from given states even if a bridge fails. A broken bridge
    # always disqualifies that arm from a joint path statement in the final audit.
    with ProcessPoolExecutor(workers,initializer=init,initargs=(base,lab,out,sig)) as pool:
        trees = dict(pool.map(bridge,range(7)))
        for tag,item in pool.map(work,tasks()):
            require(tag not in blocks,'Task tags')
            blocks[tag] = item
            n += item['stats']['n']
            failed += item['stats']['failed']
            if len(blocks)%100==0:
                print(tag,len(blocks),n,failed,datetime.now().isoformat(),flush=True)
    require(fingerprints(FILES)==sig and len(blocks)==1456 and n==103488,'Expected count')
    write_json(out/'index.json',dict(design=digest(out/'design.json'),trees=trees,parts=blocks,n=n,
               failed=failed,start=start,end=datetime.now().astimezone().isoformat()))
    print('C69',n,failed,flush=True)


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ('base','lab','out'):
        cli.add_argument('--'+name,required=True,type=Path)
    cli.add_argument('--workers',type=int,default=2)
    run(**vars(cli.parse_args()))
