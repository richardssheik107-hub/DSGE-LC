"""Independent, unreduced validation of production-funded storage at all 4,369 nodes."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import monotonic

import numpy as np

from model.dsge.shocks import kernel
from model.dsge.state import Branch,next_state
from . import origin_stock as trial, carry_tree_check as raw
from .record import check_hashes, digest, fingerprints, private_directory, read, require

t, s, d, PLAN = trial.tree, trial.s, trial.d, trial.PLAN
FILES = list(dict.fromkeys([*trial.FILES,*raw.FILES,Path(__file__).resolve()]))


def solve_check(m,row):
    x = trial.state(m,row['index'])
    require(np.array_equal(x,row['x']) and row['given']==PLAN['grid'][row['index']], 'Starting state')
    if not row.get('trials'):
        return dict(passed=False,reason=row.get('error','no trial'))
    last = row['trials'][-1]
    u = np.asarray(last['controls'])
    mask = np.asarray(last['start_active'])
    fn = t.Tree(m,x,0.,mask)
    scaled = t.peak(fn(u))
    active, _ = fn.update(u)
    require(abs(scaled-last['history'][-1]['size'])<PLAN['transition'] and
            np.array_equal(active,last['requested']) and
            (not row['target'] or (scaled<=PLAN['reduced'] and np.array_equal(active,mask))),
            'Last iteration and active set')
    if mask.any() and min(u[mask,t.K])<=0:
        return dict(passed=False,reason='Nonpositive active carry',scaled=scaled)
    reduced = fn.current(u)
    law = kernel(m.p)
    layers, masks = t.layers(u), t.layers(mask)
    original = m.unpack_state(x[0])
    require(original.inventory_prev==0 and np.array_equal(m.pack_state(original),x[0]),'Unfunded initial stock')
    nodes = [{} for _ in range(4)]
    frontier = [((),original)]
    link = 0.
    decisions = {}
    successors = {}
    states = {():original}
    for h in range(3):
        following = []
        for path, st in frontier:
            z = raw.choice(m,st,path,layers,masks)
            decisions[path] = z
            i = raw.key(path)
            candidate = m.unpack_state(reduced[h][0][i])
            require(st.inventory_prev==(decisions[path[:-1]].inventory if path else 0.), 'Physical lag')
            # Compare all compressed state coordinates except the uncompressed collateral shock.
            for attr in ('q_prev','commitment_prev','mature','construction','ramp','bonds','old_positions','old_forward'):
                link = max(link,t.peak(np.asarray(getattr(st,attr))-getattr(candidate,attr)))
            link = max(link,t.peak(st.z[:3]-candidate.z[:3]))
            successors[path] = []
            for j,(_,eps) in enumerate(law):
                ns = next_state(st,z,eps,m.p)
                require(ns.inventory_prev==z.inventory, 'Stock propagation')
                child = path+(j,)
                successors[path].append(child)
                states[child] = ns
                following.append((child,ns))
        frontier = following
    require(link<PLAN['transition'] and len(frontier)==4096 and len(successors)==273,'Three-stage topology')
    worst = -1.
    location = None
    def name(path):
        return '_'.join(map(str,path)) or 'root'
    for key, st in frontier:
        require(st.inventory_prev==0., 'Frozen branch requires zero inventory')
        z, r, err = s.frozen.at_point(m,st)
        decisions[key] = z
        v = raw.audit.inspect(m,st,z,r,False,False,err)
        nodes[3][name(key)] = v
        if v.get('peak',-1.)>worst:
            worst,location = v['peak'],key
    for parent,children in reversed(list(successors.items())):
        branches = [Branch(p,eps,states[z],decisions[z]) for z,(p,eps) in zip(children,law,strict=True)]
        h = len(parent)
        v = raw.audit.raw_node(m,states[parent],decisions[parent],branches,bool(masks[h][raw.key(parent)]),h<=1)
        nodes[h][name(parent)] = v
    failures = [sum(not z['passed'] for z in level.values()) for level in nodes]
    probe = {}
    if location is not None:
        probe,_ = s.au.wealth_cross.scalar(m,states[location])
        require(abs(probe['max_raw']-worst)<PLAN['transition'],'Worst B state')
        probe.update(location=name(location))
    ok = row['target'] and sum(failures)==0 and bool(probe.get('passed'))
    return dict(passed=ok,nodes=nodes,scaled=scaled,probe=probe,link=link,failures=failures)


def init(base,root,source,expected):
    global model, metadata
    model,metadata = d.header(base,root,source)
    require(fingerprints(FILES)==expected,'Drift')


def verify(task):
    inputs,out,anchor,k,sig = task
    key = trial.name(k)
    start = monotonic()
    require(digest(inputs/key)==sig,'Saved solution digest')
    row = read(inputs/key)
    check_hashes(row,trial.FILES)
    require(row['index']==k and row['policy']==metadata['policy'],'State index or B identity')
    if k==0:
        # A byte-identical control already audited under exactly the same initial state.
        old = read(anchor)
        require(old['solution']==row['seed'] and old['ratio']==0 and old['passed'] and
                row['x']==model.base[None].tolist(), 'Three-date control re-use')
        result = dict(passed=old['passed'], borrowed=digest(anchor))
    else:
        try:
            result = solve_check(model,row)
        except (ValueError,OverflowError,ZeroDivisionError,FloatingPointError) as ex:
            result = dict(passed=False,reason=str(ex))
    d.dump(out/key,dict(index=k,solution=sig,**result))
    print(k,round(monotonic()-start,1),result['passed'],result.get('failures'),result.get('reason'),flush=True)
    return key,digest(out/key)


def run(base,root,source,solves,anchor,out,workers):
    sig = fingerprints(FILES)
    idx = read(solves/'index.json')
    check_hashes(idx,trial.FILES)
    order = [0,5,10,11,6,14,13,15,12,4,9,3,8,2,7,1]
    require(set(idx['files'])=={trial.name(k) for k in order}, 'Plans')
    private_directory(out)
    tasks = ((solves,out,anchor,k,idx['files'][trial.name(k)]) for k in order)
    with ProcessPoolExecutor(max_workers=workers,initializer=init,initargs=(base,root,source,sig)) as pool:
        records = dict(pool.map(verify,tasks))
    require(sig==fingerprints(FILES), 'Source changed')
    d.dump(out/'index.json',dict(sha256_lf=sig,files=records,solves=digest(solves/'index.json')))


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ('base','root','source','solves','anchor','out'):
        p.add_argument('--'+arg,type=Path,required=True)
    p.add_argument('--workers',type=int,default=2)
    run(**vars(p.parse_args()))
