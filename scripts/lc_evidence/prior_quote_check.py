"""Fresh-process validation of all sibling continuations at the highest collateral requirement."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from dataclasses import replace
from time import monotonic, sleep

import numpy as np

from model.dsge.shocks import kernel
from model.dsge.state import Branch,next_state
from . import prior_quote as trial, carry_tree_check as raw
from .record import check_hashes, digest, fingerprints, private_directory, read, require

t, s, d, PLAN = trial.tree, trial.s, trial.d, trial.PLAN
FILES = list(dict.fromkeys([*trial.FILES,*raw.FILES,Path(__file__).resolve()]))


def solve_check(m,row):
    x = trial.inherited(m,trial.TRIPLES[row['index']])
    require(np.array_equal(x,row['x']) and row['triple']==list(trial.TRIPLES[row['index']]), 'Starting state')
    if not row.get('trials'):
        return dict(passed=False,reason=row.get('error','no trial'))
    last = row['trials'][-1]
    u = np.asarray(last['controls'])
    mask = np.asarray(last['start_active'])
    fn = t.Tree(m,x,0.,mask)
    scaled = t.peak(fn(u))
    active, _ = fn.update(u)
    require(abs(scaled-last['history'][-1]['size'])<PLAN['identity'] and
            np.array_equal(active,last['requested']) and
            (not row['target'] or (scaled<=PLAN['target'] and np.array_equal(active,mask))),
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
    require(link<PLAN['identity'] and len(frontier)==4096 and len(successors)==273,'Three-stage topology')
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
        require(abs(probe['max_raw']-worst)<PLAN['identity'],'Worst B state')
        probe.update(location=name(location))
    ok = row['target'] and sum(failures)==0 and bool(probe.get('passed'))
    roots,delta = {},0.
    if location is not None:
        require(all(z.collateral_multiplier==0. for z in decisions.values()) and
                0.<m.p.shock_persistence[3]<1.,'Slack continuation')
        # Rebuild every current sibling and its sixteen immediate successors.
        # Test the equality of B decisions also at the worst third-date node.
        for k in (-2,0,2):
            xk = trial.inherited(m,trial.TRIPLES[row['index']],k)
            st = m.unpack_state(xk[0])
            decision = raw.choice(m,st,(),layers,masks)
            delta = max(delta,compare(decision,decisions[()]))
            branches = []
            for i,(prob,e) in enumerate(law):
                ns = next_state(st,decision,e,m.p)
                future = raw.choice(m,ns,(i,),layers,masks)
                delta = max(delta,compare(future,decisions[(i,)]))
                branches.append(Branch(prob,e,ns,future))
            root = raw.audit.raw_node(m,st,decision,branches,bool(mask[0]),True)
            z = states[location].z.copy()
            z[3] += (k-2)*m.p.shock_scales[3]*m.p.shock_persistence[3]**3
            leaf = replace(states[location],z=z)
            b,r,err = s.frozen.at_point(m,leaf)
            delta = max(delta,compare(b,decisions[location]))
            leaf_audit = raw.audit.inspect(m,leaf,b,r,False,False,err)
            roots[str(k)] = dict(at_root=root,at_leaf=leaf_audit)
        ok = ok and all(z['passed'] for v in roots.values() for z in v.values())
        if ok:
            require(delta<PLAN['identity'] and all(roots[str(k)]['at_root']['margin']['collateral']>=
                    roots['2']['at_root']['margin']['collateral'] for k in (-2,0,2)),'Collateral comparison')
    return dict(passed=ok,nodes=nodes,roots=roots,scaled=scaled,failures=failures,probe=probe,
                decision_error=delta,link=link)


def compare(a,b):
    x,y = a.as_dict(),b.as_dict()
    require(set(x)==set(y),'Decision keys')
    return max(t.peak(np.asarray(x[k])-y[k]) for k in x if np.size(x[k]))


def init(base,root,source,sig):
    global model,metadata
    model,metadata = d.header(base,root,source)
    require(fingerprints(FILES)==sig,'Input drift')


def load_saved(path):
    end = monotonic()+14400.
    while monotonic()<end:
        if path.is_file():
            try:
                sig = digest(path)
                row = read(path)
                if digest(path)==sig:
                    return sig,row
            except (OSError,UnicodeError,ValueError):
                pass
        sleep(10.)
    raise TimeoutError(path.name)


def task(args):
    solves,out,k = args
    key = trial.label(k)
    sig,row = load_saved(solves/key)
    check_hashes(row,trial.FILES)
    require(row['index']==k and row['policy']==metadata['policy'],'B / index')
    tic = monotonic()
    if (out/key).exists():
        value = read(out/key)
        require(value['solution']==sig and value['index']==k,'Restart')
    else:
        try:
            value = solve_check(model,row)
        except (ValueError,FloatingPointError,OverflowError,ZeroDivisionError) as e:
            value = dict(passed=False,error=str(e))
        d.dump(out/key,dict(solution=sig,index=k,**value))
    print(k,round(monotonic()-tic,1),value['passed'],value.get('failures'),value.get('error'),flush=True)
    return key,sig,digest(out/key)


def run(base,root,source,solves,out,workers):
    sig = fingerprints(FILES)
    if not (out/'design.json').exists():
        private_directory(out)
        d.dump(out/'design.json',sig)
    require(read(out/'design.json')==sig and not (out/'index.json').exists(),'New/restart identifiers')
    with ProcessPoolExecutor(workers,initializer=init,initargs=(base,root,source,sig)) as pool:
        files = list(pool.map(task,((solves,out,k) for k in trial.order())))
    sha,idx = load_saved(solves/'index.json')
    check_hashes(idx,trial.FILES)
    require(sig==fingerprints(FILES) and idx['files']=={k:a for k,a,_ in files} and
            all(digest(solves/k)==a and digest(out/k)==b for k,a,b in files),'Final ledger')
    d.dump(out/'index.json',dict(sha256_lf=sig,files={k:b for k,_,b in files},solves=sha,policy=read(solves/files[0][0])['policy']))


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    for arg in ('base','root','source','solves','out'):
        cli.add_argument('--'+arg,type=Path,required=True)
    cli.add_argument('--workers',type=int,default=1)
    run(**vars(cli.parse_args()))
