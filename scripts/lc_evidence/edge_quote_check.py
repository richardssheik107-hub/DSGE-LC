"""Independent raw audit of the near-zero-carry case via a recursive 16-way walk."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path
from time import monotonic

import numpy as np

from model.dsge.shocks import kernel
from model.dsge.state import Branch, next_state
from . import edge_quote as trial, prior_quote_check as high
from .record import check_hashes, digest, fingerprints, private_directory, read, require

t,s,d,raw = high.t,high.s,high.d,high.raw
PLAN = trial.PLAN
FILES = list(dict.fromkeys([*high.FILES,*trial.FILES,Path(__file__).resolve()]))
load_saved = high.load_saved


def solve_check(m,row):
    triple = trial.TRIPLES[row['index']]
    x = trial.inherited(m,triple)
    require(np.array_equal(x,row['x']) and row['triple']==list(triple),'Starting state')
    if not row.get('trials'):
        return dict(passed=False,error=row.get('error','missing trials'))
    last = row['trials'][-1]
    u,mask = np.asarray(last['controls']),np.asarray(last['start_active'])
    fn = t.Tree(m,x,0.,mask)
    scaled = t.peak(fn(u))
    active,_ = fn.update(u)
    require(abs(scaled-last['history'][-1]['size'])<PLAN['identity'] and
            np.array_equal(active,last['requested']) and
            (not row['target'] or (scaled<=PLAN['target'] and np.array_equal(active,mask))),
            'Solver identity')
    require(not mask.any() or min(u[mask,t.K])>0,'Nonpositive active carry')
    law = kernel(m.p)
    require(len(law)==16 and 0.<m.p.shock_persistence[3]<1.,'Collateral dominance')
    controls,flags = t.layers(u),t.layers(mask)
    reduced = fn.current(u)
    nodes = [{},{},{},{}]
    link = 0.
    worst = {'peak':-1.}
    roots,first = {},{}

    def walk(st,path):
        nonlocal link
        h = len(path)
        name = '_'.join(map(str,path)) or 'root'
        if h==3:
            require(st.inventory_prev==0,'B regime')
            z,r,err = s.frozen.at_point(m,st)
            v = raw.audit.inspect(m,st,z,r,False,False,err)
            if v.get('peak',-1.)>worst['peak']:
                worst.update(peak=v['peak'],key=name,state=st,choice=z)
        else:
            k = raw.key(path)
            actual = m.pack_state(replace(st,inventory_prev=0.))
            link = max(link,t.peak(np.delete(actual-reduced[h][0][k],3)))
            z = raw.choice(m,st,path,controls,flags)
            branches = []
            for i,(prob,e) in enumerate(law):
                ns = next_state(st,z,e,m.p)
                require(ns.inventory_prev==z.inventory,'Stock path')
                child = walk(ns,path+(i,))
                branches.append(Branch(prob,e,ns,child))
                if h==0:
                    first[i] = child
            v = raw.audit.raw_node(m,st,z,branches,bool(flags[h][k]),h<2)
        require(z.collateral_multiplier==0.,'Multiplier in slack path')
        nodes[h][name] = v
        return z

    top = walk(m.unpack_state(x[0]),())
    require([len(r) for r in nodes]==[1,16,256,4096] and link<PLAN['identity'],'Tree links')
    errors = [sum(not z['passed'] for z in layer.values()) for layer in nodes]
    if 'state' not in worst:
        return dict(passed=False,error='No defined B state',nodes=nodes,failures=errors)
    probe,_ = s.au.wealth_cross.scalar(m,worst['state'])
    require(abs(probe['max_raw']-worst['peak'])<PLAN['identity'],'B scalar')
    delta = 0.
    for k in (-2,0,2):
        q = trial.inherited(m,triple,k)
        st = m.unpack_state(q[0])
        decision = raw.choice(m,st,(),controls,flags)
        delta = max(delta,high.compare(decision,top))
        branches = []
        for i,(prob,e) in enumerate(law):
            ns = next_state(st,decision,e,m.p)
            future = raw.choice(m,ns,(i,),controls,flags)
            delta = max(delta,high.compare(first[i],future))
            branches.append(Branch(prob,e,ns,future))
        root = raw.audit.raw_node(m,st,decision,branches,bool(mask[0]),True)
        z = worst['state'].z.copy()
        z[3] += (k-2)*m.p.shock_scales[3]*m.p.shock_persistence[3]**3
        leaf = replace(worst['state'],z=z)
        b,r,err = s.frozen.at_point(m,leaf)
        delta = max(delta,high.compare(b,worst['choice']))
        leaf_audit = raw.audit.inspect(m,leaf,b,r,False,False,err)
        roots[str(k)] = dict(at_root=root,at_leaf=leaf_audit)
    ok = row['target'] and sum(errors)==0 and probe['passed'] and all(
        z['passed'] for v in roots.values() for z in v.values())
    if ok:
        require(delta<PLAN['identity'] and all(roots[str(k)]['at_root']['margin']['collateral']>=
                roots['2']['at_root']['margin']['collateral'] for k in (-2,0,2)),'Collateral comparison')
    return dict(passed=ok,nodes=nodes,roots=roots,scaled=scaled,failures=errors,probe=probe,
                decision_error=delta,link=link)


def init(base,root,source,sig):
    global model,metadata
    model,metadata = d.header(base,root,source)
    require(fingerprints(FILES)==sig,'Input drift')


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
