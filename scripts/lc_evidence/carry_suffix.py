"""Follow exact two-innovation strata from each audited three-decision tree into B."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from dataclasses import replace
from pathlib import Path

import numpy as np

from model.dsge.state import next_state
from . import carry_tree_check as check, release_paths as run
from .record import (HERE, check_hashes, digest, fingerprints, private_directory, read, require, write_json)

SCOPE = HERE/'carry_suffix_scope.json'
PLAN = read(SCOPE)
FILES = list(dict.fromkeys([*check.FILES,*run.FILES,SCOPE,Path(__file__).resolve()]))
st, t = run.st, check.t
d, s = t.d, t.s
KEYS = {'P':'spot', 'Q':'q', 'F':'forward', 'C':'commitment', 'J_choice':'investment',
        'I':'inventory', 'flexible':'flexible', 'output':'output'}


def design(m, source):
    solves = source/'联立'
    verify = source/'原式'
    a, b = read(solves/'index.json'), read(verify/'index.json')
    check_hashes(a, t.FILES)
    check_hashes(b, check.FILES)
    require(b['solves'] == digest(solves/'index.json') and a['policy'] == b['policy'] == run.PLAN['weights']
            and set(a['files']) == set(b['files']) == {d.name(None,x) for _,x in t.PLAN['grid']}, 'Tree inputs')
    rules, initial = [], {}
    for arm, (_,ratio) in enumerate(t.PLAN['grid']):
        k = d.name(None, ratio)
        require(a['files'][k] == digest(solves/k) and b['files'][k] == digest(verify/k), 'Frozen tree')
        rec, trial = read(solves/k), read(verify/k)
        require(rec['ratio'] == trial['ratio'] == ratio and trial['solution'] == a['files'][k], 'Tree ratio')
        rule = dict(arm=arm, ratio=ratio, solution=a['files'][k], audit=b['files'][k], eligible=trial['passed'],
                    error=trial.get('error'), failures=trial.get('failures'))
        rules.append(rule)
        if not rule['eligible']:
            continue
        require(rec['target'] and trial['failures']==[0]*4 and
                [len(r) for r in trial['nodes']]==[1,16,256,4096], 'First three dates')
        last = rec['trials'][-1]
        layers, masks = t.layers(np.array(last['controls'])), t.layers(np.array(last['start_active']))
        state0 = replace(m.unpack_state(m.base), inventory_prev=ratio*m.c0.q)
        c0 = check.choice(m,state0,(),layers,masks)
        require(trial['nodes'][0]['root']['choice']==c0.as_dict(), 'Date-0 policy')
        for i,e in enumerate(m.eps):
            state1 = next_state(state0,c0,e,m.p)
            c1 = check.choice(m,state1,(i,),layers,masks)
            require(trial['nodes'][1][str(i)]['choice']==c1.as_dict(), 'Date-1 policy')
            for j,g in enumerate(m.eps):
                state2 = next_state(state1,c1,g,m.p)
                c2 = check.choice(m,state2,(i,j),layers,masks)
                require(c2.inventory==0 and trial['nodes'][2][f'{i}_{j}']['passed'], 'End stock or failed parent')
                u = m.pack_state(next_state(state2,c2,m.eps[0],m.p))
                u[:4] = state2.z
                levels = {key:[float(getattr(c,name)) for c in (c0,c1,c2)] for key,name in KEYS.items()}
                initial[f'{arm}_{16*i+j}'] = dict(pair=[i,j], arm=arm, state=u.tolist(), levels=levels)
    return rules, initial


def streams():
    horizon = PLAN['H']-2
    for k in range(16):
        signs = np.full((2,horizon), k)
        signs[1, PLAN['H']//2-2:] = 15-k
        yield 'stress', k, k*17, 0, signs
    n, size = PLAN['n'], PLAN['chunk']
    require(len(PLAN['seeds'])==n and n % size == 0, 'Panel design')
    tapes = np.stack([np.random.default_rng(seed).integers(16,size=(256,horizon))
                      for seed in PLAN['seeds']],axis=1)
    for group in range(n//size):
        for pair in range(256):
            yield 'strata', 256*group+pair, pair, group, tapes[pair, group*size:(group+1)*size]


def jobs(rules):
    for mode,k,pair,group,tape in streams():
        for row in rules:
            if row['eligible']:
                yield mode,row['arm'],k,pair,group,tape


def init(base,root,sig,states):
    global prefixes
    require(fingerprints(FILES) == sig, 'Start drift')
    prefixes = states
    st.init(base,root,[],fingerprints(st.FILES),digest(Path(__file__)))


def task(info):
    directory, mode, arm, k, pair, group, tape = info
    st.starts = [prefixes[f'{arm}_{pair}']]
    return st.track((directory, f'{mode}{arm:02d}_0', k, group, tape))


def run_all(base, root, source, out, workers):
    stamp = datetime.now().astimezone().isoformat()
    sig = fingerprints(FILES)
    m, meta = st.rp.policy.load(base, root)
    rules, states = design(m,source)
    plan = dict(sha256_lf=sig, rules=rules, plan=PLAN, policy=meta['weights'], cases=states)
    if (out/'design.json').exists():
        require(plan == read(out/'design.json') and not (out/'index.json').exists(), 'Restart identity')
    else:
        private_directory(out)
        write_json(out/'design.json', plan)
    stream = list(jobs(rules))
    print(stamp, 'rules', [(v['ratio'],v['eligible']) for v in rules],len(stream),flush=True)
    parts = {}
    n = failed = 0
    with ProcessPoolExecutor(max_workers=workers, initializer=init, initargs=(base,root,sig,states)) as pool:
        for tag, rec in pool.map(task, ((out, *r) for r in stream)):
            parts[tag] = rec
            n += rec['stats']['n']
            failed += rec['stats']['failed']
            if len(parts)%96==0 or (rec['stats']['failed'] and failed<15):
                print(len(parts),tag,n,failed,datetime.now().isoformat(),flush=True)
    require(len(parts)==len(stream) and sig==fingerprints(FILES), 'Coverage or drift')
    finish = datetime.now().astimezone().isoformat()
    write_json(out/'index.json', dict(**plan, start=stamp, end=finish, parts=parts, workers=workers,
                                      failed=failed, n=n))
    print(finish,n,failed,flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('base','root','source','out'):
        p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--workers',type=int,default=8)
    run_all(**vars(p.parse_args()))
