"""Local section 353. Reevaluate frozen rock controls at fixed state displacements."""
import argparse
from pathlib import Path

import numpy as np

from . import emp_refine as ref
from .record import (ROOT,digest,fingerprints,private_directory,read,require,write_json)

DOC = ROOT/'references/lc_evidence_emp_wealth_check_20261225.json'
FILES = list(dict.fromkeys([*ref.FILES,DOC,Path(__file__).resolve()]))
PLAN = read(DOC)
K = PLAN['probe_path']
DATES = PLAN['known']+PLAN['controls']
COMMON = PLAN['all_paths']
EXTRA = PLAN['probe_only']
TOL = PLAN['criteria']
audit = ref.ep.driver().audit


def load(parent, enlarged, design):
    require(design in PLAN['sources'], 'Existing paired paths only')
    if design=='paired':
        summary,series,bad = ref.ep.unpack(parent,'rock')
        root = parent
    else:
        summary,series,bad = ref.unpack(parent,enlarged,'rock','replay')
        root = enlarged
    folder = root/'histories/rock'/design
    require([(b['path'],b['t']) for b in bad]==[(2,t) for t in
            ([104,108,109,110,118] if design=='paired' else [104,108,109,110])],
            'Same failed records')
    labels = None
    raw = []
    for t in range(0,120,12):
        with np.load(folder/f't{t}.npz',allow_pickle=False) as chunk:
            if labels is None:
                labels = chunk['labels']
            np.testing.assert_array_equal(labels,chunk['labels'])
            raw.append(chunk['raw'])
    series['raw'] = np.concatenate(raw).swapaxes(0,1)
    require(series['raw'].shape==(16,120,560) and len(set(labels))==560,'All columns')
    rng = np.random.default_rng(PLAN['seed'])
    np.testing.assert_array_equal(series['sign'],np.c_[np.arange(16),rng.integers(16,size=(16,119))])
    return summary,series,labels


def hybrid(x, target, mode):
    chosen = (COMMON|EXTRA)[mode]
    groups = PLAN['groups']|{'W':[11],'I':[12],'D':[13]}
    w = np.broadcast_to(x,(len(x),27)).copy()
    for key,b in chosen.items():
        idx = groups[key]
        w[:,idx] = target[:,idx] if b==1 else (1-b)*x[:,idx]+b*target[:,idx]
    return w


def frame(m, series, t):
    saved = series['state'][:,t]
    start = series['state'][series['sign'][:,t],0]
    z = np.tile(m.base,(16,1))
    z[:,:4] += m.eps[series['sign'][:,t]]*m.p.shock_scales
    np.testing.assert_array_equal(start,z)
    blocks = [hybrid(saved,start,mode) for mode in COMMON]
    blocks += [np.vstack([hybrid(saved[K:K+1],start[K:K+1],name) for name in EXTRA])]
    return np.stack(blocks)


def evaluate(m,f,x,labels):
    z = f(x)
    y = m.successors(x,z)
    require(y.shape==(len(x),16,27), 'All successor states')
    nxt = f(y.reshape(-1,27))
    future = {k:v.reshape(len(x),16,*v.shape[1:]) for k,v in nxt.items()}
    reduced = m.conditions(x,z,future,False).reshape(len(x),26)
    rows = list(audit.check(m,x,z,y,nxt))
    require(len(rows)==len(x) and all(list(q['raw'])==list(labels) for q in rows),'All checks')
    raw = np.array([list(q['raw'].values()) for q in rows])
    np.testing.assert_allclose(abs(reduced).max(1),raw[:,list(labels).index('raw_reduced')],
                               rtol=0.,atol=1.e-14)
    peak = abs(raw).max(1)
    floor,settlement = [np.array([v[k] for v in rows]) for k in ('floor','settlement')]
    passed = (peak<=TOL['raw'])&(floor>TOL['floor'])&(settlement<=TOL['settlement'])
    return dict(raw=raw,red=reduced,peak=peak,floor=floor,settlement=settlement,passed=passed,
                y=y,spot=z['spot'],h=z['h'],consumption=z['consumption'],
                next_spot=future['spot'],next_consumption=future['consumption'],
                price=z['bond_price'],bonds=z['next_bonds'])


def solve(parent,enlarged,out,design,resume):
    path = out/design
    if not resume or not path.exists():
        private_directory(path)
    require(not (path/'audit.json').exists(),'Preserve finished audits')
    summary,series,labels = load(parent,enlarged,design)
    if design=='paired':
        m,f,rec = ref.ep.frozen(parent,'rock')
    else:
        m,f,rec = ref.frozen(parent,enlarged,'rock')
    require((summary['policy'],summary['correction'],summary['training'])==
            (rec['policy'],rec['correction'],rec['sample']),'No policy substitution')
    provenance = dict(sha256_lf=fingerprints(FILES),source=summary,plan=PLAN,
                      beta=m.p.beta,gamma=list(m.p.gamma),weights=m.prob.tolist())
    hashes = []
    for t in DATES:
        history = frame(m,series,t)
        file = path/f't{t}.npz'
        side = file.with_suffix('.json')
        if resume and side.exists():
            require(read(side)==dict(meta=provenance,t=t,sha=digest(file)),'Checkpoint')
        else:
            pieces = []
            for x in history:
                pieces.append(evaluate(m,f,x,labels))
            values = {k:np.stack([b[k] for b in pieces]) for k in pieces[0]}
            require(all(np.isfinite(q).all() for q in values.values()),'Finite diagnostic')
            np.testing.assert_allclose(values['raw'][0],series['raw'][:,t],atol=1.e-13,rtol=0.)
            np.testing.assert_array_equal(values['passed'][0],series['passed'][:,t])
            np.testing.assert_allclose(values['y'][0,np.arange(16),series['sign'][:,t+1]],
                                       series['state'][:,t+1],atol=1.e-13,rtol=0.)
            with file.open('xb') as stream:
                np.savez_compressed(stream,**values,x=history,labels=labels,base=m.base,
                                    widths=m.widths,sign=series['sign'][:,t])
            write_json(side,dict(meta=provenance,t=t,sha=digest(file)))
        hashes.append(digest(file))
        print(design,t,hashes[-1][:10],flush=True)
    write_json(path/'audit.json',dict(meta=provenance,hashes=hashes))


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    for key in ('parent','enlarged','out'):
        parser.add_argument('--'+key,type=Path,required=True)
    parser.add_argument('--case',choices=PLAN['sources'],required=True)
    parser.add_argument('--resume',action='store_true')
    args = parser.parse_args()
    solve(args.parent,args.enlarged,args.out,args.case,args.resume)
