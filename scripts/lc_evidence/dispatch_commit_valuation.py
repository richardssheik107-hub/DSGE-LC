"""#796. Sealed nested repricing decisions with primal/dual certificates."""
import argparse
from pathlib import Path
from time import perf_counter
import numpy as np

from . import dispatch_commit_quotes as core
from .record import ROOT,read,digest,fingerprints,require


old = core.old
spec = core.planes
FILES = [*core.FILES,Path(__file__).resolve()]
FOLDER = 'valuation796'


def signature():
    spec.signature()
    return old.canonical(fingerprints(FILES))


def assess(b,edition):
    proof,checks = [],[]
    previous = None
    rows = []
    for stage in b['blocks']:
        if checks and not checks[-1]['ok']:
            checks.append(dict(ok=False,subset=True))
            continue
        rows.append(stage)
        if previous is not None and np.max(stage@previous)<=old.solver.TOL:
            checks.append(dict(ok=True,carried=True))
            continue
        ok,w,s = old.solver.solve(np.vstack(rows),edition)
        proof.append(w)
        checks.append(dict(ok=ok,stats=s))
        if ok:
            previous = w
    actual = core.exact(b,previous) if checks[-1]['ok'] else None
    return dict(steps=checks,exact=actual,interior=b['interior']),proof


def products(lab,edition,lane):
    inputs = old.sources(lab,edition)
    data = spec.variables(lab,edition)
    key = spec.signature()
    for d,mask in spec.target(lab).items():
        for i in range(lane,len(mask),8):
            if not mask[i].any():
                continue
            r = old.item(data[0][d],i)
            name = spec.prefix(lab,d,i)
            ab = spec.verify(name,key,d,i,spec.params(data,d,i))
            yield d,i,inputs[d],r,ab,mask[i]


def run(lab,edition,lane):
    clock = perf_counter()
    folder = lab/FOLDER
    require(not folder.is_relative_to(ROOT) and folder.resolve()==folder,'Local pricing records')
    folder.mkdir(parents=True,exist_ok=True)
    path = folder/f'{edition}{lane}.json'
    require(not path.exists() and not path.with_suffix('.npz').exists(),'Preserve sealed records')
    code = signature()
    weights,records,links = [],{},{}
    for d,i,entry,r,ab,m in products(lab,edition,lane):
        links[f'{d}_{i}'] = digest(spec.prefix(lab,d,i))
        for s,t in np.argwhere(m):
            case = core.construct(entry,r,ab,i,int(s),int(t))
            record,proof = assess(case,edition)
            weights.extend(proof)
            records[f'{d}_{i}_{s}_{t}'] = record
        print(lane,edition,d,i,len(records),len(weights),round(perf_counter()-clock,2),flush=True)
    require(code==signature(),'No changes during the run')
    np.savez(path.with_suffix('.npz'),ends=np.cumsum([len(w) for w in weights]),values=np.concatenate(weights))
    old.store(path,dict(id=796,source=code,edition=edition,lane=lane,links=links,
                       records=records,proof=digest(path.with_suffix('.npz'))))


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--lab',type=lambda s:Path(s).resolve(),required=True)
    parser.add_argument('--edition',choices=('A','B'),required=True)
    parser.add_argument('--lane',type=int,choices=range(8),required=True)
    run(**vars(parser.parse_args()))
