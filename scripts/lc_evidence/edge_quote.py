"""Evaluate the boundary 2.30-output-grid case under the same sibling experiment."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import monotonic

import numpy as np

from . import prior_quote as parent
from .record import HERE, digest, fingerprints, private_directory, read, require

SCOPE = HERE/'edge_quote_scope.json'
PLAN = read(SCOPE)
FILES = [*parent.FILES,SCOPE,Path(__file__).resolve()]
trial,d,report = parent.trial,parent.d,parent.report
KEY = PLAN['origin_case']
TRIPLES,label = parent.TRIPLES,parent.label


def inherited(m,triple,collateral=2):
    x = trial.state(m,KEY)
    x[0,:4] = np.asarray([*triple,collateral])*m.p.shock_scales
    return x


def seed(m,lab):
    summary = report.validate(read(report.OUT))
    location = lab/'无期初货/联立'
    ref = read(location/'index.json')
    require(digest(location/'index.json') == summary['inputs'] and summary['cases'][KEY]['conditional'] and
            trial.PLAN['grid'][KEY] == [PLAN['q_multiple'],PLAN['c_multiple']], 'Inherited case')
    parent = report.cs.old.read_case(location,trial.name(KEY),ref)
    require(parent['target'] and parent['zero']['target'] and parent['trials'][-1]['margins'][0]['active'],
            'Prior failed or wrong regime')
    return np.array(parent['zero']['controls'])


def init(base,root,source,lab,fingerprint):
    global model,start,policy,sig
    model,meta = d.header(base,root,source)
    policy = meta['policy']
    start = seed(model,lab)
    sig = fingerprint
    require(sig==fingerprints(FILES),'Source drift')


def process(args):
    out,k = args
    tic = monotonic()
    x = inherited(model,TRIPLES[k])
    dest = out/label(k)
    row = dict(index=k,triple=list(TRIPLES[k]),x=x.tolist(),policy=policy,sha256_lf=sig)
    if dest.exists():
        saved = read(dest)
        require(all(saved[a]==b for a,b in row.items()),'Changed restart')
        row = saved
    else:
        try:
            with np.errstate(invalid='raise',over='raise',divide='raise'):
                row.update(parent.solve(model,x,start,row))
        except (ValueError,FloatingPointError,ZeroDivisionError,OverflowError,np.linalg.LinAlgError) as ex:
            row.update(target=False,error=str(ex))
        d.dump(dest,row)
    print(k,TRIPLES[k],round(monotonic()-tic,2),row['target'],row.get('error'),row.get('gap0'),flush=True)
    return dest.name,digest(dest)


order = parent.order


def run(base,root,source,lab,out,workers):
    hashes = fingerprints(FILES)
    if (out/'design.json').is_file():
        require(read(out/'design.json')==hashes and not (out/'index.json').exists(),'Prior run')
    else:
        private_directory(out)
        d.dump(out/'design.json',hashes)
    with ProcessPoolExecutor(workers,initializer=init,initargs=(base,root,source,lab,hashes)) as pool:
        results = dict(pool.map(process,((out,k) for k in order())))
    require(hashes==fingerprints(FILES),'Prior solve drift')
    d.dump(out/'index.json',dict(sha256_lf=hashes,files=results))


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ('base','root','source','lab','out'):
        p.add_argument('--'+arg,type=Path,required=True)
    p.add_argument('--workers',type=int,default=2)
    run(**vars(p.parse_args()))
