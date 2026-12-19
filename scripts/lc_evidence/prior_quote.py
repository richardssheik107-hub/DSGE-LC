"""Can a positive-storage pressure case price the inherited one-month futures contract?"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import monotonic
from itertools import product

import numpy as np

from . import origin_stock_report as report
from .record import HERE, check_hashes, digest, fingerprints, private_directory, read, require

trial = report.trial
tree, c, d, s = trial.tree, trial.c, trial.d, trial.s
SCOPE = HERE/'prior_quote_scope.json'
PLAN = read(SCOPE)
FILES = [*report.FILES,report.OUT,SCOPE,Path(__file__).resolve()]
KEY = PLAN['origin_case']
TRIPLES = list(product((-2,0,2),repeat=3))


def label(j):
    return f'node_{j:02d}.json'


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


def solve(m,x,initial,row):
    zero = d.solve(d.Bridge(m,x,0.),initial)
    row['zero'] = zero
    require(zero['target'], 'Zero initialization')
    first = np.array(zero['controls'])
    u = np.r_[first[0],0.,first[1:].ravel()]
    fn = c.Joint(m,x,0.)
    row['gap0'] = fn.top(u)[0][-1]*m.c0.spot
    active = row['gap0'] < 0
    if active:
        interior = c.solve(fn,u)
        row['interior'] = interior
        if interior['target'] and interior['controls'][tree.K] > 0:
            u = np.array(interior['controls'])
    h,y = c.split(u)
    require(tree.peak(y[::2]-y[1::2])<1e-8,'Slack controls')
    _, first, b = fn.top(u)
    x2 = m.successors(first,b)[::2,::2].reshape(-1,m.ns)
    leaf = np.vstack([d.normalize(m,x2[j:j+8]) for j in range(0,len(x2),8)])
    guess = np.vstack([h, np.c_[np.vstack([y[::2],leaf]), np.zeros(72)]])
    mask = tree.active_set(active,np.zeros(8,bool))
    return tree.regime(m,x,0.,mask,guess)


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
                row.update(solve(model,x,start,row))
        except (ValueError,FloatingPointError,ZeroDivisionError,OverflowError,np.linalg.LinAlgError) as ex:
            row.update(target=False,error=str(ex))
        d.dump(dest,row)
    print(k,TRIPLES[k],round(monotonic()-tic,2),row['target'],row.get('error'),row.get('gap0'),flush=True)
    return dest.name,digest(dest)


def order():
    first = [13,0,26,6,20]
    return first+[k for k in range(27) if k not in first]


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
