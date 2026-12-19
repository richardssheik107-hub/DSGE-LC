"""Equal-weight policy comparisons on shared development states prior to validation."""
import argparse
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from . import region_fit as fit
from .record import private_directory, digest, fingerprints, read, require, rows, write_json

FILES = [*fit.FILES,Path(__file__).resolve()]


def states(base):
    root = fit.nodes.old(base)
    prior = root/'独立验证_S'
    idx = read(prior/'index.json')
    require(digest(prior/'index.json')==read(fit.nodes.prev.RECEIPT)['index'][3],'Development source')
    m,_ = fit.s.load(base,root/'冻结投影_S')
    rng = np.random.default_rng(202612191016)
    starts = []
    for direction in range(0,16,2):
        key = f'constant_{direction:03d}'
        table = rows(prior/key/'history.csv',idx['parts'][key]['local_sha256']['history.csv'])
        x = np.array([fit.nodes.prev.state(r) for r in table if r['kind']=='constant'])
        require(len(x)==69,'Incomplete constant prefix')
        n = 96 if direction in (0,4) else 32
        for h in (46,55,61,65):
            starts.append((n,h,x[h-1]))
    result = []
    for n,h,x in starts:
        p = np.tile(x,(n,1))
        for j in range(1,70-h):
            p = m.successors(p,m.controls(None,p))[np.arange(n),rng.integers(16,size=n)]
            if j in (1,3,4,6,11,14,23):
                result.append(p)
    return np.vstack(result)


def compare(base,root,variant,workers):
    path = private_directory(root/('核对_'+variant))
    design = root/'开发对照.npy'
    if not design.exists():
        v = states(base)
        with design.open('xb') as f:
            np.save(f,v,allow_pickle=False)
    x = np.load(design,allow_pickle=False)
    _,coef,desc = fit.candidate(base,root,variant,4)
    tasks = [(base,v,variant,coef) for v in np.array_split(x,workers*2)]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        result = np.vstack(list(pool.map(fit.assess,tasks)))
    with (path/'errors.npy').open('xb') as f:
        np.save(f,result,allow_pickle=False)
    record = dict(sha256_lf=fingerprints(FILES),variant=variant,step=4,n=len(x),
                  design=digest(design),errors=digest(path/'errors.npy'),
                  node_peak=desc['steps'][-1]['training']['peak'],
                  probe_peak=desc['steps'][-1]['development']['peak'],extra=fit.peaks(result))
    write_json(path/'audit.json',record)
    print(record['variant'],record['n'],record['extra'],flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--base',type=Path,required=True)
    cli.add_argument('--root',type=Path,required=True)
    cli.add_argument('--variant',required=True,choices=list(fit.VARIANTS))
    cli.add_argument('--workers',type=int,default=6)
    a=cli.parse_args()
    compare(a.base,a.root,a.variant,a.workers)
