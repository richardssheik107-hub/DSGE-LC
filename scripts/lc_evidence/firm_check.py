"""Compare the analytic collocation operator with centered differences of the entire two-date rule."""
import argparse
from pathlib import Path
import numpy as np

from . import firm_projection as fp
from .record import fingerprints,require,write_json,read,digest

FILES = [*fp.FILES,Path(__file__).resolve()]
PLAN = dict(seed=202612204803,steps=[2e-6,1e-6],relative_limit=2e-5,absolute_limit=1e-8,
            positions=[0,39,67,79,128,143])


def check(base,source,derivatives,out):
    key = fingerprints(FILES)
    x,_,v = fp.nodes.inputs(base,source)
    require(read(derivatives/'start.json')==dict(sha256_lf=fingerprints(fp.jac.FILES),
            design=digest(source/'design.json')),'Derivative version')
    ix = PLAN['positions']
    file = derivatives/'block000.npz'
    require(digest(file)==read(file.with_suffix('.json'))['digest'],'Incomplete first block')
    with np.load(file,allow_pickle=False) as t:
        j = fp.matrix(*(t[k][ix] for k in ('d','z','levels')))
        zero = t['r'][ix]
        z = t['z'][ix]
    x = x[ix]
    m,f = fp.nodes.load(base)
    def objective(v):
        return fp.jac.raw(fp.Corrected(f,v),x)
    offset = float(abs(objective(np.zeros(fp.SIZE))-zero).max())
    require(offset<1e-12,'Rule at zero')
    rng = np.random.default_rng(PLAN['seed'])
    results = []
    for k in [-1,0,1,2,3]:
        u = rng.standard_normal(fp.SIZE)
        if k>=0:
            chunks = np.split(u,np.cumsum(fp.BASIS)[:-1])
            for h,w in enumerate(chunks):
                if k!=h:
                    w[:] = 0
        change = (j@u).reshape(z.shape[0],21)
        scale = float(np.max(abs(change)))
        require(scale>0,'Unidentified probe')
        u /= scale
        change /= scale
        errors = []
        for eps in PLAN['steps']:
            finite = (objective(eps*u)-objective(-eps*u))/(2*eps)
            errors.append(float(abs(finite-change).max()))
        results.append(dict(block=k,peak=scale,errors=errors))
        print(results[-1],flush=True)
    require(max(v['errors'][-1] for v in results)<=PLAN['relative_limit']+PLAN['absolute_limit'],
            'Inconsistent derivative')
    require(key==fingerprints(FILES),'Changed sources')
    write_json(out,dict(sha256_lf=key,plan=PLAN,design=v['design'],block=digest(file),
                        offset=offset,results=results))


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ('base','source','derivatives','out'):
        cli.add_argument('--'+name,type=Path,required=True)
    check(**vars(cli.parse_args()))
