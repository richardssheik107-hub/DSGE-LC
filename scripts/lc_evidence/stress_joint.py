"""Re-solve every three-date system after freezing C. No validation trajectory is used."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import monotonic

import numpy as np

from . import stress_fit as trainer
from .record import HERE,check_hashes,digest,fingerprints,private_directory,read,require,write_json

SCOPE = HERE/'stress_joint_scope.json'
PLAN = read(SCOPE)
FILES = [*trainer.FILES,SCOPE,Path(__file__).resolve()]
path = trainer.grid.path
t,d = path.t,path.d
GRID = trainer.PLAN['arms']


def init(base,lab,sig):
    global m,folder,index
    m,stamp = trainer.load(base,lab)
    require(stamp['weights']==PLAN['weights'] and sig==fingerprints(FILES),'C identity')
    folder = lab/'三期复核/联立'
    index = read(folder/'index.json')
    check_hashes(index,t.FILES)


def solve(arg):
    arm,out = arg
    tic = monotonic()
    ratio = GRID[arm]
    name = d.name(None,ratio)
    sha = digest(folder/name)
    require(sha==index['files'][name],'Bridge initial')
    row = read(folder/name)
    require(row['target'] and row['ratio']==ratio,'B starting point')
    last = row['trials'][-1]
    meta = dict(ratio=ratio,draw=None,arm=arm,seed=sha,policy=PLAN['weights'])
    if (out/name).exists():
        ans = read(out/name)
        require(all(ans[k]==v for k,v in meta.items()),'Saved result')
    else:
        try:
            with np.errstate(invalid='raise',over='raise',divide='raise'):
                r = t.regime(m,m.base[None],ratio*m.c0.q,np.asarray(last['start_active']),
                             np.asarray(last['controls']))
            ans = dict(**meta,**r)
        except (ValueError,FloatingPointError,OverflowError,np.linalg.LinAlgError,ZeroDivisionError) as e:
            ans = dict(**meta,target=False,error=str(e))
        d.dump(out/name,ans)
    print(arm,round(monotonic()-tic,1),ans['target'],ans.get('error'),
          [[a['size'] for a in tr['history']] for tr in ans.get('trials',[])],flush=True)
    return name,digest(out/name)


def run(base,lab,out,workers):
    sig = fingerprints(FILES)
    if not (out/'design.json').is_file():
        private_directory(out)
        write_json(out/'design.json',sig)
    require(read(out/'design.json')==sig and not (out/'index.json').is_file(),'Joint restart')
    with ProcessPoolExecutor(workers,initializer=init,initargs=(base,lab,sig)) as pool:
        results = dict(pool.map(solve,[(arm,out) for arm in (0,6,1,2,3,4,5)]))
    require(sig==fingerprints(FILES) and len(results)==7,'Source')
    write_json(out/'index.json',dict(sha256_lf=sig,policy=PLAN['weights'],files=results))


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ('base','lab','out'):
        cli.add_argument('--'+name,type=Path,required=True)
    cli.add_argument('--workers',type=int,default=2)
    run(**vars(cli.parse_args()))
