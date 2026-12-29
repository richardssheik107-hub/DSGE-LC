"""#877 archived conditional finance support. Reuse the original signed D stream only."""
import argparse
from pathlib import Path

import numpy as np
from . import dispatch_industry_roll_anchor as anchor, dispatch_industry_spot_leg as spot
from .record import ROOT, read, require, fingerprints, digest

REG = ROOT/'references/lc_evidence_dispatch_industry_roll_support_20261229.json'
FILES = list(dict.fromkeys([*anchor.FILES,*spot.FILES,spot.PUBLIC,REG,Path(__file__).resolve()]))
save = spot.c.issue.basis.seal


def signature():
    require(read(REG)['id']==877 and len(anchor.DAYS)==20,'Adjacent windows')
    return spot.c.issue.basis.canonical(fingerprints(FILES))


def home(lab):
    require(lab.is_absolute() and not lab.resolve().is_relative_to(ROOT),'Private location')
    return lab/'夜间_20261229'/'次期报价877'


def run(lab,edition,lane):
    code = signature()
    p = home(lab)
    h = lab/'夜间_20261229'/'同码现货'/f'rows{edition}.json'
    require(digest(h)==read(spot.PUBLIC)['private'],'#873 matched observed universe')
    rows = read(h)
    result = {}
    for d,k,item in anchor.stream(lab,edition,lane,8):
        j = item['j']
        m = np.array(rows[d]['model'])[k*8**j:(k+1)*8**j]
        spot.c._same(np.log(item['F1']/item['P1']),m[:,3],'Original rolling premium')
        require(k==lane and item['F2'].shape==(8**j,8),'Original date and lane')
        result[d] = {name:y.tolist() if isinstance(y,np.ndarray) else y for name,y in item.items()}
    require(tuple(result)==anchor.DAYS and code==signature(),'Complete unchanged lane')
    path = p/f'{edition}{lane}.json'
    save(path,dict(signature=code,lane=lane,ledgers=result))
    print(edition,lane,len(result),sum(r['passed'] for r in result.values()),digest(path),flush=True)


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--lab',type=lambda z:Path(z).resolve(),required=True)
    p.add_argument('--lane',type=int,choices=range(8),required=True)
    p.add_argument('--edition',choices=('A','B'),required=True)
    args = p.parse_args()
    run(args.lab,args.edition,args.lane)
