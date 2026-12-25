"""Apply the same, pre-existing separators to the paired nonlinear histories."""
import argparse
from pathlib import Path

import numpy as np

from . import emp_spread as mc
from .record import (VERIFY,check_hashes,fingerprints,finish,private_directory,read,
                     require,write_json)

pair = mc.e.pair
OUT = VERIFY/'lc_evidence_emp_spread_g6_20261225.json'
FILES = list(dict.fromkeys([*mc.FILES,mc.OUT,pair.OUT,Path(__file__).resolve()]))


def run(folder,out):
    private_directory(out)
    inputs = pair.validate(read(pair.OUT))
    mc.validate(read(mc.OUT))
    details,results,info = [],[],mc.views()
    for k,r in zip(pair.ep.CASES,inputs['paths'],strict=True):
        q,z,_ = pair.check_path(folder,k)
        require(q==r,'Paired history')
        for period,(n,sd,checks) in info.items():
            panel,bad = pair.paths(z,period)
            for ix,w in enumerate(mc.PLAN['inventory']):
                a = panel.copy()
                a[:,:,7] = panel[:,:,7+ix]
                m = mc.moments(a,sd)
                for h in checks:
                    x,j = mc.e.unit(m,h['block'])
                    require(len(x)==64,'All histories')
                    points = x@h['w']
                    meta = dict(period=period,case=k,stock=w,block=h['block'],target=h['target'])
                    cutoff = h['empirical']+mc.PLAN['tol']
                    for i,value in enumerate(points):
                        details.append(dict(meta,path=i%16,start=mc.PLAN['starts'][i//16],
                             bad=int(bad[i]),score=value,market_high=h['empirical'],
                             at_or_below=int(value<=cutoff)))
                    results.append(dict(meta,n=len(points),failed=int(bad.sum()),worst=points.min(),
                                        median=float(np.median(points)),high=points.max(),
                                        at_or_below=int((points<=cutoff).sum())))
    return finish(out,dict(sha256_lf=fingerprints(FILES),summary=results,n=len(details),
                            independent_windows=False),{'scores.csv':details})


def validate(v):
    check_hashes(v,FILES)
    require(v['n']==90*64 and len(v['summary'])==90 and not v['independent_windows'],'Grid')
    for r in v['summary']:
        require(r['n']==64 and 0<=r['failed']<=64 and 0<=r['at_or_below']<=64 and
                r['worst']<=r['median']<=r['high'],'Counts')
    return v


if __name__=='__main__':
    p = argparse.ArgumentParser()
    for k in ('folder','out'):
        p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--publish',action='store_true')
    a = p.parse_args()
    v = validate(run(a.folder,a.out))
    if a.publish:
        write_json(OUT,v)
    else:
        require(v==read(OUT),'Replay')
