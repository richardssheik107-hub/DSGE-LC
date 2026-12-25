"""Check identical innovations, asset clearing and observed joint moments under position scenarios."""
import argparse
from pathlib import Path

import numpy as np
from . import live_limit_check as direct, live_scale_score as score
from .record import (VERIFY, fingerprints, check_hashes, require, read, private_directory,
                     finish, write_json)

limits = direct.src
OUT = VERIFY/limits.DOC.name
FILES = list(dict.fromkeys([*direct.FILES,*score.FILES,score.OUT,Path(__file__).resolve()]))


def impulse(z,n):
    x = z['W']
    responses = []
    for _ in range(n):
        responses.append(z['M']@x)
        x = z['T']@x
    return np.stack(responses)


def measure(z,r,target,draws):
    paths = score.E.simulate(z,r['index'],draws)
    require(len(paths)==score.N and np.isfinite(paths).all(),'Complete paired histories')
    down = r['settings'][1]!='none'
    metrics = {}
    for h in score.WINDOW:
        data,keys = score.dated_paths(paths,1,down,h)
        require(np.isfinite(data).all(),'Finite observed statistics')
        metrics[str(h)] = dict(zip(keys,np.median(data,axis=0).tolist(),strict=True))
    return paths,metrics,score.moments(z,target,1,down),impulse(z,draws.shape[1])


def evaluate(study,local,parts,folder,dest):
    dest = private_directory(dest)
    prev = score.verify(read(score.OUT))
    audit = direct.verify(folder)
    require(audit['verified'],'Prior independent portfolio audit')
    target = limits.base.cone.survey(score.ST.split.load(study)[10],'spot','close')
    draws = score.tape()
    parents,all_cases,lines = [],[],[]
    for i in limits.P['ids']:
        r,z = limits.base.load(local/str(i%parts),i)
        require(r['artifact']==prev['cases'][i]['artifact'],'Original parent')
        p,m,d,g = measure(z,r,target,draws)
        np.testing.assert_allclose([d[k] for k in d],[prev['cases'][i]['main']['gaps'][k] for k in d],
                                   rtol=0,atol=1e-11)
        parents.append(dict(case=i,artifact=r['artifact'],medians=m,distance=d))
        for case in [c for c in limits.CASES if c[0]==i]:
            row,y = limits.load(folder,case)
            for key in ['W','signs']:
                np.testing.assert_array_equal(y[key],z[key])
            a,b,c,f = measure(y,r,target,draws)
            gross = max(abs(z['h']))*row['ratio']/row['limit']
            joint = 'core' if 'core' in d else 'shared'
            result = dict(scale=row['scale'],prior=float(gross),effect=row['price_shift'],
                     gap=c[joint],before=d[joint],distance_change=max(abs(c[k]-d[k]) for k in d),
                     impulse=float(abs(g-f).max()),histories=float(abs(a-p).max()),
                     statistics=max(abs(b[h][k]-m[h][k]) for h in m for k in m[h]),
                     direction=int(np.sign(b['17']['p_q'])),active=bool(any(row['face'])))
            all_cases.append(dict(case=list(case),artifact=row['artifact'],face=row['face'],
                                  medians=b,distance=c,**result))
            lines.append(dict(id=i,family=case[1],stat=case[2],**result))
            print(case,lines[-1]['histories'],lines[-1]['before'],lines[-1]['gap'],flush=True)
    audit.pop('cases')
    data = dict(sha256_lf=fingerprints(FILES),design=limits.P,draws=score.N,measures=score.WINDOW,
                parents=parents,cases=all_cases,independent=audit,estimated=False)
    return finish(dest,data,{'scenarios.csv':lines})


def validate(r):
    check_hashes(r,FILES)
    require(r['design']==limits.P and r['draws']==score.N and not r['estimated']
            and r['measures']==score.WINDOW,'Scope')
    require([tuple(q['case']) for q in r['cases']]==limits.CASES and r['independent']['verified']
            and r['independent']['passed']==len(limits.CASES),'Full set')
    for a in r['cases']:
        require(a['active']==any(a['face']) and abs(a['scale']-min(a['prior'],
            limits.sizes()[tuple(a['case'][1:])]))<1.e-7,'Position scale')
    return r


if __name__=='__main__':
    p = argparse.ArgumentParser()
    for name in ['study','local','folder','dest']:
        p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--parts',type=int,required=True)
    p.add_argument('--public',action='store_true')
    args = vars(p.parse_args())
    public = args.pop('public')
    outcome = validate(evaluate(**args))
    if public:
        write_json(OUT,outcome)
