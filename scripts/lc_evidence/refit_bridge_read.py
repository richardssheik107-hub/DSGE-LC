"""Check all dates and provenance of the reprojected high-stock policy. No policy fitting."""
import argparse
from pathlib import Path
from types import FunctionType

import numpy as np

from . import refit_bridge as rf, deep_bridge_read as before
from .record import (VERIFY,check_hashes,digest,fingerprints,finish,private_directory,read,require,write_json)

OUT = VERIFY/'lc_evidence_refit_bridge_20261225.json'
FILES = list(dict.fromkeys([*rf.FILES,*before.FILES,before.OUT,Path(__file__).resolve()]))
prev = before.prev
recount = FunctionType(prev.recount.__code__,dict(vars(prev),rb=rf))
GROUPS = rf.PLAN['groups']


def summary(cases,original):
    require(set(cases)==set(GROUPS) and len(cases)==8,'Full experiment')
    result = {}
    for key in GROUPS:
        c = cases[key]
        check_hashes(c,rf.FILES)
        np.testing.assert_array_equal(c['tape'],rf.tapes(key))
        require(c['group']==key and c['plan']==rf.PLAN and
                list(c['dated'])==list(map(str,range(3,120))),'Dated decisions')
        v = before.fold(3,120,c['dated'])
        v.update(trajectories=c['complete'],through60=c['first60'],
                 intervals={f'{a}:{b}':before.fold(a,b,c['dated']) for a,b in before.INTERVALS})
        if key in original['cases']:
            old = original['cases'][key]
            require(old['tape']==c['tape'],'Matched histories')
            changes = list(zip(old['first'],c['first'],strict=True))
            v.update(previous=old['complete'],repaired=sum(i is not None and j is None for i,j in changes),
                     lost=sum(i is None and j is not None for i,j in changes))
        result[key] = v
    return result


def validate(v):
    check_hashes(v,FILES)
    earlier = before.validate(read(before.OUT))
    require(v['plan']==rf.PLAN and v['parent']==earlier['parent'] and v['origin']==earlier['origin']
            and all(c['fit']==v['fit'] for c in v['cases'].values()),'Same terminal and one rule')
    require(max(v['opening']['raw'])<1.e-11 and max(v['opening']['scaled'])<3.e-9,'Opening solve')
    tree = v['cases']['additional']['tree']
    require([tree[str(t)]['n'] for t in range(5)]==prev.CENSUS and
            v['summary']==summary(v['cases'],earlier),'Full census and path reports')
    require(list(v['log'])==list(map(str,range(19,2,-1))) and all(
            0<d['rank']<=d['width']<rf.PLAN['train'] and len(d['hash'])==64
            for d in v['log'].values()),'Dated predictions')
    return v


def run(src,prefix,out):
    private_directory(out)
    v = read(src/'fit.json')
    check_hashes(v,rf.FILES)
    require(v['plan']==rf.PLAN and v['archive']==digest(src/'layers.npy') and
            v['design']==digest(src/'plan.json') and
            all(r['hash']==digest(src/f'rule{j}.npz') for j,r in v['log'].items()),'Original fit')
    cases,fail = {},[]
    signature = digest(src/'fit.json')
    for k in GROUPS:
        cases[k],issue = recount(Path(str(prefix)+k),k,signature)
        fail.extend(issue)
    outrec = validate(dict(plan=rf.PLAN,sha256_lf=fingerprints(FILES),fit=signature,
                          parent=v['source'],origin=v['lineage'],opening=v['opening'],rule=v['archive'],
                          cases=cases,log=v['log'],summary=summary(cases,read(before.OUT))))
    return finish(out,outrec,{'failures.csv':fail} if fail else {})


if __name__=='__main__':
    p = argparse.ArgumentParser()
    for k in ('src','prefix','out'):
        p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--publish',action='store_true')
    a = p.parse_args()
    v = run(a.src,a.prefix,a.out)
    for k,c in v['summary'].items():
        print(k,c['trajectories'],c['bad'],c['peak'],c['min_slack'],c['cash'])
    if a.publish:
        write_json(OUT,v)
