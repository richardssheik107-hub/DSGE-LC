"""Matched test after changing the projection basis, including the two new cohorts."""
import argparse
from pathlib import Path
from types import FunctionType

from . import uniform_bridge as ub, opening_link_read as linked
from .record import (VERIFY,check_hashes,digest,fingerprints,finish,private_directory,read,
                     require,write_json)

OUT = VERIFY/'lc_evidence_uniform_bridge_20261225.json'
FILES = list(dict.fromkeys([*ub.FILES,*linked.FILES,linked.OUT,Path(__file__).resolve()]))
GROUPS = ub.PLAN['groups']
recount = FunctionType(linked.recount.__code__,dict(linked.recount.__globals__,rb=ub))


def summary(cases,prior):
    require(set(cases)==set(GROUPS) and len(cases)==12,'Full paired design')
    a = {}
    for key in GROUPS:
        c = cases[key]
        check_hashes(c,ub.FILES)
        require(c['plan']==ub.PLAN and c['group']==key and c['tape']==ub.tapes(key).tolist()
                and list(c['dated'])==list(map(str,range(3,120))),'Frozen history')
        v = linked.prev.before.fold(3,120,c['dated'])
        v.update(trajectories=c['complete'],through60=c['first60'],
                 intervals={f'{lo}:{hi}':linked.prev.before.fold(lo,hi,c['dated'])
                            for lo,hi in linked.prev.before.INTERVALS})
        if key in prior['cases']:
            old = prior['cases'][key]
            require(c['tape']==old['tape'],'Paired shocks')
            pairs = list(zip(old['first'],c['first'],strict=True))
            v.update(previous=old['complete'],repaired=sum(i is not None and j is None for i,j in pairs),
                     lost=sum(i is None and j is not None for i,j in pairs))
        a[key] = v
    return a


def validate(v):
    check_hashes(v,FILES)
    old = linked.validate(read(linked.OUT))
    matched = read(linked.prev.OUT)
    require(v['plan']==ub.PLAN and v['parent']==matched['parent'] and v['previous']==old['fit']
            and v['origin']==old['origin'] and all(a['fit']==v['fit'] for a in v['cases'].values()),
            'One rule and matched exit')
    require(max(v['opening']['raw'])<1.e-11 and max(v['opening']['scaled'])<3.e-9,'Opening residual')
    tree = v['cases']['additional']['tree']
    require([tree[str(t)]['n'] for t in range(5)]==linked.prev.prev.CENSUS and
            v['summary']==summary(v['cases'],old),'Full coverage')
    require(list(v['log'])==list(map(str,range(19,2,-1))) and all(
            0<d['rank']<=d['width']<ub.PLAN['train'] and len(d['hash'])==64
            for d in v['log'].values()),'Prediction files')
    return v


def run(src,prefix,out):
    private_directory(out)
    v = read(src/'fit.json')
    check_hashes(v,ub.FILES)
    require(v['plan']==ub.PLAN and v['archive']==digest(src/'layers.npy') and
            v['design']==digest(src/'plan.json') and
            all(r['hash']==digest(src/f'rule{t}.npz') for t,r in v['log'].items()),'Fit files')
    cases,fail = {},[]
    signature = digest(src/'fit.json')
    for k in GROUPS:
        cases[k],issue = recount(Path(str(prefix)+k),k,signature)
        fail.extend(issue)
    old = linked.validate(read(linked.OUT))
    result = validate(dict(plan=ub.PLAN,sha256_lf=fingerprints(FILES),fit=signature,
                          parent=v['source'],origin=v['lineage'],opening=v['opening'],rule=v['archive'],
                          previous=old['fit'],cases=cases,log=v['log'],summary=summary(cases,old)))
    return finish(out,result,{'failures.csv':fail} if fail else {})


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
