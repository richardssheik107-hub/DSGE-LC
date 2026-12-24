"""Pair the first projection handoff with its baseline and count all new tests."""
import argparse
from pathlib import Path
from types import FunctionType

from . import opening_link as link, refit_bridge_read as prev
from .record import (VERIFY,check_hashes,digest,fingerprints,finish,private_directory,read,
                     require,write_json)

OUT = VERIFY/'lc_evidence_opening_link_20261225.json'
FILES = list(dict.fromkeys([*link.FILES,*prev.FILES,prev.OUT,Path(__file__).resolve()]))
GROUPS = link.PLAN['groups']
recount = FunctionType(prev.recount.__code__,dict(prev.recount.__globals__,rb=link))


def summary(cases,old):
    require(set(cases)==set(GROUPS) and len(cases)==10,'All registered groups')
    results = {}
    for k in GROUPS:
        c = cases[k]
        check_hashes(c,link.FILES)
        require(c['group']==k and c['plan']==link.PLAN and c['tape']==link.tapes(k).tolist()
                and list(c['dated'])==list(map(str,range(3,120))),'Full innovation histories')
        v = prev.before.fold(3,120,c['dated'])
        v.update(trajectories=c['complete'],through60=c['first60'],
                 intervals={f'{a}:{b}':prev.before.fold(a,b,c['dated']) for a,b in prev.before.INTERVALS})
        if k in old['cases']:
            prior = old['cases'][k]
            require(prior['tape']==c['tape'],'Paired')
            changes = list(zip(prior['first'],c['first'],strict=True))
            v.update(previous=prior['complete'],repaired=sum(i is not None and j is None for i,j in changes),
                     lost=sum(i is None and j is not None for i,j in changes))
        results[k] = v
    return results


def validate(v):
    check_hashes(v,FILES)
    old = prev.validate(read(prev.OUT))
    require(v['plan']==link.PLAN and v['parent']==old['fit'] and v['origin']==old['origin']
            and all(c['fit']==v['fit'] for c in v['cases'].values()),'Frozen source')
    require(max(v['opening']['raw'])<1.e-11 and max(v['opening']['scaled'])<3.e-9,'Opening solve')
    tree = v['cases']['additional']['tree']
    require([tree[str(t)]['n'] for t in range(5)]==prev.prev.CENSUS and
            v['summary']==summary(v['cases'],old),'Full census and paths')
    return v


def run(src,prefix,out):
    private_directory(out)
    v = read(src/'fit.json')
    check_hashes(v,link.FILES)
    require(v['plan']==link.PLAN and v['archive']==digest(src/'layers.npy'),'New layers')
    cases,fail = {},[]
    signature = digest(src/'fit.json')
    for k in GROUPS:
        cases[k],issue = recount(Path(str(prefix)+k),k,signature)
        fail.extend(issue)
    outrec = validate(dict(plan=link.PLAN,sha256_lf=fingerprints(FILES),fit=signature,
                          parent=v['source'],origin=v['lineage'],opening=v['opening'],rule=v['archive'],
                          cases=cases,probe=v['probe'],summary=summary(cases,read(prev.OUT))))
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
