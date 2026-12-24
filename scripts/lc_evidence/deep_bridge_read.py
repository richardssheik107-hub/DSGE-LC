"""Matched third/fourth-depth high-stock comparison. Keep all histories including failures."""
import argparse
from pathlib import Path
from types import FunctionType

import numpy as np

from . import deep_bridge as deep, ratio_bridge_read as prev
from .record import (VERIFY, check_hashes, digest, fingerprints, finish, private_directory,
                     read, require, write_json)

OUT = VERIFY/'lc_evidence_deep_bridge_20261225.json'
FILES = [*deep.FILES, prev.OUT, Path(prev.__file__).resolve(), Path(__file__).resolve()]
GROUPS = deep.PLAN['groups']
# Same raw-row parser, with the new signed plan, tapes and implementation.
recount = FunctionType(prev.recount.__code__, dict(vars(prev), rb=deep))
INTERVALS = [(3,7),(7,8),(8,17),(17,20),(20,60),(60,120)]


def fold(a,b,days):
    rows = [days[str(t)] for t in range(a,b)]
    require(all(d['n']==16 for d in rows),'Missing histories')
    return dict(n=sum(d['n'] for d in rows),bad=sum(d['bad'] for d in rows),
                peak=max(d['peak'] for d in rows),bonds=max(d['bonds'] for d in rows),
                min_slack=min(d['slack'] for d in rows),cash=max(d['cash'] for d in rows))


def compare(cases,before):
    require(set(cases)==set(GROUPS) and len(GROUPS)==6,'Fixed groups')
    require(cases['additional']['tree']==before['cases']['additional']['tree'],'Same opening')
    summary = {}
    for key in GROUPS:
        c = cases[key]
        check_hashes(c,deep.FILES)
        np.testing.assert_array_equal(c['tape'],deep.tapes(key))
        require(c['group']==key and c['plan']==deep.PLAN and
                list(c['dated'])==list(map(str,range(3,120))),'Rule and dates')
        v = fold(3,120,c['dated'])
        v.update(trajectories=c['complete'],through60=c['first60'],
                 intervals={f'{a}:{b}':fold(a,b,c['dated']) for a,b in INTERVALS})
        if key in before['cases']:
            old = before['cases'][key]
            require(c['tape']==old['tape'] and
                    all(c['dated'][str(t)]==old['dated'][str(t)] for t in range(3,7)),
                    'Initial decisions and all children through month 7')
            changes = list(zip(old['first'],c['first'],strict=True))
            v.update(previous=old['complete'],repaired=sum(i is not None and j is None for i,j in changes),
                     lost=sum(i is None and j is not None for i,j in changes))
        summary[key] = v
    return summary


def validate(v):
    check_hashes(v,FILES)
    before = prev.validate(read(prev.OUT))
    require(v['plan']==deep.PLAN and v['parent']==before['fit'] and v['rule']==before['rule']
            and v['opening']==before['opening'] and v['origin']==before['origin']
            and all(c['fit']==v['fit'] for c in v['cases'].values()),'One frozen source')
    require(compare(v['cases'],before)==v['summary'],'Cohort statistics')
    return v


def run(a):
    private_directory(a.out)
    before = prev.validate(read(prev.OUT))
    fit = read(a.src/'fit.json')
    check_hashes(fit,deep.FILES)
    require(fit['plan']==deep.PLAN and fit['source']==digest(a.parent/'fit.json')
            and fit['archive']==digest(a.parent/'bridge.npz'),'Frozen predictor bank')
    signature = digest(a.src/'fit.json')
    cases,fail = {},[]
    for key in GROUPS:
        cases[key],bad = recount(Path(str(a.prefix)+key),key,signature)
        fail.extend(bad)
    result = dict(plan=deep.PLAN,sha256_lf=fingerprints(FILES),fit=signature,
                  parent=fit['source'],rule=fit['archive'],opening=fit['opening'],
                  origin=fit['lineage'],cases=cases,summary=compare(cases,before))
    validate(result)
    finish(a.out,result,{'failures.csv':fail} if fail else {})
    for k,v in result['summary'].items():
        print(k,v['trajectories'],v['bad'],v['peak'],v['min_slack'],v['cash'])
    if a.publish:
        write_json(OUT,result)


if __name__=='__main__':
    p = argparse.ArgumentParser()
    for key in ('src','parent','prefix','out'):
        p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--publish',action='store_true')
    run(p.parse_args())
