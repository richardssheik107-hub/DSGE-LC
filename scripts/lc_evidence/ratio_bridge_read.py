"""Reconcile new high-stock paths with the earlier 120-month design, retaining failures."""
import argparse
import gzip
import json
from pathlib import Path

import numpy as np

from . import ratio_bridge as rb
from .record import (VERIFY, check_hashes, digest, fingerprints, finish, private_directory,
                     read, require, write_json)

OUT = VERIFY/'lc_evidence_ratio_bridge_20261225.json'
FILES = [*rb.FILES,rb.lm.OUT,Path(__file__).resolve()]
CENSUS = [1,16,256,4096,512]


def recount(source,group,signature):
    rec = read(source/'audit.json')
    check_hashes(rec,rb.FILES)
    np.testing.assert_array_equal(rec['tape'],rb.tapes(group))
    require(rec['group']==group and rec['plan']==rb.PLAN and rec['fit']==signature and
            rec['nodes']==digest(source/'nodes.jsonl.gz'),'Origin')
    visits = np.zeros((16,120),bool)
    issues = []
    with gzip.open(source/'nodes.jsonl.gz','rt',encoding='utf8') as f:
        def block(tag,t,n,expected):
            rows = []
            for j in range(n):
                line = json.loads(next(f))
                require((line['tag'],line['t'],line['index'])==(tag,t,j),'History order')
                a = line['result']
                peak = max(map(abs,a['raw'].values()))
                require(peak==a['peak'] and peak==abs(a['raw'][a['binding']]),'Original maxima')
                bad = peak>1.e-8 or a['floor']<=0. or a['settlement']>1.e-12
                if tag=='paths':
                    visits[j,t] = bad
                if bad:
                    require(len(line['x'])==27,'Failure state')
                    issues.append(dict(group=group,scope=tag,t=t,index=j,peak=peak,
                                       binding=a['binding'],slack=a['floor'],cash=a['settlement']))
                rows.append(a)
            require(rb.lm.br.stats(rows)==expected,'Stored group')
        if group=='additional':
            for t,n in enumerate(CENSUS):
                block('tree' if t<4 else 'sample',t,n,rec['tree'][str(t)])
        for t in range(3,120):
            block('paths',t,16,rec['dated'][str(t)])
        require(not f.readline(),'Uncounted rows')
    require(rec['first']==[int(a.argmax()) if a.any() else None for a in visits] and
            rec['first60']==int((~visits[:,:60].any(1)).sum()) and
            rec['complete']==int((~visits.any(1)).sum()),'Complete histories')
    return rec,issues


def compare(cases):
    previous = read(rb.lm.OUT)
    opening = cases['additional']['tree']
    trees = [opening[str(t)] for t in range(5)]
    summary = dict(tree_nodes=sum(x['n'] for x in trees),tree_bad=sum(x['bad'] for x in trees),
                   tree_peak=max(x['peak'] for x in trees),by_group={})
    for key in rb.PLAN['groups']:
        c = cases[key]
        require(c['group']==key and c['plan']==rb.PLAN and set(c['dated'])==set(map(str,range(3,120))),'All dates')
        check_hashes(c,rb.FILES)
        np.testing.assert_array_equal(c['tape'],rb.tapes(key))
        q = list(c['dated'].values())
        periods = {}
        for t,u in [(3,19),(19,20),(20,60),(60,120)]:
            d = [c['dated'][str(j)] for j in range(t,u)]
            periods[str(t)] = dict(n=sum(x['n'] for x in d),bad=sum(x['bad'] for x in d),
                                   peak=max(x['peak'] for x in d))
        v = dict(n=sum(x['n'] for x in q),bad=sum(x['bad'] for x in q),slack=min(x['slack'] for x in q),
                 peak=max(x['peak'] for x in q),cash=max(x['cash'] for x in q),periods=periods,
                 trajectories=c['complete'],through60=c['first60'])
        if key!='unseen':
            origin = previous[key]
            require(origin['tape']==c['tape'],'Matched shocks')
            v.update(old=origin['complete'],old_peak=max(x['peak'] for x in origin['dated'].values()),
                     repaired=sum(x is not None and y is None for x,y in zip(origin['first'],c['first'],strict=True)),
                     lost=sum(x is None and y is not None for x,y in zip(origin['first'],c['first'],strict=True)))
        summary['by_group'][key] = v
    return summary


def validate(v):
    check_hashes(v,FILES)
    require(v['plan']==rb.PLAN and set(v['cases'])==set(rb.PLAN['groups']) and
            all(c['fit']==v['fit'] for c in v['cases'].values()),'One rule')
    s = compare(v['cases'])
    require(s==v['summary'] and s['tree_nodes']==sum(CENSUS) and
            all(c['n']==117*16 for c in s['by_group'].values()),'Coverage')
    return v


def run(args):
    private_directory(args.out)
    fit = read(args.src/'fit.json')
    check_hashes(fit,rb.FILES)
    require(fit['plan']==rb.PLAN and fit['rule']==digest(args.src/'bridge.npz'),'Training')
    signature = digest(args.src/'fit.json')
    cases,fail = {},[]
    for key in rb.PLAN['groups']:
        cases[key],bad = recount(Path(str(args.prefix)+key),key,signature)
        fail.extend(bad)
    result = dict(plan=rb.PLAN,sha256_lf=fingerprints(FILES),fit=signature,rule=fit['rule'],
                  origin=fit['lineage'],opening=fit['norm'],terminal=fit['exit'],cases=cases,summary=compare(cases))
    tables = {'failures.csv':fail} if fail else {}
    v = validate(finish(args.out,result,tables))
    print(v['summary'])
    if args.publish:
        write_json(OUT,v)


if __name__=='__main__':
    p = argparse.ArgumentParser()
    for key in ('src','prefix','out'):
        p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--publish',action='store_true')
    run(p.parse_args())
