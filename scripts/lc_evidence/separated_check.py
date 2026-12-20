"""Re-evaluate separated T6 choices on all pre-existing fresh histories.

No pooling of cases at different orders. The public outputs keep a failure
ledger even if one row prevents a full-sample statistic from being shown.
"""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from . import separated_policy as sep, common_operations as core, operating_crosscheck as direct
from .record import (VERIFY,check_hashes,digest,fingerprints,finish,private_directory,
                     read,require,rows,write_json)

fac,market = sep.factorial,sep.factorial.market
FILES = list(dict.fromkeys([*sep.FILES,*core.FILES,*direct.FILES,Path(__file__).resolve()]))
OUT = VERIFY/'lc_evidence_separated_check_20261220.json'
PLAN = dict(cases=sep.CASES,seed=core.PLAN['seed'],order=6,paths=32,periods=69,impact=16,
            limit=core.PLAN['limit'],settlement=core.PLAN['settle'],windows=market.PLAN['windows'],
            note='Separated T6 policies. Same tapes as fresh in 56. T6 is not R7. '
                 'No accepted pooled statistics on failure.')


def tangent(m,name,reference):
    current = direct.derivatives(m,69)
    worst = 0.
    for w,u in PLAN['windows'].items():
        x = fac.stats(current,fac.make(name),u)
        old = reference['stats'][w]
        worst = max(worst,max(abs(v-old[k]) for k,v in x.items()))
    require(worst<1.e-8,'Different linear policy')
    return worst


def one(e,name,out):
    private_directory(out)
    file = e/('单独'+name)/'order6.npz'
    summary = fac.validate(read(fac.OUT))['designs'][name]
    m = sep.engine(name).load(file)
    require(len(m.real)==6 and len(m.hedges)==5,'Order')
    link = tangent(m,name,summary)
    policy = core.op.au.rat.Frozen(m,False)
    mod = core.op.replay()
    data = []
    a = mod.follow(m,policy,'impact',1.,np.arange(16)[:,None],data,[])
    tape = core.draw()
    b = mod.follow(m,policy,'fresh',1.,tape,data,[])
    for r in data:
        r['raw'] = json.dumps(r['raw'],allow_nan=False)
    reasons = Counter((r['error'] or r['binding']) for r in data if not r['valid'])
    status = dict(name=name,plan=PLAN,sha256_lf=fingerprints(FILES),policy=digest(file),
                  link=float(link),impact=a,fresh=b,failed_by=dict(reasons))
    return finish(out,status,{'observations.csv':data,'tapes.csv':[
        dict(path=i,signs=json.dumps(s.tolist())) for i,s in enumerate(tape)]})


def validate(v):
    check_hashes(v,FILES)
    require(v['plan']==PLAN and list(v['cases'])==PLAN['cases'],'Scope')
    for k,x in v['cases'].items():
        require(x['name']==k and x['link']<1.e-8 and x['impact']['requested']==16 and
                x['fresh']['requested']==2208,'Exposure')
        failed = 0
        for z in [x['impact'],x['fresh']]:
            require(z['requested']==z['attempted']+z['after_stop'] and
                    z['passed']+z['failed_rows']==z['attempted'],'Path accounting')
            failed += z['failed_rows']
            if z['requested']==z['passed']:
                require(z['peak']<=PLAN['limit'] and z['minimum_slack']>0 and
                        z['settlement']<=PLAN['settlement'],'Gate')
        require(sum(x['failed_by'].values())==failed and ('windows' in x)==(failed==0),
                'No filtering')
        if not failed:
            for w in PLAN['windows']:
                market.identities(x['windows'][w]['pooled'],True)
    return v


def merge(e,out):
    private_directory(out)
    tape = core.draw()
    targets = market.targets()
    result,failed = {},[]
    for name in PLAN['cases']:
        folder = e/('单独核验'+name)
        v = read(folder/'audit.json')
        check_hashes(v,FILES)
        require(v['plan']==PLAN and v['name']==name and
                v['policy']==digest(e/('单独'+name)/'order6.npz'),'Version')
        t = rows(folder/'tapes.csv',v['local_sha256']['tapes.csv'])
        require(np.array_equal(np.array([json.loads(r['signs']) for r in t]),tape),'Tapes')
        obs = rows(folder/'observations.csv',v['local_sha256']['observations.csv'])
        require(len(obs)==v['impact']['attempted']+v['fresh']['attempted'],'Counts')
        stat = {k:v[k] for k in ['name','link','policy','fresh','impact','failed_by']}
        stat['archive'] = digest(folder/'audit.json')
        misses = [r for r in obs if r['valid']!='True']
        require(len(misses)==sum(v['failed_by'].values()),'Failure ledger')
        if misses:
            failed.extend(dict(name=name,**r) for r in misses)
        else:
            data = market.panel(obs,tape,True)
            stat['windows'] = {w:market.window(data,*ab,targets[w])[0]
                               for w,ab in PLAN['windows'].items()}
        result[name] = stat
    v = validate(dict(plan=PLAN,sha256_lf=fingerprints(FILES),cases=result))
    return finish(out,v,{'failures.csv':failed} if failed else {})


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    for k in ['e','out']:
        cli.add_argument('--'+k,type=Path,required=True)
    cli.add_argument('--name',choices=PLAN['cases'])
    cli.add_argument('--publish',action='store_true')
    args = cli.parse_args()
    if args.name:
        require(not args.publish,'No partial publication')
        one(args.e,args.name,args.out)
    else:
        result = merge(args.e,args.out)
        if args.publish:
            write_json(OUT,result)
