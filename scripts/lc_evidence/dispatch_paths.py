"""Validate assigned production, settlement and ownership along frozen T6 paths."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from . import dispatch_audit as au, ore_index_paths as oi, stock_adjust_paths as stock
from .record import (close, digest, fingerprints, finish, private_directory, read, require,
                     check_hashes, rows)

rd = au.rd
FILES = list(dict.fromkeys([*au.FILES,*stock.FILES,stock.OUT,*oi.FILES,oi.OUT,
                            Path(__file__).resolve()]))
PLAN = dict(order=6,matched=32,second=8,seed=202612205301,second_seed=202612228001,
            horizon=69,checks=[0,34,68],limit=1.e-8,settlement=1.e-12,
            states='All 16 initial signs and all 16 children per reached decision, '
                   'including the collateral sign. Same policies for current and future choices.',
            designs={name:rd.design(name) for name in rd.CASES})


def tapes():
    yield 'impact',np.arange(16)[:,None]
    for tag,n,seed in [('matched',PLAN['matched'],PLAN['seed']),
                       ('second',PLAN['second'],PLAN['second_seed'])]:
        yield tag,np.random.default_rng(seed).integers(16,size=(n,PLAN['horizon']))


def frozen(name,root,old):
    # The zero-exposure split gives exactly the original adjustment objective
    # for every feasible Q,A. Retain its signed file and recompute disaggregation.
    if name=='split':
        path = old/'库存调整/政策1/order6.npz'
        require(digest(path)==stock.validate(read(stock.OUT))['runs']['inventory1']['policy'],
                'Original T6')
        eng = rd.sa.engine(1.)
        orig = eng.load(path)
        eng.sr = SimpleNamespace(Starts=lambda _:rd.Dispatch(rd.design('split')))
        m = eng.load(path)
        require(np.array_equal(m.prepared,orig.prepared) and m.e==orig.e and m.late==orig.late,
                'Split is not the parent policy')
        a = rd.engine(name).Jets()
        for _ in range(2):
            a.extend()
        trial = a.policy
        for left,right in [(trial.base,m.base),*zip(trial.real,m.real),*zip(trial.hedges,m.hedges)]:
            close(np.max(abs(left-right)),0.,1e-12)
    else:
        path = root/name/'order6.npz'
        m = rd.engine(name).load(path)
    record = read(path.with_suffix('.json'))
    require(record['order']==6 and len(record['history'])==5,'Order')
    return m,path,digest(path)


def passed(v):
    probes = v['direct']
    return ([s['t'] for s in probes]==PLAN['checks'] and
            all(s['branches']==256 and s['absolute']<=PLAN['limit'] for s in probes) and
            all(v['groups'][k]['passed']==x.size for k,x in tapes()))


def validate(v):
    check_hashes(v,FILES)
    require(v['plan']==PLAN and v['name'] in rd.CASES and len(v['policy'])==64,'Plan or policy')
    for tag,tape in tapes():
        item = v['groups'][tag]
        require(item['requested']==tape.size==item['attempted']+item['after_stop'] and
                item['attempted']==item['passed']+item['failed_rows']==item['audited']+item['domain_stops']
                and (not item['failed_rows'])==(not item['failed_paths']),'Rows')
        if item['passed']==tape.size:
            require(item['peak']<=PLAN['limit'] and item['settlement']<=PLAN['settlement'] and
                    item['minimum_slack']>0,'Invalid pass')
    require(v['accepted']==passed(v),'Gate')
    return v


def replay(name,root,old,out):
    m,path,sha = frozen(name,root,old)
    private_directory(out)
    mod = au.replay()
    f = oi.op.au.rat.Frozen(m,False)
    direct,log,tape_rows = [],[],[]
    v = dict(plan=PLAN,name=name,policy=sha,sha256_lf=fingerprints(FILES),
             groups={},direct=direct,anchor=m.anchor_check)
    for tag,tape in tapes():
        group = []
        info = mod.follow(m,f,'anchor' if tag=='matched' else tag,1.,tape,group,direct)
        v['groups'][tag] = info
        for row in group:
            row['tag'] = tag
            row['raw'] = json.dumps(row['raw'],allow_nan=False)
            for key in ['forecast','basis','premium']:
                row.setdefault(key,None)
        log.extend(group)
        tape_rows.extend(dict(tag=tag,path=i,signs=json.dumps(seq.tolist()))
                         for i,seq in enumerate(tape))
        print(name,tag,info['passed'],info['requested'],info['peak'],info['first'],flush=True)
    v['accepted'] = passed(v)
    require(sha==digest(path),'Changed policy')
    return finish(out,validate(v),{'rows.csv':log,'tapes.csv':tape_rows})


def archive(folder):
    rec = validate(read(folder/'audit.json'))
    series,draws = [rows(folder/k,rec['local_sha256'][k]) for k in ('rows.csv','tapes.csv')]
    groups = {}
    for tag,tape in tapes():
        rows0 = [s for s in draws if s['tag']==tag]
        require([int(s['path']) for s in rows0]==list(range(len(tape))) and
                np.array_equal(np.array([json.loads(s['signs']) for s in rows0]),tape),'Draws')
        sample = [s for s in series if s['tag']==tag]
        info = rec['groups'][tag]
        require(len(sample)==info['attempted'] and
                sum(s['valid']=='True' for s in sample)==info['passed'],'History')
        seen = set()
        for row in sample:
            i,t = int(row['path']),int(row['t'])
            require((i,t) not in seen and int(row['sign'])==tape[i,t] and
                    (not t or (i,t-1) in seen),'Date, shock or duplicates')
            seen.add((i,t))
            if row['error']:
                require(row['valid']=='False','Domain failure')
                continue
            peak = max(abs(h) for h in json.loads(row['raw']).values())
            close(peak,float(row['peak']),1.e-15)
            good = (peak<=PLAN['limit'] and float(row['floor'])>0 and
                    float(row['settlement'])<=PLAN['settlement'])
            require(str(good)==row['valid'],'Acceptance from disk')
            for k in [*au.FIELDS,'basis','premium','forecast']:
                row[k] = float(row[k])
            close(row['basis']+row['premium'],row['forecast']-row['spot'],1.e-13)
            row['path'],row['t'] = i,t
        groups[tag] = sample
    require(sum(map(len,groups.values()))==len(series),'Dropped groups')
    return rec,groups


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--name',choices=rd.CASES,required=True)
    for key in ['root','old','out']:
        cli.add_argument('--'+key,type=Path,required=True)
    replay(**vars(cli.parse_args()))
