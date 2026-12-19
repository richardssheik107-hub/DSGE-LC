"""Validate the independent C projection without modifying the B result."""
import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from . import stress_recheck as suite, region_audit as audit
from .record import VERIFY, check_hashes, digest, fingerprints, finish, private_directory, read, require, write_json

PLAN = suite.PLAN
FILES = list(dict.fromkeys([*suite.FILES,*audit.FILES,Path(__file__).resolve()]))
rp = suite.st.rp
OUT = VERIFY/'lc_evidence_stress_recheck_20261220.json'
EXPECTED = {'stress':32,'iid':128,'switch':64}


def boundaries(folder,ledger,design):
    data = []
    require(set(ledger['trees'])=={f'tree{j}.json' for j in range(7)},'Initial grid')
    for i in range(7):
        key = f'tree{i}.json'
        require(digest(folder/key)==ledger['trees'][key],'Bridge digest')
        v = read(folder/key)
        require(v['rule']==design['rules'][i] and v['arm']==i and
                [len(layer) for layer in v['nodes']]==[1,16,256,4096],'Branch coverage')
        levels = []
        for t,layer in enumerate(v['nodes']):
            rows = list(layer.values())
            rejected = [z for z in rows if not z['passed']]
            require(len(rejected)==v['bad'][t],'Rejection count')
            reasons = Counter(reason for z in rejected for reason in z['reasons'])
            levels.append(dict(h=t,n=len(rows),failed=len(rejected),reasons=dict(reasons),
                               peak=max(z.get('peak',-1) for z in rows),
                               settlement=max(z['settlement'] for z in rows)))
        data.append(dict(arm=i,opening=v['rule']['ratio'],layers=levels,
                         passed=bool(v['probe'] and v['probe']['passed'] and not sum(v['bad']))))
    return data


def blocks(m,folder,ledger,design,suite=suite):
    groups,details = {},[]
    sig = digest(Path(suite.__file__))
    for mode,arm,k,pair,g,tape in suite.tasks():
        name = f'{mode}{arm:02d}_0'
        tag = f'{name}_{k:04d}'
        p = folder/tag
        st = read(p/'audit.json')
        require(st==ledger['parts'][tag] and st['spec']==dict(tag=tag,kind=name,group=k,seed=g,
                weights=design['weights'],code=sig) and st['history']==digest(p/'history.npz') and
                st['bad']==digest(p/'failures.json'),'Trace identity')
        with np.load(p/'history.npz',allow_pickle=False) as z:
            a = z['data']
            require(np.array_equal(z['seq'],tape) and tuple(z['fields'])==rp.FIELDS and
                    z['archive'].size==0 and len(z['worst'])==len(a),'Tape')
        failures = read(p/'failures.json')
        v = rp.describe(a)
        require(v==st['stats'] and v['failed']==len(failures) and v['n']==tape.size and v['domain']==0,
                'Missing visits or invalid domain, see archived failures')
        prefix = design['cases'][f'{arm}_{pair}']
        data = audit.table(a)
        for j,loss in zip(np.flatnonzero(data['accepted']==0),failures,strict=True):
            seq,h = divmod(int(j),66)
            require(loss['sequence']==tape[seq,:h+1].tolist() and loss['prefix']==prefix and
                    loss['h']==h and loss['index']==seq and len(loss['errors'])==431,'Failure record')
        link = audit.timeline(m,a,tape,prefix['state'])
        accounting,parity = audit.checks(m,a)
        row = groups.setdefault((mode,arm),dict(mode=mode,arm=arm,n=0,failed=0,rejected=0,paths=0,peak=-1.,
            settlement=0.,lag=0.,accounting=0.,parity=0.,min_slack=1.e9,checks=0,first=None))
        for name in ('n','failed','checks','rejected'):
            row[name] += v[name]
        row['paths'] += len(tape)
        row['settlement'] = max(v['settlement'],row['settlement'])
        row['min_slack'] = min(row['min_slack'],min(v['slack'].values()))
        for key,value in [('lag',link),('accounting',accounting),('parity',parity)]:
            row[key] = max(row[key],value)
        if v['first'] is not None:
            row['first'] = min(row['first'] or 99,3+v['first'])
        if v['peak']>row['peak']:
            row.update(peak=v['peak'],tag=tag,at=int(np.argmax(data['raw_max'])))
        details.append(dict(tag=tag,pair=pair,peak=v['peak'],failed=v['failed'],paths=len(tape),n=v['n'],
                            settlement=v['settlement'],accounting=accounting,lag=link,parity=parity))
    require(set(v['tag'] for v in details)==set(ledger['parts']) and len(details)==sum(1 for _ in suite.tasks()),'Tasks')
    for z in groups.values():
        with np.load(folder/z['tag']/'history.npz') as f:
            z['probe'] = audit.scalar(m,f['data'],z['at'],z['tag'],'C69')
    return list(groups.values()),details


def validate(v,expected=EXPECTED,files=FILES):
    check_hashes(v,files)
    fit = v['fit']
    require(fit['training']==19000 and [z['step'] for z in fit['steps']]==list(range(1,5))
            and v['weights']!=v['original'] and v['original']==suite.path.run.PLAN['weights'],'Training')
    grouped = {(z['mode'],z['arm']):z for z in v['groups']}
    require(len(grouped)==21 and sum(z['failed'] for z in v['groups'])==v['bad'] and
            sum(z['n'] for z in v['groups'])==v['n']==7*66*sum(expected.values()),'Visit counts')
    require(len(v['bridges'])==7,'Starting states')
    for i,row in enumerate(v['bridges']):
        require(row['arm']==i and row['opening']==PLAN['arms'][i] and
                [w['n'] for w in row['layers']]==[1,16,256,4096],'Bridge')
        if row['passed']:
            require(all(w['failed']==0 and w['peak']<=PLAN['raw'] and
                        w['settlement']<=PLAN['settlement'] for w in row['layers']),'Bridge gate')
        for mode,n in expected.items():
            group = grouped[mode,i]
            require(group['paths']==n and group['n']==n*66 and group['lag']<1.e-12 and
                    group['accounting']<1.e-12,'Trace')
            if not group['failed']:
                require(group['peak']<=PLAN['raw'] and group['settlement']<=PLAN['settlement'] and
                        group['probe']['passed'] and group['min_slack']>0 and
                        group['parity']<=PLAN['raw'],'Original tolerance')
    require(v['passed']==(all(t['passed'] for t in v['bridges']) and v['bad']==0),'Joint gate')
    return v


def report(base,lab,folder,out):
    sig = fingerprints(FILES)
    m,meta = suite.trainer.load(base,lab)
    design = read(folder/'design.json')
    idx = read(folder/'index.json')
    check_hashes(design,suite.FILES)
    inputs = read(lab/'扩展配点/index.json')
    check_hashes(inputs,suite.trainer.grid.FILES)
    require(meta['derivatives'][1]==digest(lab/'扩展配点/index.json') and
            design['weights']==meta['weights'] and design['plan']==PLAN and
            idx['design']==digest(folder/'design.json') and
            design['freeze']==digest(lab/'扩展训练/freeze.json'),'Grid, freeze, replay')
    rules,prefixes = suite.path.design(m,lab/'三期复核')
    require(design['rules']==rules and design['cases']==prefixes,'Bridge decisions')
    trees = boundaries(folder,idx,design)
    summaries,rows = blocks(m,folder,idx,design)
    body = validate(dict(sha256_lf=sig,weights=meta['weights'],original=inputs['inputs']['policy'],
          freeze=design['freeze'],archive=digest(folder/'index.json'),n=idx['n'],bad=idx['failed'],
          fit={k:meta[k] for k in ('steps','training','probe','workers','derivatives')},
          bridges=trees,groups=summaries,passed=all(z['passed'] for z in trees) and idx['failed']==0))
    return finish(private_directory(out),body,{'blocks.csv':rows})


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ('base','lab','folder','out'):
        cli.add_argument('--'+name,type=Path)
    cli.add_argument('--publish',action='store_true')
    args = vars(cli.parse_args())
    publish = args.pop('publish')
    if any(args.values()):
        require(all(args.values()),'Complete replay arguments')
        result = report(**args)
        if publish:
            write_json(OUT,result)
    else:
        require(not publish,'Full run required')
        result = validate(read(OUT))
    print(result['passed'],result['n'],result['bad'],max(z['peak'] for z in result['groups']))
