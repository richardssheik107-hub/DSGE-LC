"""Pathwise validation and reaction of prices and production to a single endowment."""
import argparse
from pathlib import Path

import numpy as np

from . import carry_suffix as path, carry_summary as cs, release_audit as ra
from .record import (VERIFY, check_hashes, digest, fingerprints, finish, private_directory, read,
                     require, write_json)

PLAN = path.PLAN
FILES = list(dict.fromkeys([*path.FILES, *cs.FILES, cs.OUT, *ra.FILES, Path(__file__).resolve()]))
OUT = VERIFY/'lc_evidence_carry_suffix_20261220.json'
au, rp = ra.au, ra.rp


def score(m, folder, idx):
    aggregate, histories, blocks = {}, {}, []
    code = digest(Path(path.__file__))
    for mode, arm, g, pair, group, tape in path.jobs(idx['rules']):
        prefix = idx['cases'][f'{arm}_{pair}']
        tag, a, st = ra.block(folder,idx['parts'],mode,arm,g,group,tape,code,prefix)
        z = au.table(a)
        row = aggregate.setdefault((mode,arm),dict(mode=mode,arm=arm,n=0,failed=0,first=None,peak=-1.,
                                   checks=0,settlement=0.,lag=0.,accounting=0.,parity=0.,inventory_gap=1.e9))
        gap, err = au.checks(m,a)
        link = au.timeline(m,a,tape,prefix['state'])
        row['accounting'] = max(row['accounting'],gap)
        row['lag'] = max(row['lag'], link)
        row['parity'] = max(row['parity'], err)
        row['settlement'] = max(row['settlement'], st['settlement'])
        row['inventory_gap'] = min(row['inventory_gap'], st['slack']['inventory_gap'])
        if st['peak'] > row['peak']:
            row.update(peak=st['peak'], tag=tag, at=int(np.argmax(z['raw_max'])))
        if st['first'] is not None:
            row['first'] = min(3+st['first'],row['first'] or 1000)
        for name in ('n','failed','checks'):
            row[name] += st[name]
        blocks.append(dict(tag=tag, pair=pair, first=st['first'], n=st['n'], peak=st['peak'],
                           failed=st['failed'], lag=link, accounting=gap, premium=err))
        if (mode,arm) not in histories:
            n = PLAN['n'] if mode=='strata' else 2
            histories[mode,arm] = {k:np.full((n,256 if mode=='strata' else 16,PLAN['H']+1),np.nan)
                                   for k in path.KEYS}
        cut = slice(group*PLAN['chunk'], (group+1)*PLAN['chunk'])
        for k, hist in histories[mode,arm].items():
            view = hist[cut,pair] if mode=='strata' else hist[:,g]
            require(np.isnan(view).all(), 'Duplicate trajectory')
            view[:,:3] = prefix['levels'][k]
            view[:,3:] = z[k].reshape(tape.shape)
    require(len(blocks)==len(idx['parts']) and {r['tag'] for r in blocks}==set(idx['parts']), 'Archive count')
    for key, row in aggregate.items():
        require(all(np.isfinite(v).all() for v in histories[key].values()), 'Unfilled month')
        with np.load(folder/row['tag']/'history.npz', allow_pickle=False) as h:
            row['scalar'] = au.scalar(m,h['data'],row['at'],row['tag'],'extreme')
    return aggregate, histories, blocks


def panel_mean(x):
    """One independent replicate is the exact weighted average over all 256 sign pairs."""
    require(x.ndim==3 and x.shape[1]==256 and x.shape[0]>=2, 'Balanced strata')
    replicate = np.mean(x,axis=1)
    return replicate.mean(axis=0), replicate.std(axis=0,ddof=1)/np.sqrt(len(replicate))


def flatten(histories, n):
    return {k:v[:n].reshape(-1,v.shape[-1]) for k,v in histories.items()}


def compare(rules, aggregate, series):
    main, response, windows, stress, influence = [], [], [], [], []
    control = rules[0]
    require(control['ratio']==0, 'Reference position')
    for r in rules:
        arm = r['arm']
        base = dict(arm=arm,ratio=r['ratio'])
        valid = control['eligible'] and r['eligible']
        ok = {mode:valid and all(aggregate[mode,k]['failed']==0 for k in (0,arm))
              for mode in ('strata','stress')}
        v = dict(**base, eligible=r['eligible'], random=ok['strata'], stress=ok['stress'])
        if ok['stress']:
            for name in ('P','Q','I'):
                diff = series['stress',arm][name]-series['stress',0][name]
                for h in PLAN['report']:
                    x = diff[:,:,h]
                    stress.append(dict(**base, h=h, variable=name, low=np.min(x), high=np.max(x),
                                       negative=int((x<0).sum()), positive=int((x>0).sum())))
        if ok['strata']:
            ctrl, target = [series['strata',k] for k in (0,arm)]
            for n in PLAN['panels']:
                a,b = [flatten(x,n) for x in (ctrl,target)]
                samples = n*256
                stats = []
                for lo,hi in PLAN['windows']:
                    w = ra.moments(a,b,(lo,hi),samples)
                    z = (ra.corr(*ra.changes(b,(lo,hi)))-ra.corr(*ra.changes(a,(lo,hi)))).reshape(n,256,1)
                    estimate,mcse = panel_mean(z)
                    require(abs(w['dcorr']-estimate[0])<1.e-12, 'Paired averaging')
                    w.update(mcse=mcse[0])
                    windows.append(dict(**base, **w))
                    stats.append(dict(lo=lo,hi=hi,n=samples,median=w['median1'],mean=w['mean1'],
                                      pos=w['positive1'],change=w['dcorr'],mcse=mcse[0],ratio=w['ratio1']))
                for name in path.KEYS:
                    mean, se = panel_mean(target[name][:n]-ctrl[name][:n])
                    baseline = ctrl[name][:n].mean(axis=(0,1))
                    actual = target[name][:n].mean(axis=(0,1))
                    for h in range(PLAN['H']+1):
                        response.append(dict(**base, n=samples, variable=name, h=h, baseline=baseline[h],
                                             level=actual[h], change=mean[h], mcse=se[h],
                                             pct=100*mean[h]/baseline[h] if name in ('P','F','Q','C','flexible') else None))
                if n==PLAN['n']:
                    v['windows'] = stats
                    v['selected'] = [{k:z[k] for k in ('variable','h','pct','mcse')} for z in response
                                     if z['arm']==arm and z['n']==samples and z['variable'] in ('P','Q','F')
                                     and z['h'] in (0,1,2,3,4,11,34,68)]
                    p,q = ra.changes(b,(0,34))
                    scores, details = ra.carry_screen.screen(p,q,'tree'+str(arm))
                    influence.extend(details)
                    v['concentration'] = scores
        main.append(v)
    return main, {'moments.csv':windows,'levels.csv':response,'stress.csv':stress,'influence.csv':influence}


def validate(rec):
    check_hashes(rec,FILES)
    ref = cs.validate(read(cs.OUT))
    require(rec['policy']==ref['policy'] and rec['grid']==[v['ratio'] for v in ref['tree']] and
            len(rec['main'])==len(ref['tree']), 'Same starts')
    by = {(r['mode'],r['arm']):r for r in rec['checks']}
    require(len(by)==len(rec['checks'])==2*sum(v['passed'] for v in ref['tree']), 'Supported cases')
    for r in rec['checks']:
        require(r['n']==(PLAN['H']-2)*(256*PLAN['n'] if r['mode']=='strata' else 32) and
                max(r['lag'], r['accounting'])<1e-12 and r['parity']<rp.PLAN['raw'], 'Timeline')
        if not r['failed']:
            require(r['peak']<=rp.PLAN['raw'] and r['settlement']<=rp.PLAN['settlement'] and r['inventory_gap']>0,
                    'Suffix eligibility')
    require(sum(r['n'] for r in by.values())==rec['n'] and sum(r['failed'] for r in by.values())==rec['failed'],
            'State count')
    for j,(v,r) in enumerate(zip(ref['tree'],rec['main'],strict=True)):
        require(v['passed']==r['eligible'] and v['ratio']==r['ratio'] and r['arm']==j,'Decision grid')
        for name, mode in [('random','strata'),('stress','stress')]:
            ok = v['passed'] and ref['tree'][0]['passed'] and all(by[mode,k]['failed']==0 for k in (0,j))
            require(r[name]==ok, 'Paired gate')
        if r['random']:
            require(len(r['windows'])==len(PLAN['windows']) and r['concentration']['n']==256*PLAN['n'],
                    'Window results')
        else:
            require('windows' not in r, 'Ineligible statistics')
    return rec


def run(base, root, source, folder, out):
    sig = fingerprints(FILES)
    m, info = rp.policy.load(base,root)
    idx = read(folder/'index.json')
    check_hashes(idx,path.FILES)
    rules,init = path.design(m,source)
    require(idx['policy']==info['weights'] and idx['plan']==PLAN and idx['rules']==rules and
            idx['cases']==init and set(idx['parts'])=={p.parent.name for p in folder.glob('*/audit.json')},
            'Frozen path archive')
    agg,hist,blocks = score(m,folder,idx)
    main,tables = compare(rules,agg,hist)
    tables['blocks.csv'] = blocks
    result = validate(dict(sha256_lf=sig, grid=[v['ratio'] for v in rules],policy=idx['policy'],
                    signature=digest(folder/'index.json'), start=idx['start'],end=idx['end'],n=idx['n'],
                    failed=idx['failed'],checks=list(agg.values()),main=main))
    return finish(private_directory(out),result,{k:v for k,v in tables.items() if v})


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ('base','root','source','folder','out'):
        cli.add_argument('--'+k,type=Path)
    cli.add_argument('--publish',action='store_true')
    a = vars(cli.parse_args())
    public = a.pop('publish')
    if any(a.values()):
        require(all(a.values()), 'Full path arguments')
        result = run(**a)
        if public:
            write_json(OUT,result)
    else:
        require(not public, 'Replay required')
        result = validate(read(OUT))
    print(result['n'],result['failed'],[(r['ratio'],r['random'],r['stress']) for r in result['main']])
