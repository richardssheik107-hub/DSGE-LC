"""#815. Read every gate before comparing market paths. No estimates or selection."""
import argparse
from pathlib import Path

import numpy as np

from . import (dispatch_arrival_trial as fit, dispatch_arrival_metrics as score,
               dispatch_arrival_flows as flows, dispatch_dependence as parent)
from .record import ROOT, read, digest, require, fingerprints


FILES = list(dict.fromkeys([*fit.FILES,*score.FILES,*flows.FILES,Path(__file__).resolve(),
                            ROOT/'tests/test_lc_dispatch_arrival_report.py']))
PUBLIC = ROOT/'docs/validation'/fit.model.REG.name
DAYS = fit.DAYS
canonical,store,T = fit.canonical,fit.old.store,fit.T
seq = parent.seq


def validate_set(book):
    n = len(DAYS)*8
    keys = [(d,k) for d in DAYS for k in range(8)]
    require(set(keys)==set(book) and len(book)==n,'No dropped month or branch')
    accepted = 0
    signed = 0
    edges = 0
    worst = 0.
    for addr in keys:
        a = book[addr]
        require((a['input']['date'],a['input']['pair'])==addr,'Signed address')
        if a['passed']:
            signed += len(a['checks'])
            require(a['achieved']==1. and len(a['checks'])==2 and
                    [r['sign'] for r in a['checks']]==[2*addr[1]+1,2*addr[1]],'Both signed roots')
            for row in a['checks']:
                require(row['passed'] and 0.<=row['limit']<=T and row['fraction']==1.
                        and row['branches']==9360 and row['orders']==73 and not row['failed'] and not row['bad']
                        and {'posted_sc','inherited_sc'}<=row['minima'].keys()
                        and {'lock_raw','cross_raw','raw','scaled'}<=row['maxima'].keys()
                        and all(0.<v<np.inf for v in row['minima'].values())
                        and all(0.<=v<=min(T,fit.audit.ck.threshold(fit.audit.ALIASES.get(k,k)))
                                for k,v in row['maxima'].items())
                        and len(row['margins'])==5 and all((m['month'],m['n'],m['nonpositive'],m['over'])
                            ==(i,8**i,0,0) for i,m in enumerate(row['margins'])),'Positive audited solution')
                worst = max(worst,row['limit'],max(row['maxima'].values()))
                edges += row['branches']
            accepted += 1
    return dict(pairs=n,accepted=accepted,signed=signed,edges=edges,peak=worst)


def ledger(home,stamp):
    receipts,proofs = {},{}
    for d in DAYS:
        for k in range(8):
            out = fit.path_for(home,d,k)
            file = out/'verify.json'
            a = read(file)
            info = a['input']
            require(all(info[h]==v for h,v in stamp.items()) and a['solve']==digest(out/'solve.json'),
                    'Frozen trial and ledger')
            sol,point = fit.load(out,info,a['passed'])
            require(sol['achieved']==a['achieved'],'Same lock target')
            if a['achieved']==1.:
                require(point[1]==a['policy'],'Attempted complete candidate')
            receipts[d,k] = a
            proofs[f'{d}_{k}'] = dict(policy=a.get('policy'),review=digest(file),
                        control=info['control'],levels=len(sol['levels']),achieved=sol['achieved'],
                        passed=a['passed'])
    return receipts,proofs,validate_set(receipts)


def replay(lab,edition,home,receipts):
    study = lab.parent.parent
    initial,root = study/'交付与存量_20261226',study/'交付与货权_20261227'
    source = fit.pre.base.inputs.stream(initial,root,edition,0,1)
    dates = seq.DAYS
    target = seq.obs.targets(initial,root)
    booked = read(lab/'dependence811'/(edition+'.json'))
    require(canonical(booked)==read(parent.PUBLIC)['archive'],'Same #811 market and history')
    pieces = {}
    for d,k,j,core,(x,v),seal,_,key in source:
        if d not in DAYS:
            continue
        entry = receipts[d,k]
        info = entry['input']
        require((d,k) not in pieces and info['control']==canonical(seal)
                and j==info['layer']==key['layer'] and
                [r['sign'] for r in entry['checks']]==[key['sign'],key['sign']-1],
                'Common control and retained root signs')
        _,selected = fit.load(fit.path_for(home,d,k),info,True)
        X,V = fit.read_policy(*selected)
        saved = core.s
        try:
            core.s = x[0][0].copy()
            with fit.pre.base.model.installed(core,'both'),np.errstate(all='raise',under='ignore'):
                t = fit.model.Arrival(core,1.)
                flows.rows.same(x[0]-X[0])
                pieces[d,k] = flows.physical(core,x,v,j),flows.physical(t,X,V,j)
        finally:
            core.s = saved
    require(set(pieces)==set(receipts),'Complete private trial')
    arrays,detail,august = {},{},{}
    old,new,truth = [],[],[]
    for i,d in enumerate(DAYS):
        idx = dates.index(d)
        y = {k:v[idx:idx+2] for k,v in target.items()}
        truth.append(np.stack([y[name] for name in score.FIELDS],axis=-1))
        require(dates[idx+1]==next_month(d),'Only real two-month windows')
        cases = []
        for a,(tag,dest) in enumerate(zip(('old','new'),(old,new),strict=True)):
            data = {name:np.vstack([pieces[d,k][a][name] for k in range(8)]) for name in flows.FIELDS}
            dest.append(np.stack([data[name] for name in score.FIELDS],axis=2))
            if d=='2025-08':
                august[tag] = seq.event(data,y['days'])
            arrays[tag+str(i)] = np.stack([data[name] for name in flows.FIELDS],axis=2)
            cases.append(data)
        detail[d] = flows.compare(*cases)
    results = score.compare(DAYS,old,new,truth)
    for d in DAYS:
        prior = booked['scores'][booked['months'].index(d)]
        item = results['windows'][d]['old']['two_month']
        require(all(abs(item[k]['score']-prior[k]['tree']['score'])<=1.e-10 for k in item),
                'Same two-date scores on every signed history')
    expected = read(seq.PUBLIC)['panels']['D']['august']
    require(august['old']==expected,'Reproduce August event ladder')
    file = home/f'panel{edition}.npz'
    if not file.exists():
        with file.open('xb') as stream:
            np.savez(stream,**arrays)
    with np.load(file,allow_pickle=False) as saved:
        require(saved.files==list(arrays) and all(np.array_equal(saved[k],v) for k,v in arrays.items()),
                'Keep all branch addresses in order')
    private = dict(scores=results,paired=detail,panel=digest(file),august=august)
    common = {k:results[k] for k in ('passed','gates','equal_window','address_change')}
    common.update(paired=flows.pooled(list(detail.values())),august=august)
    return private,common


def next_month(d):
    return next(v for v in seq.DAYS if parent.previous(v)==d)


def compute(lab,edition):
    source = canonical(fingerprints(FILES))
    home,stamp = fit.ready(lab)
    records,proofs,coverage = ledger(home,stamp)
    summary = dict(id=815,source=source,coverage=coverage,proofs=canonical(proofs),
                   steps=[min(v['levels'] for v in proofs.values()),max(v['levels'] for v in proofs.values())],
                   derivative=max(max(c['errors']) for c in read(home/'probeA.json')['columns']),
                   embedding=max(max(row['input']['embedding'].values()) for row in records.values()),
                   decision=None)
    detail = None
    if coverage['accepted']==coverage['pairs']:
        detail,summary['decision'] = replay(lab,edition,home,records)
    record = home/f'comparison{edition}.json'
    store(record,fit.plain(dict(proofs=proofs,detail=detail)))
    summary['private'] = digest(record)
    if edition=='B':
        require(digest(home/'comparisonA.json')==digest(record),'Same dated control, market and flows')
    require(source==canonical(fingerprints(FILES)),'No implementation change during scoring')
    return fit.plain(summary)


def verify(r):
    c = r['coverage']
    require(r['source']==canonical(fingerprints(FILES)) and r['id']==815 and
            all(len(bytes.fromhex(r[k]))==32 for k in ('proofs','private')) and
            c['pairs']==40 and c['signed']==c['accepted']*2<=80 and c['edges']==c['signed']*9360
            and 0<=max(c['peak'],r['derivative'],r['embedding'])<=T,'Complete signed audit')
    d = r['decision']
    require((d is not None)==(c['accepted']==40),'No market scores on partial pilots')
    if d is None:
        return c,'incomplete'
    u = d['equal_window']
    gates = d['gates']
    diff = u['change']['two_month_energy']
    for k,v in diff.items():
        require(abs(u['new']['two_month'][k]['score']-u['old']['two_month'][k]['score']-v)<=1.e-10,
                'Paired changes')
    require(gates['full_improved']==(diff['four'] < -score.TIE)
            and gates['pq_no_worse']==(diff['pq']<=score.TIE)
            and gates['stock_improved']==(diff['stock'] < -score.TIE)
            and gates['basis_no_worse']==(diff['basis']<=score.TIE)
            and gates['first_output_mae_no_worse']==(u['change']['first_mae'][1]<=score.TIE)
            and d['passed']==all(gates.values()),'Prespecified gate')
    for key in ('old','new'):
        require(min(d['paired'][key]['minimum'])>0.,'Positive actual raw stock')
    return c,d['passed'],gates


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--lab',type=lambda s:Path(s).resolve())
    cli.add_argument('--edition',choices=('A','B'))
    cli.add_argument('--publish',action='store_true')
    args = cli.parse_args()
    require((args.lab is None)==(args.edition is None) and (not args.publish or args.edition=='B'),
            'Both input versions before release')
    data = compute(args.lab,args.edition) if args.lab else read(PUBLIC)
    print(verify(data))
    if args.publish:
        store(PUBLIC,data)
