"""#588. Compare #544, #571 and complete #575 rule paths without monthly resets."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

from . import (delivery_lag_report as lag, delivery_lag_paths as paths,
               delivery_worker_reconcile as gate, delivery_informed_report as early)
from .record import ROOT, check_hashes, digest, fingerprints, read, require

REG = ROOT/'references/lc_evidence_delivery_lag_continuity_20261226.json'
PUBLIC = ROOT/'docs/validation/lc_evidence_delivery_lag_continuity_20261226.json'
FILES = list(dict.fromkeys([*gate.FILES,*lag.FILES,*paths.FILES,*early.FILES,
                            gate.PUBLIC,lag.PUBLIC,REG,Path(__file__).resolve()]))
w = gate.w
market = lag.score.market


def extraction(t,x,v,j):
    require(j in (1,2), 'Original forecast date')
    data = lag.score.informed.levels(t,x,v,j-1,3)
    return market.transitions(data,j,4-j)


def concatenate(bundles):
    require(len(bundles)==8, 'Complete signed representatives')
    values = [np.concatenate(items,axis=0) for items in zip(*bundles,strict=True)]
    require(len(values) in (2,3) and all(u.shape==(8**(5-len(values)+j),4)
            for j,u in enumerate(values)), 'Only non-terminal transitions in original order')
    return values


def attached(base,label,edition,first):
    root = base/'载荷核查572'/label/edition/'audit.json'
    record = read(root)
    check_hashes(record,lag.FILES)
    require(lag.projection(record)==first, 'Frozen one-lag summary')
    previous = read(base/'排产比较547'/label/edition/'audit.json')
    check_hashes(previous,early.FILES)
    require(record['scored']['market']==previous['scored']['market']
            and record['scored']['policy']==previous['scored']['policy']==label,
            'Unchanged observations and rule')
    return record,previous['scored']['models']['544']


def lagged(base,label,i,m,edition,first):
    note,baseline = attached(base,label,edition,first)
    t,source,stamp,_,terms = lag.src.prepare(base,i,m,edition)
    root = base/'前期载荷571'
    sealed,receipts = lag.attest(root,i,m,stamp)
    require(receipts==note['lanes'] and note['local']==stamp['local'], 'Unchanged #571 reviews')
    both = {'544':{},'571':{}}
    for day in lag.DAYS:
        pair = {k:[] for k in both}
        for k in range(8):
            key,x,v = source(day,k)
            folder = w.src.path(root,i,m,k%4)/day/f'pair{k}'
            require(digest(folder/'audit.json')==sealed[day,k]['receipt']
                    and sealed[day,k]['passed'],'Signed one-lag decisions')
            rec,new = w.src.load(t,folder,key,False)
            require(rec['passed'] and new is not None,'Each target pair was accepted')
            X,V = new
            w.src.identity(t,x[0][0],X[0][0],terms[day]['response']['nearest']['control'])
            j = key['layer']
            pair['544'].append(extraction(t,x,v,j))
            pair['571'].append(extraction(t,X,V,j))
        for arm in both:
            values = concatenate(pair[arm])
            old = note['scored']['arms'][arm]['series'][day]
            require(old['child_layer']==j and old['branches']==len(values[0]),
                    'Same month and signed support')
            market.seq.cv.rr.close(values[0].mean(0),old['mean'],1.e-11)
            both[arm][day] = values
    observed = note['scored']['market']
    require(observed==market.observation_data(market.seq.market.panel(base.parent,edition)),
            'Identical dated market observations')
    result = {k:paths.summarize(v,observed) for k,v in both.items()}
    for scope,z in result['544'].items():
        for h,y in z.items():
            old = baseline['chains'][h]['scopes'][scope]['available']
            for key,stats in old.items():
                require(y['path'][key]==stats['any_path'] and y['marginal'][key]==stats['distinct_choices'],
                        'Same signed #547 non-terminal paths')
    return result,observed


def worker(base,label,i,m,edition,observed):
    t,get,stamp,_,terms = w.src.prepare(base,i,m,edition)
    old,prior = gate.report.previous.attest(base,i,m,stamp)
    out = {}
    ledger = {}
    for lane in (0,1):
        p = w.src.path(base/'工人制约575',i,m,lane)
        ledger.update(gate.report.certify(p,stamp,lane))
    for day in lag.DAYS:
        pair = []
        for k in range(8):
            key,x,v = get(day,k)
            original = w.src.path(old,i,m,k%2)/day/f'pair{k}'
            dest = w.src.path(base/'工人制约575',i,m,k%2)/day/f'pair{k}'
            a,b = ledger[day,k]
            require(digest(original/'audit.json')==prior[day,k]['receipt'] and
                    digest(dest/'audit.json')==a['receipt'] and digest(dest/'check.json')==b['receipt']
                    and b['passed'], 'Only complete original #575 trees')
            first,initial = w.src.load(t,original,key,False)
            rec,decision = w.load(t,dest,key,w.key_for(key,first,original),initial,False)
            require(gate.gate(rec,read(dest/'check.json'),key['sign'])=='accepted', 'Original gate')
            X,V = decision
            w.src.identity(t,x[0][0],X[0][0],terms[day]['response']['nearest']['control'])
            pair.append(extraction(t,X,V,key['layer']))
        out[day] = concatenate(pair)
    prior = read(gate.report.PUBLIC)['groups'][label]['market']['full_window']
    for scope in market.SCOPES:
        means = np.array([out[d][0].mean(0) for d in lag.DAYS])
        actual = market.observed(observed,lag.DAYS,scope)
        require(market.directions(means,actual)==prior['scopes'][scope]['mean_direction_hits']['575'],
                'Same worker mean forecasts')
    return paths.summarize(out,observed)


def inputs():
    first,worker_rules,checks = [read(p) for p in (lag.PUBLIC,gate.report.PUBLIC,gate.PUBLIC)]
    lag.portable(first)
    gate.portable(checks)
    return first['groups'],worker_rules['groups']


def portable(q):
    check_hashes(q,FILES)
    first,allowed = inputs()
    require(set(q)=={'id','sha256_lf','groups'} and q['id']==read(REG)['id']==588 and
            set(q['groups'])==set(gate.RULES), 'All four designs')
    lag.validate_counts(q['groups'])
    for key,z in q['groups'].items():
        require(first[key]['audit']['accepted']==176 and set(z)=={'544','571','575'}
                and (z['575'] is not None)==(allowed[key]['audit']['accepted']==176),
                'Only original complete rules')
        for arm,summary in z.items():
            if arm=='575' and summary is None:
                continue
            paths.validate_summary(summary)
            if arm=='575':
                continue
            scopes = first[key]['market']['arms'][arm]['scopes']
            for scope,r in summary.items():
                require(all(r['1']['path'][name]==n for name,n in scopes[scope]['days_any_branch'].items()),
                        'Same single-step direction support')


def release(base):
    base = Path(base).resolve()
    require(not base.is_relative_to(ROOT),'No private archive in Git')
    proof = fingerprints(FILES)
    first,allowed = inputs()
    results = {}
    for label,(i,m) in gate.RULES.items():
        def project(v):
            z,market_data = lagged(base,label,i,m,v,first[label])
            z['575'] = (worker(base,label,i,m,v,market_data)
                        if allowed[label]['audit']['accepted']==176 else None)
            return z
        a,b = [project(v) for v in 'AB']
        gate.same(a,b)
        results[label] = a
        print('Verified #588',label,flush=True,file=sys.stderr)
    q = dict(id=588,sha256_lf=proof,groups=results)
    portable(q)
    return q


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--base',type=Path)
    cli.add_argument('--check',action='store_true')
    args = cli.parse_args()
    require(args.base or args.check,'Authorized archive or portable check required')
    q = release(args.base) if args.base else read(PUBLIC)
    portable(q)
    if args.check:
        gate.same(q,read(PUBLIC))
        print('Verified #588','authorized' if args.base else 'portable')
    else:
        print(json.dumps(q,indent=2,allow_nan=False))
