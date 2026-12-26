"""#568. Compare historical evidence across two market clocks without refitting."""
import argparse
import json
from pathlib import Path

import numpy as np
from . import (delivery_news_distance as distance, delivery_news_physical as physical,
               delivery_news_shared as shared, delivery_news_sensitivity as s,
               delivery_news_timing as timing, delivery_update_support as hull)
from .record import ROOT, read, require, fingerprints, check_hashes
from . import delivery_news_failures as failures, delivery_news_announced as announced
from .delivery_history_release import validate_counts

REG = ROOT/'references/lc_evidence_delivery_news_report_20261226.json'
PUBLIC = ROOT/'docs/validation/lc_evidence_delivery_news_report_20261226.json'
FILES = list(dict.fromkeys([*s.FILES,*distance.FILES,*shared.FILES,*physical.FILES,*timing.FILES,
                            *hull.files(s.prior.report),*failures.FILES,*announced.FILES,REG,Path(__file__).resolve()]))
RULES = tuple(s.prior.report.src.h.r.keys())
MARKET = s.market
CONTRASTS = dict(s.COMPARISONS, updated_vs_prev=('direct_558','550'),
                 history_vs_quote=('direct_550','558'), updated_vs_plan=('plan_only','550'),
                 quote_vs_prev=('direct_558','direct_550'))
ARMS = {'544','550','558','direct_550','direct_558','plan_only'}


def summary(y, forecasts, mask):
    require(y.shape==(22,4) and set(forecasts)==ARMS and mask.shape==(22,) and
            mask.dtype.kind=='b' and all(z.shape==y.shape and np.isfinite(z).all()
                                          for z in [y,*forecasts.values()]),'Finite aligned measurements')
    n = int(mask.sum())
    if n<s.MIN:
        return None
    actual = y[mask]
    den = np.square(actual).sum(axis=0)
    panels = {k:f[mask] for k,f in forecasts.items()}
    err = {k:np.square(f-actual).sum(axis=0) for k,f in panels.items()}
    def sign(x):
        return s.prior.directions.sign(float(x),s.EPS)
    def gain(before,after):
        if not (den>s.EPS).all():
            return None
        z = (err[before]-err[after])/den
        return dict(joint=sign(z.mean()),**{k:sign(z[j]) for j,k in enumerate(MARKET.FIELDS)})
    return dict(n=n,covariance={k:sign(MARKET.signs.moments(z)[0,1])
                                for k,z in dict(panels,observed=actual).items()},
                hits={k:MARKET.directions(z,actual) for k,z in panels.items()},
                destock={k:int((MARKET.seq.signs(z)[:,2]<0).sum())
                         for k,z in dict(panels,observed=actual).items()},
                gains={k:gain(*names) for k,names in CONTRASTS.items()})


def bounds(note):
    require(note['window_months']==22,'Parent-only hull support for all targets')
    return {q:{p:note['support'][q][p]['parent_plan'] for p in ('log','levels')}
            for q in ('point','plan_display')}


def market_table(base,key,links,safe,cert):
    (prior,stamp),(u,_),(v,_) = [s.read_pair(base,key,x) for x in ('547','556','560')]
    require(s.summary(prior,u,v,links,stamp)==cert and cert['common_months']==22,
            'Full panel with frozen source deletion checks')
    dates = list(s.DAYS)
    arms = s.arms(prior,u,v,dates,links)
    arms['plan_only'] = s.mean_panel(u['arms']['plan_only']['series'],dates,links)
    np.testing.assert_allclose(arms['plan_only'][:,[0,2,3]],arms['544'][:,[0,2,3]],atol=1.e-11,rtol=0.)
    masks = dict(all_targets=np.ones(22,dtype=bool),before_quote=np.array([d in safe for d in dates]))
    tables = {}
    for scope in MARKET.SCOPES:
        y = MARKET.observed(prior['market'],dates,scope)
        rules = {name:summary(y,arms,mask) for name,mask in masks.items()}
        sensitivity = cert['scopes'][scope]
        for metric,field in [('covariance','covariance'),('joint_gain','gains')]:
            for k,z in sensitivity['full'][metric].items():
                actual = rules['all_targets'][field][k]
                if field=='gains' and actual is not None:
                    actual = actual['joint']
                require(actual==z['direction'],'No rounded gain or alternative covariance convention')
        tables[scope] = dict(**rules,perturbations=sensitivity['sensitivity'])
    return tables


def release(base):
    root = base.resolve()
    require(not root.is_relative_to(ROOT),'Outside the public checkout')
    stamp = fingerprints(FILES)
    snap = timing.snapshot(root.parent)
    times = timing.aggregate(snap)
    early = [d for d,event in snap.items() if timing.fit_status(event)=='before']
    require(set(early)<=set(s.DAYS) and len(set(early))==len(early),'Unique dates from the timing screen')
    sensitivity = s.run(root,root/'公告敏感564.json')
    complete = all(v['common_months']==22 for v in sensitivity['groups'].values())
    closest = distance.run(root)['groups'] if complete else {k:None for k in sensitivity['groups']}
    shared.verify(root)
    links,_ = s.prior.clock_read(root.parent,'A')
    groups = {}
    news = announced.run(root)['groups']
    for i,m in RULES:
        key = f'i{i}_{m}'
        cert = sensitivity['groups'][key]
        data = physical.run(root,i,m)
        require(data['covered']==cert['common_months'] or
                (data['covered']<s.MIN and cert['common_months'] is None),'Same completeness gate')
        diagnosis = failures.run(root,i,m)
        require(diagnosis.pop('group')==key,'Exact matching candidate')
        groups[key] = dict(failures=diagnosis,announcement=news[key],support=bounds(hull.compare(root,i,m)),distance=closest[key],stock=data,
                           market=market_table(root,key,links,early,cert) if data['covered']==22 else None)
    require(stamp==fingerprints(FILES),'Stable diagnostic source set')
    item = dict(id=568,timing=times,groups=groups,sha256_lf=stamp)
    portable(item)
    return item


def check_table(q,n):
    require(q['n']==n and s.MIN<=n<=22 and set(q)=={'n','covariance','hits','gains','destock'} and
            set(q['covariance'])==set(q['destock'])==ARMS|{'observed'} and
            set(q['hits'])==ARMS and set(q['gains'])==set(CONTRASTS),'Complete arm and count tables')
    for row in [q['destock'],*q['hits'].values()]:
        require(all(type(z) is int and 0<=z<=n for z in row.values()),'Count must be in the common window')
    for row in q['hits'].values():
        require(set(row)==set(MARKET.seq.GROUPS),'All sign diagnostics')
    for row in q['gains'].values():
        require(row is None or set(row)==set(MARKET.FIELDS)|{'joint'},'Every outcome in the joint loss')


def portable(item):
    check_hashes(item,FILES)
    require(set(item)=={'id','timing','groups','sha256_lf'} and item['id']==read(REG)['id']==568 and
            set(item['groups'])=={f'i{i}_{m}' for i,m in RULES},'Registered controls')
    validate_counts(item['timing'])
    validate_counts(item['groups'])
    readiness = item['timing']['complete_fit_before_target_tenth']
    require(sum(readiness.values())==item['timing']['months']==22,'Classify each target once')
    before = readiness['before']
    complete = all(g['stock']['covered']==22 for g in item['groups'].values())
    for group in item['groups'].values():
        z = group['stock']
        f = group['failures']
        require(f['id']==569 and f['months']==22 and f['pairs']==f['accepted']+f['rejected']==176
                and f['final']['both_passed']==f['accepted'] and
                max(0,f['accepted']-154)<=z['covered']<=f['accepted']//8,'All rejection classes retained')
        require(set(group)=={'support','distance','stock','market','failures','announcement'} and
                z['expected']==z['covered']+z['missing']==22 and
                (group['distance']['months']==22 if complete else group['distance'] is None),
                'All four rules must be complete to report closest-point statistics')
        if z['covered']<22:
            require(group['market'] is None and z['diagnostics'] is None,'No partial scores')
            continue
        require(set(group['market'])==set(MARKET.SCOPES),'Whole windows only')
        for scope,row in group['market'].items():
            check_table(row['all_targets'],22)
            if before>=s.MIN:
                check_table(row['before_quote'],before)
            else:
                require(row['before_quote'] is None,'Suppress thin subset')


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--base',type=Path)
    cli.add_argument('--check',action='store_true')
    args = cli.parse_args()
    require(args.base or args.check,'Private evidence required to calculate')
    item = release(args.base) if args.base else read(PUBLIC)
    portable(item)
    if args.check:
        require(item==read(PUBLIC),'Same aggregate release')
        print('Verified #568','authorized' if args.base else 'portable')
    else:
        print(json.dumps(item,indent=2,allow_nan=False))
