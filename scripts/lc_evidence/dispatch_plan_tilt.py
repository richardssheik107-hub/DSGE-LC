"""#810. Audit the reporting effect of the producer SDF on signed D plans."""
import argparse
from pathlib import Path

import numpy as np

from . import (dispatch_dated_inputs as original, dispatch_forecast_release as forecast,
               dispatch_plan_support as support, dispatch_quote_report as pilot)
from .record import ROOT, VERIFY, digest, fingerprints, read, require, write_json


REG = ROOT/'references/lc_evidence_dispatch_plan_tilt_20261229.json'
PUBLIC = VERIFY/REG.name
FILES = list(dict.fromkeys([*original.FILES, *forecast.FILES, forecast.PUBLIC, *support.FILES,
                            support.PUBLIC, *pilot.FILES, pilot.PUBLIC, REG,
                            Path(__file__).resolve(), ROOT/'tests/test_lc_dispatch_plan_tilt.py']))
DAYS, PILOT = tuple(forecast.src.DAYS), tuple(pilot.DAYS)
CANONICAL = pilot.canonical
FOC, AUDIT, SIGN = 1.e-8, 1.e-10, 1.e-12
KEYS = ('plan_sdf','plan_physical','tilt','jensen','execution_sdf','execution_physical')


def signature():
    p = read(REG)
    require(p['id'] == 810 and (p['rule'], p['arm'], p['delayed'], p['omitted']) ==
            ('i1_near', 'both', '2026-03', '2025-04')
            and (p['months'],p['pairs'],p['parents'],p['branches']) == (22,176,232,1856)
            and p['comparison'] == dict(dates=list(PILOT),pairs=24,parents=80,branches=640,
                                        arms=['D','quote'])
            and p['thresholds'] == dict(original=FOC,audit=AUDIT,sign=SIGN,interval=AUDIT),
            'Registered clock, original cohort, comparison and tolerances')
    return CANONICAL(fingerprints(FILES))


def same(a, b, atol=AUDIT):
    np.testing.assert_allclose(a,b,rtol=0.,atol=atol,equal_nan=False)


def parent_terms(q, h, w, edition):
    """Use this parent's levels in a common previous-production unit."""
    q,h,w = map(np.asarray,(q,h,w))
    require(q.ndim == 2 and q.shape == w.shape == (len(h),8) and h.shape == (len(h),)
            and len(h)>0 and all(np.isfinite(x).all() and (x>0.).all() for x in (q,h,w))
            and edition in ('A','B'), 'Eight joint outcomes and one plan per parent')
    same(w.sum(1),1.)
    same((w*q).sum(1),h,FOC)
    average = q.mean(1)
    physical = np.log(average)
    original = np.log(h)
    log_realized = np.log(q).mean(1)
    result = np.column_stack((original, physical, physical-original, physical-log_realized,
                              log_realized-original, log_realized-physical))
    if edition == 'A':
        independent = np.log(q/h[:,None]).mean(1)
        same(independent,result[:,4])
    else:
        # The normalized SDF covariance, computed with centered branch levels.
        covariance = np.sum((w-1./8.)*(q-average[:,None]),axis=1)
        geometry = np.exp(log_realized)
        tilt = -np.log1p(covariance/average)
        jensen = np.log1p((average-geometry)/geometry)
        same(tilt,result[:,2],FOC)
        same(jensen,result[:,3])
        same(tilt-jensen,result[:,4],FOC)
    same(result[:,2]-result[:,3],result[:,4])
    same(-result[:,3],result[:,5])
    require(result[:,3].min() >= -SIGN,'Jensen applies to each physical sibling set')
    return result


def model_rows(t, X, V, j, edition):
    m, n = t.m, 8**(j-1)
    parent = t.allocation(X[j-1],V[j-1])
    following = t.allocation(X[j],V[j])
    q0, H = parent['q'], parent['planned']
    after = following['consumption'][:,1].reshape(n,8)
    require(j in (1,2) and np.array_equal(t.prob,np.full(8,.125)) and
            (np.asarray([*q0,*H,*parent['consumption'][:,1]])>0.).all() and
            (after>0.).all(), 'Original positive production and producer consumption levels')
    same(X[j][:,4],np.repeat(q0,8))
    same(X[j][:,17],np.repeat(H,8))
    mass = m.p.beta*(parent['consumption'][:,1,None]/after)**m.p.gamma[1]
    w = mass/mass.sum(1,keepdims=True)
    q = following['q'].reshape(n,8)
    # Row 18, zero-based, is the plan condition. #789's E18 key refers to row 19.
    r = (mass*(H[:,None]-q)).mean(1)
    for scaled in (False,True):
        model = t.equations(X[j-1],parent,following,scaled)[:,18]
        same(model,r/m.qref if scaled else r)
        require(abs(model).max()<=FOC,'Signed plan residual at the original row and scale')
    if edition == 'B':
        # Current consumption and beta cancel only after normalization.
        log_weight = -m.p.gamma[1]*np.log(after)
        B = np.exp(log_weight-log_weight.max(1,keepdims=True))
        same(w,B/B.sum(1,keepdims=True))
    q, H = q/q0[:,None], H/q0
    return q,H,w,parent_terms(q,H,w,edition)


def announcement(a):
    a = np.asarray(a)
    require(a.shape == (6,) and np.isfinite(a).all() and
            (a[:3]>a[3:]).all() and (a[3:]>=0.).all(),'Corresponding printed half-steps')
    q0,H,_,dq0,dH,_ = a
    return float(np.log((H-dH)/(q0+dq0))),float(np.log((H+dH)/(q0-dq0)))


def monthly(levels, observed):
    levels = np.asarray(levels)
    require(levels.ndim == 2 and levels.shape[1] == len(KEYS) and len(levels)>0 and
            np.isfinite(levels).all(),'Complete parent rows')
    L,U = announcement(observed)
    mu = levels.mean(0)
    distances = [float(max(0.,L-h,h-U)) for h in mu[:2]]
    return dict(mean=dict(zip(KEYS,mu.tolist(),strict=True)),distance=distances,
                inside=[bool(d<=AUDIT) for d in distances],parents=len(levels))


def aggregate(rows):
    rows = tuple(rows)
    means = {k:float(np.mean([r['mean'][k] for r in rows])) for k in KEYS}
    distance = np.array([r['distance'] for r in rows])
    shift = distance[:,1]-distance[:,0]
    positive = [sum(r['mean'][k]>SIGN for r in rows) for k in KEYS[-2:]]
    return dict(months=len(rows),parents=sum(r['parents'] for r in rows),
                mean=means, positive_execution=[int(x) for x in positive],
                interval_distance=distance.mean(0).tolist(),
                interval_hits=np.sum([r['inside'] for r in rows],axis=0).tolist(),
                distance_change=[int((shift < -AUDIT).sum()),int((abs(shift)<=AUDIT).sum()),
                                 int((shift > AUDIT).sum())])


def archives(lab,edition):
    report = read(pilot.PUBLIC)
    require(pilot.verify(report)['pairs']==24,'Original complete #780 pilot')
    home = lab/'quote780'
    details = home/f'details{edition}.json'
    require(digest(details)==report['archive'] and read(home/f'summary{edition}.json')==report,
            'Sealed #780 diagnostics')
    private = read(details)
    proposals = pilot.case.inputs(lab,edition)
    receipts = pilot.read_all(home,pilot.case.signature(),proposals)
    for (day,k),(_,_,approval,sha) in receipts.items():
        require(approval['passed'] and sha==private[f'{day}.{k}'],'Accepted #780 pair and both signs')
    measures = home/f'measures{edition}.npz'
    require(digest(measures)==private['addresses'],'Sealed #780 branch ordering')
    return receipts,proposals,measures,report['archive']


def evaluate(study,lab,edition):
    d = forecast.src.load(study,edition)
    f = read(forecast.PUBLIC)
    forecast.verify(f)
    require(forecast.prod.calculate(d)==f['production'],'Same printed survey and signed #733 plan')
    receipts,proposals,measures,previous = archives(lab,edition)
    path = lab/'plan755'/f'{edition}.npz'
    with np.load(path,allow_pickle=False) as handle:
        p = {k:handle[k] for k in handle.files}
    proof = read(support.PUBLIC)
    support.verify(proof)
    require(support.summarize(p)==proof,'Original #755 cohort and support input')
    records = {day:{'D': []} for day in DAYS}
    for day in PILOT:
        records[day]['quote'] = []
    start = 0
    base, root = study/'交付与存量_20261226',study/'交付与货权_20261227'
    stream = original.stream(base,root,edition,0,1)
    arms = ('D','quote')
    with np.load(measures,allow_pickle=False) as compare:
        for day,k,j,t,(X,V),seal,_,key in stream:
            i = DAYS.index(day)
            n = 8**(j-1)
            rows = slice(start,start+n)
            market = slice(8*n*k,8*n*(k+1))
            require(j==(2 if day=='2026-03' else 1) and
                    np.array_equal(p['day'][rows],np.repeat(day,n)) and
                    (p['pair'][rows]==k).all() and np.array_equal(p['parent'][rows],np.arange(n)),
                    'Signed target layer and sibling order')
            with original.solver.model.installed(t,'both'):
                q,H,w,v = model_rows(t,X,V,j,edition)
                for name,z in (('q_base',q),('h_base',H),('w',w)):
                    same(p[name][rows],z)
                same(np.log(q).ravel(),d['branches'][i][market,1])
                same(np.repeat(np.log(H),8),d['branch_plan'][i][market])
                records[day]['D'].append(v)
                if day in PILOT:
                    entry,trial,_,_ = receipts[day,k]
                    require(entry['origin']==seal and entry['layer']==j,'Same source tree for the pilot')
                    folder = lab/'quote780'/day/f'pair{k}'
                    Y,U = pilot.case.original.load(folder/'tree.npz',trial['sha'])
                    head,new_key = pilot.case.revised(t,X,key,proposals[day])
                    require(np.array_equal(head,Y[0][0]) and new_key['delta']==entry['delta'],
                            'Same registered quote-only treatment')
                    q2,H2,_,v2 = model_rows(t,Y,U,j,edition)
                    for tag,Q,h in zip(('old','new'),(q,q2),(H,H2),strict=True):
                        original_rows = compare[tag+str(PILOT.index(day))][market]
                        same(np.log(Q).ravel(),original_rows[:,1])
                        same(np.repeat(np.log(h),8),original_rows[:,5])
                    records[day]['quote'].append(v2)
            start += n
            if k==7:
                print(edition,day,start,flush=True)
    require(start==232,'All frozen D parents')
    names = ['q0','h','q1','q0_half','h_half','q1_half']
    private, results = {}, {}
    for i,day in enumerate(DAYS):
        observed = np.asarray([d['production'][k][i] for k in names])
        n = 64 if day=='2026-03' else 8
        same(p['observed'][p['day']==day],np.tile(observed,(n,1)))
        results[day] = {}
        private[day] = dict(observed=observed.tolist(),parents={})
        for arm in (arms if day in PILOT else ('D',)):
            a = np.vstack(records[day][arm])
            require(a.shape==(n,len(KEYS)),'All parents in the signed month')
            private[day]['parents'][arm] = a.tolist()
            results[day][arm] = monthly(a,observed)
    require(aggregate(r['D'] for r in results.values())['positive_execution'][0] ==
            f['production']['all']['d_above'], 'Same monthly execution sign as #734')
    return dict(monthly=results,components=private,
                archives=dict(support=digest(path),quote=previous,forecast=d['sha256']))


def summarize(analysis,source):
    data = analysis['monthly']
    return dict(id=810,source=source,private_sha=CANONICAL(analysis),comparison_dates=list(PILOT),
                main=aggregate(data[d]['D'] for d in DAYS),
                comparison={name:aggregate(data[d][name] for d in PILOT) for name in ('D','quote')})


def verify(body):
    header = dict(id=810,source=signature(),comparison_dates=list(PILOT))
    require(set(body)==set(header)|{'private_sha','main','comparison'} and
            all(body[k]==v for k,v in header.items()) and len(bytes.fromhex(body['private_sha']))==32
            and tuple(body['comparison'])==('D','quote'),'Signed historical audit and fixed comparison')
    groups = [(body['main'],22,232),*((x,3,80) for x in body['comparison'].values())]
    for q,n,parents in groups:
        require(set(q)=={'months','parents','mean','positive_execution','interval_distance',
                         'interval_hits','distance_change'} and (q['months'],q['parents'])==(n,parents)
                and tuple(q['mean'])==KEYS and len(q['positive_execution'])==2
                and len(q['interval_hits'])==len(q['interval_distance'])==2
                and len(q['distance_change'])==3 and sum(q['distance_change'])==n
                and all(type(v) is int and 0<=v<=n for v in (*q['positive_execution'],
                                                             *q['interval_hits'],*q['distance_change']))
                and q['positive_execution'][1]==0
                and min(q['interval_distance'])>=0.
                and np.isfinite([*q['mean'].values(),*q['interval_distance']]).all(),
                'Full fixed roster, valid aggregate distances and physical log-execution sign')
        a = q['mean']
        require(a['jensen']>=-SIGN,'Convexity at physical probabilities')
        same(a['tilt'],a['plan_physical']-a['plan_sdf'])
        same(a['execution_sdf'],a['tilt']-a['jensen'])
        same(a['execution_physical'],-a['jensen'])
    original_report = read(forecast.PUBLIC)
    forecast.verify(original_report)
    require(body['main']['positive_execution'][0]==original_report['production']['all']['d_above'],
            'Same D execution sign as #734')
    return CANONICAL(body)


def run(study,lab,edition,publish):
    folder = lab/'plan810'
    require(lab.is_absolute() and folder.resolve()==folder and not folder.is_relative_to(ROOT)
            and lab.parent.parent==study and edition in ('A','B')
            and (not publish or edition=='B'),'Separate private source editions')
    source = signature()
    analysis = evaluate(study,lab,edition)
    body = summarize(analysis,source)
    code = verify(body)
    require(signature()==source,'Stable audited sources')
    folder.mkdir(exist_ok=True)
    for label,data in (('details',analysis),('summary',body)):
        path = folder/f'{label}{edition}.json'
        require(path.resolve()==path,'Unredirected private receipt')
        if not path.exists():
            write_json(path,data)
        require(read(path)==data,'Immutable private results')
        if edition=='B':
            require(read(folder/f'{label}A.json')==data,'Independent editions and formulae agree')
    if publish and not PUBLIC.exists():
        write_json(PUBLIC,body)
    if PUBLIC.exists():
        require(read(PUBLIC)==body,'Same portable aggregate')
    print(edition,code,flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    for name in ('study','lab'):
        parser.add_argument('--'+name,type=lambda x:Path(x).resolve())
    parser.add_argument('--edition',choices=('A','B'))
    parser.add_argument('--publish',action='store_true')
    args = parser.parse_args()
    require(bool(args.study)==bool(args.lab)==bool(args.edition)
            and (not args.publish or args.edition=='B'),'Paired source editions or portable verification')
    if args.lab:
        run(**vars(args))
    else:
        print('Portable aggregate',verify(read(PUBLIC)))
