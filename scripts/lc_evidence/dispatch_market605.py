"""#608. Conditional market scores and delivery accounts for complete dated trees."""
import argparse
import json
from pathlib import Path
import numpy as np
from . import (dispatch_solve605 as solver, dispatch_scores as scores, dispatch_guard_solve as seller,
               delivery_news_timing as timing, dispatch_support as support,
               dispatch_receipts as receipts)
from .record import ROOT, read, require, digest, fingerprints, check_hashes, write_json

market, old, model = scores.market, solver.old, solver.model
DATES = tuple(old.DAYS)
FILES = list(dict.fromkeys([*solver.FILES,*seller.FILES,*scores.FILES,*timing.FILES,*support.FILES,
                           Path(receipts.__file__).resolve(),Path(__file__).resolve()]))
EPS = scores.EPS
ARMS = (*solver.PLAN['arms'],*seller.PLAN['arms'])


def guarded_lane(dest,arm,rule,i,origin):
    folder = dest/arm/rule/f'lane{i}'
    receipts._root(folder)
    header = dict(id=611,arm=arm,rule=rule,lane=i,origin=origin,sha256_lf=fingerprints(seller.FILES))
    require(read(folder/'registration.json')==header,'Guard registration and upstream source')
    entries = []
    for d,k in solver.lag.pairs(i):
        f = folder/d/f'pair{k}'/'audit.json'
        note, sha = receipts._receipt(f)
        require(type(note['passed']) is bool, 'Explicit acceptance')
        entries.append(dict(day=d,pair=k,sha=sha,passed=note['passed']))
    expected = solver.certify(folder,header,entries)
    require(read(folder/'review.json')==expected,'Complete second-archive review')
    return {(z['day'],z['pair']):z['sha'] for z in entries}


def levels(z, H):
    values = np.column_stack((z['spot'], z['q'], H, z['forward']))
    require(np.isfinite(values).all() and values.min()>0.,'Positive levels')
    return values


def path(t, X, V, j):
    """Do not join separate starting trees. All level ratios use their own parent."""
    m = t.m
    require(j in (1,2) and len(X)==len(V)==5,'Registered target and depth')
    solver.screen.old.informed._layout(X,V)
    nodes = {i:t.allocation(X[i], V[i]) for i in range(j-1,4)}
    y = {i:levels(a,model.observed(m,a)) for i,a in nodes.items()}
    values = market.transitions(y,j,4-j)
    now, before = nodes[j], nodes[j-1]
    prev = lambda k: np.repeat(before[k],8)
    Q = prev('q')
    old_stock = prev('plant_stock')
    new_stock = now['plant_stock']
    full = (new_stock-old_stock)/Q
    free = (now['inv']-prev('inv'))/Q
    prep = (now['earmarked']+now['client']-prev('earmarked')-prev('client'))/Q
    held = (now['held']-prev('held'))/Q
    loss = (1.-m.loss)*old_stock/Q
    output = now['q']/Q
    gate = now['gate_out']/Q
    own = new_stock-now['held']-now['client']
    prior_own = old_stock-prev('held')-prev('client')
    observation = (y[j][:,2]-np.repeat(y[j-1][:,2],8))/Q
    f = dict(physical=full, free=free, prepared=prep, held=held, output=output,
             loss=loss, gate=gate, flexible=now['ds']/Q, picked=now['picked']/Q,
             due=now['due']/Q, replenished=(now['client']+now['earmarked'])/Q,
             old_reserved=(prev('client')+prev('earmarked'))/Q,
             toll_change=(now['client']-prev('client'))/Q,
             entitled=(own-prior_own)/Q, observed=observation,
             log_total=np.log(new_stock/old_stock), log_own=np.log(own/prior_own),
             log_plan=np.log(prev('planned')/Q), prior_basis=np.log(prev('forward')/prev('spot')),
             extra=(now['ds']>m.c0.flexible).astype(float),
             crossing=(now['flex_price']>now['spot']).astype(float))
    np.testing.assert_allclose([full, full, gate, observation],
        [free+prep+held,output-gate-loss,f['flexible']+f['picked'],
         full-m.title_excluded*(held+f['toll_change'])],atol=1.e-10,rtol=0.)
    np.testing.assert_allclose(now['held_old'],prev('held'),atol=1.e-11,rtol=0.)
    return values, f


def merge(pieces):
    require(len(pieces)==8 and len({len(z[0]) for z in pieces})==1,'All eight signed pairs')
    paths = [np.concatenate(w) for w in zip(*(p[0] for p in pieces),strict=True)]
    fields = {k:float(np.concatenate([p[1][k] for p in pieces]).mean()) for k in pieces[0][1]}
    return paths, fields


def classify(record):
    last = record['steps'][-1]
    if 'error' in last:
        return 'exception'
    if record['passed']:
        return 'accepted'
    if max(c['limit'] for c in last['checks'])>solver.screen.ck.threshold('raw'):
        return 'numerical'
    if any(c['failed'] for c in last['checks']):
        return 'residual_audit'
    return 'inequality'


def signed(rows, label):
    return {d:np.array(a['mean']) for d,a in rows['arms'][label]['series'].items()}


def evaluate(base, dest, rule, arm, edition, early, predecessor=None):
    t, inputs, source = solver.prepare(base,rule,edition)
    guarded = arm in seller.PLAN['arms']
    paired = guarded and seller.PLAN['arms'][arm][0]=='both'
    require(not paired or predecessor is not None, 'Certified #607 archive required')
    prior = base/'载荷核查572'/rule/edition/'audit.json'
    stamp = digest(prior)
    note = read(prior)
    check_hashes(note,old.FILES)
    require(note['lanes']==source and old.projection(note)==read(old.PUBLIC)['groups'][rule],
            'Same signed private and public #572 reference')
    panel = old.score.seq.market.panel(base.parent,edition)
    require(market.observation_data(panel)==note['scored']['market'], 'Same month and data sources')
    sealed,prior_pairs = {},{}
    for i in range(4):
        if paired:
            prior_pairs.update(receipts.lane(predecessor,'both',rule,i,source))
        keys = (guarded_lane if guarded else receipts.lane)(dest,arm,rule,i,source)
        require(not (set(sealed) & set(keys)), 'Non-overlapping lanes')
        sealed.update(keys)
    require(set(sealed)=={(d,k) for d in DATES for k in range(8)},'Full experiment roster')
    baseline = signed(note['scored'],'571')
    status,groups,paths,fields,peaks,means = {},{},{},{},{},{}
    source_paths, source_fields = {},{}
    same_start = {}
    count = dict(unchanged=0,active_dynamic=0,active_terminal=0,active_target=0,
                 positive_price_dynamic=0,positive_price_target=0)
    for d in DATES:
        groups[d], depth = market.opening(d)
        j = depth-1
        original, pieces, previous = [], [], []
        status[d] = []
        for k in range(8):
            key,x,v,sha = inputs(d,k)
            require((key['month'],key['layer'])==(groups[d],j),'Dated branch')
            p = dest/arm/rule/f'lane{k%4}'/d/f'pair{k}'
            require(digest(p/'audit.json')==sealed[d,k], 'Signed candidate')
            if guarded:
                X,V,upstream = x,v,sha
                if paired:
                    pred = predecessor/'both'/rule/f'lane{k%4}'/d/f'pair{k}'
                    upstream = prior_pairs[d,k]
                    require(upstream==digest(pred/'audit.json'),'Same signed parent')
                    r,twin = solver.replay(t,pred,'both',key,sha,False)
                    require(r['passed'] and twin is not None,'No substitute predecessor')
                    X,V = twin
                    with model.installed(t,'both'):
                        previous.append(path(t,X,V,j))
                report,pair = seller.replay(t,p,arm,key,X,V,upstream,False)
            else:
                report,pair = solver.replay(t,p,arm,key,sha,False)
            status[d].append(classify(report))
            with model.installed(t,'identity'):
                original.append(path(t,x,v,j))
            if pair is None:
                continue
            for c in report['steps'][-1]['checks']:
                require(c['passed'] and not c['bad'] and not c['failed'],'No substituted controls')
                solver.screen.combine(peaks,c['maxima'])
            if guarded:
                last = report['steps'][-1]
                hits = last['checks'][0]['counts']
                require(hits==last['checks'][1]['counts'] and
                        [(z['layer'],z['n']) for z in hits]==[(i,8**i) for i in range(5)],
                        'Paired seller margins')
                count['unchanged'] += int(last['inherited'])
                count['active_dynamic'] += int(any(z['binding'] for z in hits[:4]))
                count['active_terminal'] += int(hits[-1]['binding']>0)
                count['active_target'] += int(hits[j]['binding']>0)
                count['positive_price_dynamic'] += int(any(z['positive'] for z in hits[:4]))
                count['positive_price_target'] += int(hits[j]['positive']>0)
            with (seller.guard if guarded else model).installed(t,arm):
                np.testing.assert_allclose(pair[0][0][0],model.opening(t.m,x[0][0]),atol=1.e-11,rtol=0.)
                pieces.append(path(t,*pair,j))
        source_paths[d], source_fields[d] = merge(original)
        if paired:
            same_start[d] = merge(previous)[0][0].mean(0)
        np.testing.assert_allclose(source_paths[d][0].mean(0),baseline[d],atol=1.e-11,rtol=0.)
        if len(pieces)==8:
            paths[d],fields[d] = merge(pieces)
            means[d] = paths[d][0].mean(0)
        else:
            paths[d] = None
    require(digest(prior)==stamp and len(set(groups.values()))==21 and sum(early.values())==6,
            'Original opening groups, dated panel and conservative flags')
    reference = {'571':baseline, **{label:signed(note['scored'],label)
                                  for label in ('same_information','later_quote')}}
    actual, summary, local = {}, {}, {}
    if paired:
        reference['both'] = same_start
    complete = len(means)==len(DATES)
    for scope in market.SCOPES:
        actual[scope] = dict(zip(DATES,market.observed(panel,DATES,scope),strict=True))
        y = actual[scope]
        summary[scope] = dict(comparisons={label:scores.score(DATES,y,a,means,early,groups)
                                           for label,a in reference.items()},
                              support=support.score(paths,y),
                              original_support=support.score(source_paths,y))
        local[scope] = {}
        if complete:
            for label,a in {**reference,'alternative':means}.items():
                local[scope][label] = market.loss(np.array([y[d] for d in DATES]),
                                                  np.array([a[d] for d in DATES]))
    n = [k for r in status.values() for k in r]
    accepted = n.count('accepted')
    counts = {k:n.count(k) for k in ('accepted','exception','numerical','residual_audit','inequality')}
    result = dict(attempts=len(n),classification=counts,months=len(means),guard=count if guarded else None,
                  verified_edges=accepted*18720,
                  maxima={k:peaks.get(k) for k in ('raw','scaled','initial','leaf_raw','leaf_scaled',
                          'stock','ledger','dispatch_queue','dispatch_order','paid_carry')},
                  markets=summary, mechanism=None)
    survey = {d:old.physical.survey(panel[d],0.).tolist() for d in DATES}
    if complete:
        f = lambda name:np.array([fields[d][name] for d in DATES])
        b = lambda name:np.array([source_fields[d][name] for d in DATES])
        neg = lambda x:int((x < -EPS).sum())
        pos = lambda x:int((x > EPS).sum())
        mat = np.asarray([means[d] for d in DATES])
        labels = market.seq.signs
        truth = np.array([actual['steel'][d] for d in DATES])
        sign = scores.directions.sign
        steel_q = np.array([survey[d][0] for d in DATES])
        up = truth[:,2]>EPS
        observed = f('observed')
        fixed_q = observed+steel_q-f('output')
        def fit(values):
            errors = np.array([[values[d]['log_plan']-panel[d]['g'],
                                values[d]['prior_basis']-panel[d]['prev']] for d in DATES])
            return np.linalg.norm(errors,axis=1)
        distances, reference_distances = fit(fields), fit(source_fields)
        result['mechanism'] = dict(
            opening_fit_closer=pos(reference_distances-distances),
            opening_fit_farther=neg(reference_distances-distances),
            opening_fit_exact=int((distances<=1.e-8).sum()),
            log_draw=neg(mat[:,2]), physical_draw=neg(f('physical')), own_draw=neg(f('entitled')),
            model_builds=pos(observed), actual_builds=int(up.sum()),
            fixed_output_still_draw=neg(fixed_q[up]),
            log_total_hits=int((labels(f('log_total'))==labels(truth[:,2])).sum()),
            log_own_hits=int((labels(f('log_own'))==labels(truth[:,2])).sum()),
            price_quantity=sign(float(np.cov(mat[:,:2].T,ddof=0)[0,1]), EPS),
            actual_pq=sign(float(np.cov(truth[:,:2].T,ddof=0)[0,1]), EPS),
            changes_vs_571={k:dict(up=pos(f(k)-b(k)),down=neg(f(k)-b(k)))
                            for k in ('physical','observed','free','held','prepared','flexible','picked',
                                      'output','gate','loss')})
    private = dict(status=status, fields=fields, source_fields=source_fields, survey=survey, metrics=local,
                   means={d:a.tolist() for d,a in means.items()}, references={n:{d:v.tolist() for d,v in a.items()}
                   for n,a in reference.items()}, summary=result)
    return private


def run(base,dest,out,arm,rule,predecessor=None):
    base,dest,out = (p.resolve() for p in (base,dest,out))
    require(not any(p.is_relative_to(ROOT) for p in (base,dest,out)) and arm in ARMS
            and rule in solver.PLAN['rules'] and not out.is_relative_to(dest),
            'Registered arm and private storage')
    stamp = fingerprints(FILES)
    early = timing.private_flags(base.parent)
    a,b = [evaluate(base,dest,rule,arm,edition,early,predecessor) for edition in 'AB']
    require(a==b and fingerprints(FILES)==stamp,'Both editions agree before release')
    path_out = out/arm/(rule+'.json')
    result = dict(id=612 if arm in seller.PLAN['arms'] else 608,arm=arm,rule=rule,sha256_lf=stamp,**a)
    if not path_out.exists():
        write_json(path_out,result)
    require(read(path_out)==json.loads(json.dumps(result,allow_nan=False)), 'Stable signed outputs')
    print(arm,rule,a['summary']['classification'],a['summary']['months'],flush=True)


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    for p in ('base','dest','out'):
        cli.add_argument('--'+p,type=Path,required=True)
    cli.add_argument('--arm',choices=ARMS,required=True)
    cli.add_argument('--predecessor',type=Path)
    cli.add_argument('--rule',choices=solver.PLAN['rules'],required=True)
    run(**vars(cli.parse_args()))
