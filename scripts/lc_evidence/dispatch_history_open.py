"""#723. Retrospective #544 starts and #571 input keys, no target-month score."""
import argparse
from datetime import datetime
from math import log
from pathlib import Path

import numpy as np

from . import live_tree as _factory
from . import delivery_lag as lag, delivery_lag_report as report, dispatch_early_screen as early
from .record import ROOT, digest, fingerprints, mapped, read, require, rows, write_json

REG = ROOT/'references/lc_evidence_dispatch_history_open_20261229.json'
FILES = list(dict.fromkeys([*report.FILES, *early.FILES, early.PUBLIC, REG, Path(__file__).resolve()]))
P = read(REG)
CONTROL = '2024-08'
DAYS = ('2024-03', '2024-04', '2024-07', '2024-05', '2024-06')
RULE = (1, 'near')
STEPS = (('direct', 1.), ('half', .5), ('retry', 1.))
old, local = lag.prev.old, lag.prev.support.local
book, arrival = old.b, old.a
TOL = P['absolute_tolerance']


def check_plan():
    require(P['id']==723 and P['control']==CONTROL and
            P['rule']==dict(ix=1, mode='near', depth=4, offset=0, layer=1, pairs=8) and
            tuple(P['primary'])==DAYS[:3] and tuple(P['sensitivity'])==DAYS[3:] and
            sorted(DAYS)==early.DATES and CONTROL==lag.DAYS[0], 'Registered extension only')


def observation(day, data, plans, targets):
    """Only pre-announcement balances, earlier plan, previous price and announced plan."""
    require(day in (*DAYS, CONTROL), 'Fixed comparison dates')
    m, prev = (early.curve.src.shift(day, n) for n in (-2, -1))
    target, opening, quote = targets[day], data[m], data[prev]
    first, new = plans[prev], plans[day]
    note = P['sensitivity'].get(day, 'first_post_expansion_opening' if day=='2024-07' else '')
    require(target['sample_note']==note and target['group']==('frozen' if day==CONTROL else 'candidate')
            and (target['opening_month'], target['root'])==(m, prev), 'Sample and root')
    for issue, prior in ((first, plans[m]), (new, first)):
        require(issue['plan_time']==prior['release'] and issue['plan_url']==prior['url']
                and issue['prior_matches_previous']=='1' and float(issue['prior'])==float(prior['actual']),
                'Two survey issues and the realized denominators as published')
    require(first['plan_url']!=new['plan_url'] and first['plan_time']==target['q_release']
            and new['plan_time']==target['deadline'] and
            max(opening['conservative_day'], first['plan_time'][:10], quote['day'])<new['plan_time'][:10]
            and quote['contract']==early.curve.name(day, 0), 'Earlier opening and target expiry')
    positive = lag.prev.support.inputs.positive
    q = positive(first['prior'])
    cover, ratio = positive(opening['mysteel'])/q, positive(first['plan'])/q
    signal = [log(positive(new['plan'])/positive(new['prior'])),
              log(positive(quote['close'])/positive(quote['spot']))]
    local.diff.close([cover, *signal], list(map(float, (
        target['opening'], target['plan_log'], quote['basis']))), TOL['signals'], 'Joint ratios')
    return dict(day=day, month=m, cover=cover, ratio=ratio, signal=signal, note=note)


def inputs(study, edition):
    check_plan()
    require(edition in ('A', 'B') and not study.resolve().is_relative_to(ROOT), 'Private source')
    folder = study/'Agent/联合窗口补采_20261228'/('verified'+edition)
    require(digest(folder/'hashes.json')==P['joint_hashes_sha256'], 'Signed observation files')
    public = read(early.PUBLIC)
    early.verify(public)
    require(early.screen(study, folder)==public['checks'] and
            all(r['earlier'] and r['current'] and r['timing'] for r in public['checks']), '#720 clock')
    data = [mapped(rows(folder/k, read(folder/'hashes.json')[k]), 'month')
            for k in ('core.csv', 'steel_plan.csv', 'targets.csv')]
    return {d: observation(d, *data) for d in (CONTROL, *DAYS)}


def proposal(t, signal, values):
    require(len(values)==8, 'Do not pool missing pairs')
    mean, jac = (np.mean([row['1'][name] for row in values], axis=0) for name in ('level', 'J'))
    gap = np.asarray(signal)-mean
    m = t.m
    rho, cost = m.p.shock_persistence[:2]
    a, b = m.primitive[:2]
    radius = [(rho*m.now+m.later)*a, cost*b]
    local.diff.close(radius, lag.prev.verify.bounds(t)*np.array([1.-rho, 1.-cost]),
                     1.e-12, 'Original one-lag radius')
    response = lag.prev.support.box.inspect(jac, gap, radius)
    return dict(unchanged=mean.tolist(), slope=jac.tolist(), radii=radius,
                gap=gap.tolist(), response=response, delta=response['nearest']['control'])


def retain(path, value, create):
    if create and not path.exists():
        write_json(path, value)
    require(read(path)==value, 'Immutable '+path.name)
    return digest(path)


def base_path(study):
    return study/'交付与存量_20261226'


def control(study, dest, obs, verify):
    """Use the original #489 certificate and repeat #544, then compare all eight #571 inputs."""
    ed = 'B' if verify else 'A'
    base = base_path(study)
    t, info, news, src, indices, stamp = old.system(study, base, *RULE, ed)
    _, reference, seal, _, terms = lag.prepare(base, *RULE, ed)
    sealed, _ = report.attest(base/'前期载荷571', *RULE, seal)
    path = dest/CONTROL/'old544'
    m = obs['month']
    rows557, receipts, peaks = [], [], []
    for k in range(8):
        event, tree = old.process(t, src, info, news, indices, stamp, path, m, k,
                                  'verify' if verify else 'resume')
        require(tree is not None, 'Control failed #544')
        key, x, v = reference(CONTROL, k)
        folder = lag.prev.path(base/'前期载荷571', *RULE, k%4)/CONTROL/f'pair{k}'
        require(sealed[CONTROL,k]['passed'] and sealed[CONTROL,k]['receipt']==digest(folder/'audit.json')
                and read(folder/'audit.json')['key']==key and
                (key['month'],key['day'],key['layer'],key['sign'])==(m,CONTROL,1,2*k+1)
                and key['cover']==obs['cover'] and key['ratio']==obs['ratio'], 'Original #571 key')
        peaks.append(max(float(np.max(abs(a-b))) for a,b in zip([*x,*v], [*tree[0],*tree[1]], strict=True)))
        require(peaks[-1]<=TOL['states_controls'], 'Historical controls and transitions')
        out = path/f'projection{k}.json'
        # The independent replay recomputes every tangent, including a resumed prefix.
        item = local.projection(t, *tree, [1]) if verify or not out.exists() else read(out)
        receipts.append(dict(event=event, projection=retain(out, item, not verify),
                             original=sealed[CONTROL,k]['receipt']))
        rows557.append(item)
    term = proposal(t, obs['signal'], rows557)
    benchmark = terms[CONTROL]
    local.diff.close(obs['signal'], benchmark['request'], TOL['signals'], 'Earlier survey and quote')
    for name in ('unchanged', 'slope', 'radii'):
        local.diff.close(term[name], benchmark[name], TOL['mean_J_delta'], 'Historical '+name)
    for k in range(8):
        local.diff.close(term['delta'], reference(CONTROL,k)[0]['delta'],
                         TOL['mean_J_delta'], 'Common proposal')
    return dict(pairs=receipts, result=term, peak=max(peaks))


def neutral(t, base, folder, info, goal, verify):
    """Continue from a certified neutral #480 point below the goal, on the original chain."""
    lower = [z for z in info.values() if z['where']=='book' and z['amount']<=goal]
    source = max(lower, key=lambda z:z['amount']) if lower else None
    archive = book.group(base/'交付树A', *RULE, 4)
    prior = archive/(source['path'] if source else 'base')
    current = source['amount'] if source else book.inventory_anchor(t)
    record, seed = book.read_trial(t, prior, current, 0, recheck=verify)
    require(seed is not None and current<=goal and (not source or
            (source['receipt']==digest(prior/'audit.json') and source['seed']==record['artifact'])),
            'Certified #480 neutral controls')
    chain = [digest(prior/'audit.json')]
    step = .10
    while current<goal:
        amount = min(goal, current+step)
        where = folder/'neutral'/str(len(chain))
        if not verify and not (where/'audit.json').exists():
            with old.h.speed.accelerated(t):
                book.one(t, where, amount, 0, seed, record['artifact'])
        attempt, values = book.read_trial(t, where, amount, 0, record['artifact'], verify)
        chain.append(digest(where/'audit.json'))
        if values is None:
            step = (amount-current)/2
            require(step>=.0125-1.e-12, 'Unresolved neutral opening')
        else:
            seed, record, current, step = values, attempt, amount, .10
    return seed, record['artifact'], chain


def solve_pair(t, folder, obs, k, seed, prior, verify):
    """Both signs must pass. Retain direct, half and retry in the original order."""
    sign, cover = 2*k+1, obs['cover']
    logs = []
    for stage in (489, 544):
        for label, scale in STEPS:
            path = folder/f'pair{k}'/str(stage)/label
            create = not verify and not (path/'audit.json').exists()
            if stage==489:
                if create:
                    with old.h.speed.accelerated(t):
                        arrival.one(t, path, cover, sign, scale, seed, prior)
                rec, value = arrival.load(t, path, cover, sign, scale, prior, verify)
            else:
                ratio = obs['ratio'] if scale==1. else .5*(1.+obs['ratio'])
                key = dict(day=obs['day'], month=obs['month'], sign=sign, attempt=label,
                           cover=cover, ratio=ratio, previous=prior, **t.stamp)
                if create:
                    old.solve(t, path, key, seed)
                rec, tree = old.load(t, path, key, verify)
                value = tree[1] if tree else None
            logs.append(dict(stage=stage, label=label, audit=digest(path/'audit.json'), passed=rec['passed']))
            if value is not None:
                seed, prior = value, rec['artifact']
                if scale==1.:
                    break
            else:
                require(label=='direct', 'Continuation failed, retain incomplete attempt')
        require(rec['passed'] and scale==1., 'Full scale required')
    return dict(pair=k, steps=logs, origin=prior), tree


def new_day(t, info, base, folder, obs, verify):
    seed, initial, chain = neutral(t, base, folder, info, obs['cover'], verify)
    records, levels = [], []
    for k in range(8):
        pair, tree = solve_pair(t, folder, obs, k, seed, initial, verify)
        path = folder/f'pair{k}'/'tangent.json'
        row = local.projection(t, *tree, [1]) if verify or not path.exists() else read(path)
        pair['projection'] = retain(path, row, not verify)
        records.append(pair)
        levels.append(row)
        print('pair', obs['day'], k, datetime.now().isoformat(), flush=True)
    return dict(neutral=chain, pairs=records, result=proposal(t, obs['signal'], levels))


def seal(data, source, obs, control_receipt):
    return dict(id=723, source=source, observation=obs, control=control_receipt, **data)


def run(study, dest, verify=False, days=DAYS):
    require(not dest.resolve().is_relative_to(ROOT) and dest.resolve().is_relative_to(study.resolve()),
            'Private destination')
    source = early.canonical(fingerprints(FILES))
    ed = 'B' if verify else 'A'
    data = inputs(study, ed)
    require(data==inputs(study, 'A' if verify else 'B'), 'Both observation archives')
    path = dest/CONTROL/'index.json'
    result = control(study, dest, data[CONTROL], verify)
    witness = retain(path, seal(result, source, data[CONTROL], None), not verify)
    print('control', ed, CONTROL, len(result['pairs']), result['peak'], flush=True)
    if verify:
        retain(path.with_name('review.json'), dict(edition='B', first=witness), True)
    if days:
        base = base_path(study)
        t, info = arrival.setup(study, base, ed, *RULE)
        t.stamp = dict(id=723, ix=1, mode='near', origin=t.origin, policy=t.artifact,
                       registration=source, leaf=old.h.certificate(t, base))
        for day in days:
            require(day in DAYS, 'Candidate month only')
            body = new_day(t, info, base, dest/day, data[day], verify)
            require(source==early.canonical(fingerprints(FILES)), 'Fixed registration and sources')
            token = retain(dest/day/'index.json', seal(body, source, data[day], witness), not verify)
            if verify:
                retain(dest/day/'review.json', dict(edition='B', first=token), True)
            print('complete', ed, day, len(body['pairs']), datetime.now().isoformat(), flush=True)


def prepare(study, dest, day, edition='A'):
    """Return t, source(k)->(key,x,v). Both editions can read a completed A day."""
    require(day in DAYS and not dest.resolve().is_relative_to(ROOT)
            and dest.resolve().is_relative_to(study.resolve()), 'Private dated input')
    data = inputs(study, edition)
    stamp = fingerprints(FILES)
    source_hash = early.canonical(stamp)
    index = dest/day/'index.json'
    control_file = dest/CONTROL/'index.json'
    item, anchor = read(index), read(control_file)
    require(anchor['source']==item['source']==source_hash and anchor['observation']==data[CONTROL]
            and anchor['peak']<=TOL['states_controls'] and len(anchor['pairs'])==8
            and item['control']==digest(control_file) and item['observation']==data[day]
            and [p['pair'] for p in item['pairs']]==list(range(8)), 'Authenticated extension')
    t, _ = book.construct(study, edition, *RULE, 4)
    obs = data[day]
    levels = []
    for k, row in enumerate(item['pairs']):
        path = dest/day/f'pair{k}'/'tangent.json'
        require(digest(path)==row['projection'], 'Immutable tangent')
        levels.append(read(path))
    result = proposal(t, obs['signal'], levels)
    require(result==item['result'], 'Equal-weight one-lag proposal')
    receipt = digest(index)

    def source(k):
        require(type(k) is int and 0<=k<8, 'Pair in fixed order')
        row = item['pairs'][k]
        steps = row['steps']
        for step in steps:
            path = dest/day/f'pair{k}'/str(step['stage'])/step['label']
            require(digest(path/'audit.json')==step['audit'], 'Retained attempt')
        require(steps[-1]['stage']==544 and steps[-1]['label'] in ('direct','retry')
                and steps[-1]['passed'], 'Full #544 controls only')
        prior = read(path/'audit.json')['key']
        key = dict(id=571, ix=1, mode='near', month=obs['month'], day=day, layer=1,
                   sign=2*k+1, cover=obs['cover'], ratio=obs['ratio'], delta=result['delta'],
                   origin=row['origin'], local=receipt, sha256_lf=stamp)
        require(prior['registration']==source_hash and prior['origin']==t.origin
                and prior['policy']==t.artifact and prior['attempt']==steps[-1]['label']
                and all(prior[n]==key[n] for n in ('ix','mode','day','month','sign','cover','ratio')),
                'Same control source and state')
        rec, tree = old.load(t, path, prior, False)
        require(tree is not None and rec['artifact']==row['origin'], 'Verified original #544 tree')
        lag.prev.identity(t, tree[0][0][0], lag.prev.root(t, key, 1.), key['delta'])
        return key, *tree

    return t, source


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--study', type=Path, required=True)
    parser.add_argument('--dest', type=Path, required=True)
    parser.add_argument('--verify', action='store_true')
    parser.add_argument('--days', nargs='*', choices=DAYS, default=DAYS)
    run(**vars(parser.parse_args()))
