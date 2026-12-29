"""#909. Same January state through February and March, no change to D controls."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from . import (dispatch_hours_expectation as marks, dispatch_industry_newbook as ledger,
               dispatch_opening_rows as opening, dispatch_plan_tilt as plan,
               dispatch_sequence_rows as flows)
from .record import ROOT, VERIFY, digest, read, require, fingerprints, write_json

ref, spot = marks.ref, marks.spot
REG = ROOT/'references/lc_evidence_dispatch_hours_common_20261230.json'
PUBLIC = VERIFY/REG.name
FILES = list(dict.fromkeys([*marks.FILES, *ledger.FILES, *opening.FILES, *plan.FILES, *flows.FILES,
                            marks.PUBLIC, opening.PUBLIC, plan.PUBLIC, REG, Path(__file__).resolve(),
                            ROOT/'tests/test_lc_dispatch_hours_common.py']))
DAYS = ('2026-02','2026-03')
DATES = ('2026-01',*DAYS)
CODES = (('LC2603','LC2604'),('LC2604','LC2605'))
FIELDS = ('real_spot','output','plant_stock','basis','leg1','leg2','plan')
EPS, BAND, TOL = 1.e-10, .01, 1.e-8
NAMES = ('p','q','s','b','four','leg1','leg2','both','six','plan','qs','plan_qs',
         'plan_band','q_band','s_band','plan_qs_band','printed')


def signature():
    spec = read(REG)
    require(spec['id'] == 909 and tuple(spec['trees']) == DAYS and tuple(spec['dates']) == DATES
            and spec['counts_per_tree_group'] == [8,64,512] and spec['layers'] == [0,1,2]
            and tuple(spec['observables']) == FIELDS and tuple(map(tuple,spec['contracts'])) == CODES
            and (spec['rule'],spec['arm']) == ('i1_near','both')
            and spec['thresholds'] == dict(residual=TOL,comparison=EPS,band=BAND,dead=EPS)
            and spot.c.BAND == BAND and spot.move.EPS == EPS, 'Same D dates and criteria')
    return ref.canonical(fingerprints(FILES))


def match(a,b,eps=EPS):
    require(np.shape(a) == np.shape(b) and np.max(abs(np.asarray(a)-np.asarray(b))) <= eps,
            'Matched physical and price histories')


def mask(x,y,interval):
    """A plan target is the log ratio in the corresponding announcement."""
    require(x.ndim == 2 and x.shape[1] == len(FIELDS) and y.shape == (len(FIELDS),)
            and np.isfinite(x).all() and np.isfinite(y).all() and interval[0] <= y[6] <= interval[1],
            'Seven aligned observables')
    band = abs(x-y) <= BAND
    tight = band & (spot.sign(x) == spot.sign(y))
    four = tight[:,:4].all(1)
    both = band[:,4:6].all(1)
    original = spot.masks(y[:6],x[:,:6])
    require(np.array_equal(four,original['first4']) and np.array_equal(both,original['both']),
            'Original four and two-leg thresholds')
    aux = [6,1,2]
    return np.column_stack((tight[:,:4],four,band[:,4:6],both,four & both,tight[:,6],
                            tight[:,1:3].all(1),tight[:,aux].all(1),band[:,aux],band[:,aux].all(1),
                            (x[:,6]>=interval[0]-EPS) & (x[:,6]<=interval[1]+EPS)))


def hits(first,second):
    require(first.shape == (64,len(NAMES)) and second.shape == (512,len(NAMES))
            and first.dtype == second.dtype == bool, 'One realization per history')
    def count(a):
        return dict(zip(NAMES,a.sum(0).tolist(),strict=True))
    joint = np.repeat(first,8,axis=0) & second
    return dict(feb=count(first),mar=count(second),joint=count(joint),
                prefixes=int(joint[:,8].reshape(64,8).any(1).sum()))


def compare_roots(left,right,delta):
    """Require an identical inherited physical state, changing only demand history."""
    diff = left-right
    expected = np.zeros(27)
    expected[[0,23]] = delta
    require(abs(delta)>EPS and np.flatnonzero(diff).tolist() == [0,23], 'One demand component')
    match(diff,expected)


def targets(lab,ed):
    study = lab.parent.parent
    panel = spot.forecast.src.load(study,ed)
    source = lab/'夜间_20261229'/'同码现货'/f'rows{ed}.json'
    require(digest(source) == read(spot.PUBLIC)['private'], 'Signed #873 cohort')
    rows = read(source)
    data = spot.c.clock.actual_forward_quotes(lab,ed)
    levels = data['levels']['10']
    core = spot.c.clock.clock._market_rows(study,ed)[0]
    observations, intervals = [], []
    for prior,day,codes in zip(DATES[:-1],DAYS,CODES,strict=True):
        i = ref.DAYS.index(day)
        before,after = levels[prior],levels[day]
        require(tuple(a['code'] for a in before['legs'][1:]) == codes ==
                tuple(a['code'] for a in after['legs'][:2]) and
                all(levels[m]['day'] == core[m]['day'] for m in (prior,day)), 'D10 codes')
        p = panel['production']
        intervals.append(plan.announcement([p[k][i] for k in
                          ('q0','h','q1','q0_half','h_half','q1_half')]))
        obs = {}
        for label in spot.MARKS:
            def pick(row,col):
                price,why = spot.c.clock.select_quote(row,col,label)
                require(why is None and price>0., 'Original price quality')
                return price
            issues = np.array([pick(before,k) for k in (1,2)])
            exits = np.array([pick(after,k) for k in (0,1)])
            actual = panel['actual'][i].copy()
            actual[3] = np.log(exits[0]/float(core[day]['spot']))
            legs = np.log(exits/issues)-np.log(data['cpi'][day]/data['cpi'][prior])
            match(np.r_[actual,legs],rows[day]['actual'][label])
            obs[label] = np.r_[actual,legs,panel['plan'][i]]
        observations.append(obs)
    for label in spot.MARKS:
        num = spot.c.clock.select_quote(levels[DATES[2]],0,label)[0]
        den = spot.c.clock.select_quote(levels[DATES[0]],2,label)[0]
        match(observations[0][label][5]+observations[1][label][4],
              np.log(num/den)-np.log(data['cpi'][DATES[2]]/data['cpi'][DATES[0]]))
    return rows,panel,observations,intervals


def claims(t,x,v):
    first,second = [ledger.audit(t,x,v,j) for j in (1,2)]
    require(first['passed'] and second['passed'], 'Both books support the original holdings')
    for k in ('P','F','H'):
        match(first['exit'][k],second['opening'][k])
    a,b = (np.array(z['repricing']) for z in (first,second))
    match(a[:,1].repeat(8)+b[:,0],
          np.log(np.asarray(second['exit']['F']).ravel()/np.asarray(first['opening']['J']).item()))
    return a,b


def measurements(t,x,v,ed):
    raw = flows.extract(t,x,v,1)
    values = []
    for j,l in enumerate(claims(t,x,v),1):
        _,h,_,_ = plan.model_rows(t,x,v,j,ed)
        match(l,marks.decompose(v,j)['mark'])
        k = j-1
        sel = slice(None,None,8 if j == 1 else 1)
        y = np.column_stack([raw[key][sel,k] for key in flows.MARKET])
        match(np.log(raw['plan'][sel,k]/raw['prev_q'][sel,k]),np.log(h).repeat(8))
        values.append(np.column_stack((y,l,np.log(h).repeat(8))))
    # Paired addresses have identical innovations, never imposed equality of quantities.
    decisions = []
    for a,b in zip(x[:3],v[:3],strict=True):
        z = t.allocation(a,b)
        decisions.append(np.column_stack([z[k] for k in
                       ('q','plant_stock','gate_out','picked','ds','planned','raw_buy','raw_use','raw_end')]))
    return values,decisions


def tree(t,key,folder,sha,signed,ed):
    audit = read(folder/'audit.json')
    step = audit['steps'][-1]
    require(audit['passed'] and step['sha'] == sha, 'Fixed #607 terminal controls')
    x,v = ref.signed.solver.load(folder/(step['label']+'.npz'),sha)
    saved = t.s
    try:
        t.s = x[0][0].copy()
        with ref.control.model.installed(t,'both'):
            r,checks,errors = ref.check_one(t,x,v,key)
            require(checks == signed['checks'] and errors == signed['errors']
                    and ref.blocks(r).tolist() == signed['maxima'], 'Both signed #816 replays')
            data,z = measurements(t,x,v,ed)
            start = ref.original.freeze(t,x[0],key)['starts'][1]
            t.s = start.copy()
            xx = ref.control.arrival.b.states(t,v)
            for leg,a in zip(claims(t,xx,v),data,strict=True):
                match(leg,a[:,4:6])
    finally:
        t.s = saved
    return x, data, z, float(abs(r).max()), max(errors.values())


def diagnostics(models,actual,intervals):
    results = {}
    for label in spot.MARKS:
        y = [obs[label] for obs in actual]
        flags = [mask(x,a,h) for x,a,h in zip(models,y,intervals,strict=True)]
        counts = hits(*flags)
        # A conditional-mean check remains separate from branch and path counts.
        mu = models[1].mean(0)
        counts['mar_mean'] = dict(direction=(spot.sign(mu[:4]) == spot.sign(y[1][:4])).tolist(),
                                  within=(abs(mu-y[1]) <= BAND).tolist())
        results[label] = counts
    return results


def edition(lab,ed):
    study = lab.parent.parent
    base,root = study/'交付与存量_20261226',study/'交付与货权_20261227'
    history = read(lab/'rows778'/f'details{ed}.json')
    require(opening.canonical(history) == read(opening.PUBLIC)['private_sha']
            and history['timing'] == opening.clocks(study), 'Historical information dates')
    for j,d in enumerate(DAYS,1):
        clock = history['timing'][d]
        require(clock['opening_at_root']=='early' and clock['prior_after_root']==(j==2)
                and clock['target_at_prior_quote']=='late', 'No claim of contemporaneous plans')
    signed = ref.book(lab,ed)
    require(ref.canonical([signed[k] for k in ref.PAIRS]) == read(ref.PUBLIC)['reference'],
            'Complete #816 signatures')
    rows,panel,actual,intervals = targets(lab,ed)
    t,source,_ = ref.signed.solver.prepare(base,'i1_near',ed)
    rho = t.m.p.shock_persistence[0]
    require((t.m.now,t.m.later,t.m.end)==(1.,0.,0.), 'Inherited i1_near signal')
    controls = [[],[]]
    peak, balances = 0.,0.
    gaps, roots = [],[]
    for k in range(8):
        states,decisions,keys = [],[],[]
        for j,d in enumerate(DAYS,1):
            key,_,_,_ = source(d,k)
            require((key['month'],key['layer'],key['sign'],key['delta']) ==
                    ('2025-12',j,2*k+1,history['rows'][d]['joint']), 'Common survey and own history')
            home = root/'runs607/both/i1_near'/f'lane{k%4}'/d/f'pair{k}'
            x,values,z,r,w = tree(t,key,home,history['inputs'][d][k],signed[d,k],ed)
            peak, balances = max(peak,r), max(balances,w)
            keys.append(key)
            states.append(x)
            decisions.append(z)
            controls[j-1].append(values)
        a,b = keys
        require(all(a[n] == b[n] for n in ('cover','ratio','ix','mode','sign','month'))
                and a['delta'][1] == b['delta'][1], 'Unchanged scale, plan, material and program')
        delta = a['delta'][0]-b['delta'][0]
        compare_roots(states[0][0][0],states[1][0][0],delta)
        for h,(left,right) in enumerate(zip(*states,strict=True)):
            diff = left[:,[0,1,2,3,23,24]]-right[:,[0,1,2,3,23,24]]
            expected = np.zeros_like(diff)
            expected[:,[0,4]] = rho**h*delta
            match(diff,expected)
        roots.append(delta)
        gaps.append([u-v for u,v in zip(*decisions,strict=True)])
    match(roots,np.full(8,roots[0]))
    models = [[np.concatenate([z[i] for z in group]) for i in range(2)] for group in controls]
    for i,d in enumerate(DAYS):
        match(models[i][i][:,:6],rows[d]['model'])
        match(models[i][i][:,6],panel['branch_plan'][ref.DAYS.index(d)])
    by_layer = [np.concatenate([z[i] for z in gaps]) for i in range(3)]
    different = [[int(np.any(abs(z[:,a:b])>EPS,axis=1).sum()) for a,b in
                  ((0,1),(1,2),(2,3),(5,6),(6,8),(8,10),(10,12))] for z in by_layer]
    change = models[0][1]-models[1][1]
    result = dict(primary=diagnostics(models[0],actual,intervals),
                  retrospective=diagnostics(models[1],actual,intervals),
                  roots=8,signs=32,peak=peak,balances=balances,different=different,
                  march_mean_shift=change.mean(0).tolist(),march_abs_max=abs(change).max(0).tolist())
    detail = dict(inputs={d:history['inputs'][d] for d in DAYS},roots=roots,decisions=by_layer,
                  models=models,actual=actual,intervals=intervals,result=result)
    return result,detail


def release(lab):
    import json
    home = (lab/'夜间_20261229'/'二三同根').resolve()
    require(home.parent.parent == lab and not home.is_relative_to(ROOT), 'Only new private outputs')
    code = signature()
    outcomes = []
    for ed in 'AB':
        result,detail = edition(lab,ed)
        path = home/f'details{ed}.json'
        private = json.loads(json.dumps(detail,allow_nan=False,default=lambda a:a.tolist()))
        if not path.exists():
            write_json(path,private)
        require(read(path) == private, 'Sealed private file')
        outcomes.append(dict(id=909,source=code,private=digest(path),editions=2,**result))
    require(code == signature() and outcomes[0] == outcomes[1], 'Identical A and B histories')
    return outcomes[0]


def verify_counts(group):
    require(set(group)=={'feb','mar','joint','prefixes','mar_mean'},'Two months and joint support')
    for key,limit in [('feb',64),('mar',512),('joint',512)]:
        z = group[key]
        require(set(z)==set(NAMES) and all(type(n) is int and 0<=n<=limit for n in z.values()),
                'All hit counts')
        require(z['four'] <= min(z['p'],z['b'],z['qs']) and z['qs']<=min(z['s'],z['q'])
                and z['both']<=min(z['leg1'],z['leg2']) and z['six']<=min(z['both'],z['four'])
                and z['plan_qs']<=min(z['qs'],z['plan'],z['plan_qs_band'])
                and z['plan_qs_band']<=min(z[k+'_band'] for k in ('plan','s','q'))
                and all(z[k]<=z[k+'_band'] for k in ('plan','q','s')), 'Nested tests')
        if key != 'joint':
            require(all(z[k]%8==0 for k in ('plan','plan_band','printed')), 'Plan precedes realization')
    require(all(group['joint'][k] <= min(8*group['feb'][k],group['mar'][k]) for k in NAMES)
            and 0<=group['prefixes']<=group['feb']['six']
            and group['prefixes']<=group['joint']['six']<=8*group['prefixes'], 'Nested prefixes')
    means = group['mar_mean']
    require(set(means) == {'direction','within'} and len(means['direction'])==4
            and len(means['within'])==7 and all(type(i) is bool for r in means.values() for i in r),
            'Monthly classification')


def verify(doc):
    require(doc['id']==909 and doc['source']==signature() and doc['editions']==2
            and len(bytes.fromhex(doc['private']))==32 and doc['roots']==8 and doc['signs']==32
            and 0.<=doc['peak']<=TOL and 0.<=doc['balances']<=EPS,'Both signed replays')
    require(len(doc['different'])==3 and all(len(row)==7 and
            all(type(k) is int and 0<=k<=8**(1+i) for k in row)
            for i,row in enumerate(doc['different'])), 'Paired decisions by layer')
    shift,high = (np.array(doc[k]) for k in ('march_mean_shift','march_abs_max'))
    require(shift.shape==high.shape==(7,) and np.isfinite([shift,high]).all()
            and (abs(shift)<=high+EPS).all(), 'Only model shifts')
    for role in ('primary','retrospective'):
        z = doc[role]
        require(set(z)==set(spot.MARKS), 'Both price bases')
        for groups in z.values():
            verify_counts(groups)
        for when in ('feb','mar','joint'):
            require(all(z['close'][when][k]==z['settle'][when][k] for k in
                        ('p','q','s','plan','qs','plan_qs','q_band','s_band','plan_band',
                         'plan_qs_band','printed')), 'Physical outcomes invariant to quote convention')
    require(set(doc)=={'id','source','private','editions','primary','retrospective','roots','signs',
                       'peak','balances','different','march_mean_shift','march_abs_max'},
            'Aggregate-only fields')
    for label in spot.MARKS:
        for role in ('primary','retrospective'):
            group = doc[role][label]
            require(group['joint']['both']==0 and all(not group[m][k] for m in ('feb','mar')
                    for k in ('plan_band','q_band','s_band','printed')), 'No paired physical fit')
    require(doc['primary']['close']['mar']['both']==24
            and doc['retrospective']['close']['mar']['both']==0
            and doc['primary']['close']['joint']['leg1']==doc['primary']['close']['joint']['leg2']==8
            and all(set(row)=={8**(i+1)} for i,row in enumerate(doc['different'])),
            'Distinct physical responses and non-intersecting one-leg successes')
    return dict(id=909,signs=doc['signs'],peak=doc['peak'],
                joint=[doc[r]['close']['joint']['six'] for r in ('primary','retrospective')])


if __name__=='__main__':
    cli = ArgumentParser()
    cli.add_argument('--lab',type=lambda p:Path(p).resolve())
    cli.add_argument('--publish',action='store_true')
    args = cli.parse_args()
    require(args.lab or not args.publish,'Both private editions required')
    report = release(args.lab) if args.lab else read(PUBLIC)
    print(verify(report))
    if args.publish and not PUBLIC.exists():
        write_json(PUBLIC,report)
    if PUBLIC.exists():
        require(read(PUBLIC)==report, 'Exact public receipt')
