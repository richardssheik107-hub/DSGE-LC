"""#586. Which within-month quantities add to the observed plan and previous basis?"""
import argparse
from calendar import monthrange
from itertools import combinations
import json
from pathlib import Path

import numpy as np

from . import delivery_lag_diagnosis as base
from .record import ROOT, read, digest, check_hashes, require, fingerprints


REG = ROOT/'references/lc_evidence_delivery_lag_components_20261226.json'
PUBLIC = ROOT/'docs/validation/lc_evidence_delivery_lag_components_20261226.json'
cov = base.cov
FILES = list(dict.fromkeys([*base.FILES,base.PUBLIC,REG,Path(__file__).resolve()]))
KEYS = ('basis','relative','plan','execution')
PAIRS = {KEYS[j]+'_'+KEYS[k]:(j,k) for j,k in combinations(range(4),2)}
SIDES = ('relative','execution')
METRICS = ('cross','centered','gain')
CLOCK = ('monthly','per_day')
COUNTS = ('model','plan','plan_execution','actual_flip','model_flip')
SIGNS = ('covariance','observed_covariance')
EPS = cov.EPS


def day_effect(day):
    y,m = map(int,day.split('-'))
    return float(np.log(monthrange(y,m)[1]/monthrange(y-int(m==1),(m-2)%12+1)[1]))


def direction(value):
    return cov.sign(float(value),EPS)


def incremental(actual, fitted):
    """Expansion relative to a fixed zero forecast. Do not estimate a slope."""
    a,b = np.asarray(actual,dtype=float),np.asarray(fitted,dtype=float)
    require(a.ndim==1 and len(a)>=6 and a.shape==b.shape and np.isfinite([a,b]).all(),
            'Common finite outcome window')
    cross = float(a@b/len(a))
    gain = float(np.mean(a*a-(a-b)**2))
    require(abs(gain-2*cross+np.mean(b*b))<=EPS and (cross>0 or gain<=EPS),
            'A nonpositive projection precludes a positive gain')
    return dict(cross=direction(cross),centered=direction(cov.covariance(a,b)),gain=direction(gain))


def at_dates(obs, model, days):
    n = len(obs)
    require(obs.shape==model.shape==(n,4) and days.shape==(n,) and n>=6
            and np.isfinite([obs,model]).all() and np.isfinite(days).all(),'Paired four-component dates')
    p,q = cov.totals(obs)
    P,Q = cov.totals(model)
    swaps = {}
    for name, indices in PAIRS.items():
        a = model.copy()
        a[:,indices] = obs[:,indices]
        x,y = cov.totals(a)
        swaps[name] = direction(cov.covariance(x,y))
    require(swaps['basis_relative']==direction(cov.covariance(p,Q)) and
            swaps['plan_execution']==direction(cov.covariance(P,q)), 'Whole-axis replacements')
    tail = {name:incremental(obs[:,j],model[:,j]) for name,j in zip(SIDES,(1,3),strict=True)}
    require(swaps['basis_plan']==direction(cov.covariance(obs[:,0]+model[:,1],obs[:,2]+model[:,3])),
            'Observed conditioning targets and model residuals only')
    def matches(x,y):
        return sum(int(direction(u)==direction(v)) for u,v in zip(x,y,strict=True))
    actual = q-days
    planned = obs[:,2]-days
    require(np.max(abs(actual-planned-obs[:,3]))<=EPS and
            np.max(abs((Q-days)-(model[:,2]-days)-model[:,3]))<=EPS and
            np.max(abs(actual-(Q-days)-(q-Q)))<=EPS, 'Calendar cancels in execution and level-growth errors')
    clock = {}
    for label,shift in zip(CLOCK,(np.zeros(n),days),strict=True):
        y,Y = q-shift,Q-shift
        g = obs[:,2]-shift
        clock[label] = dict(model=matches(y,Y),plan=matches(y,g),
                            plan_execution=matches(y,g+model[:,3]),
                            actual_flip=n-matches(y,q),model_flip=n-matches(Y,Q),
                            observed_covariance=direction(cov.covariance(p,y)),
                            covariance=direction(cov.covariance(P,Y)))
    return dict(months=n,swaps=swaps,residuals=tail,clock=clock)


def group(scores):
    def counts(values):
        return {k:values.count(k) for k in cov.SIGNS}
    return dict(panels=len(scores),swaps={k:counts([z['swaps'][k] for z in scores]) for k in PAIRS},
                residuals={k:{f:counts([z['residuals'][k][f] for z in scores])
                              for f in METRICS} for k in SIDES},
                daily={k:counts([z['clock']['per_day'][k] for z in scores]) for k in SIGNS})


def evaluate(data,masks):
    measured = data['observed']
    days = np.array(list(map(day_effect,base.DAYS)))
    result = {}
    for name in cov.MODELS:
        def score(keep):
            return at_dates(measured[keep],data[name][keep],days[keep])
        result[name] = dict(all_targets=score(np.ones(22,dtype=bool)),
                            before_quote=score(masks['before_quote'][0]),
                            **{k:group([score(a) for a in masks[k]]) for k in ('target','announcement')})
    return result


def directions(rows,names):
    require(set(rows)==set(names) and all(x in cov.SIGNS for x in rows.values()),'Signed comparisons only')


def validate(row,n):
    require(set(row)=={'months','swaps','residuals','clock'} and row['months']==n
            and set(row['residuals'])==set(SIDES) and set(row['clock'])==set(CLOCK),
            'Complete two-dimensional clock')
    directions(row['swaps'],PAIRS)
    for z in row['residuals'].values():
        directions(z,METRICS)
        require(z['gain']!='positive' or z['cross']!='negative','Projection identity')
    for label,r in row['clock'].items():
        require(set(r)==set(COUNTS+SIGNS) and all(type(r[k]) is int and 0<=r[k]<=n for k in COUNTS)
                and (label!='monthly' or r['actual_flip']==r['model_flip']==0),'Exact calendar and counts')
        directions({k:r[k] for k in SIGNS},SIGNS)


def verify_group(row,n):
    require(set(row)=={'panels','swaps','residuals','daily'} and row['panels']==n and
            set(row['swaps'])==set(PAIRS) and set(row['daily'])==set(SIGNS)
            and set(row['residuals'])==set(SIDES) and
            all(set(v)==set(METRICS) for v in row['residuals'].values()),'All component pairs retained')
    for group_row in [row['swaps'],row['daily'],*row['residuals'].values()]:
        for z in group_row.values():
            base.frequencies(z,cov.SIGNS,n)


def portable(q):
    check_hashes(q,FILES)
    link = read(base.PUBLIC)
    base.portable(link)
    ref = read(base.lag.PUBLIC)
    require(q['id']==read(REG)['id']==586 and set(q)=={'id','groups','sha256_lf'}
            and set(q['groups'])==set(link['groups']),'All four matched comparisons')
    base.lag.validate_counts(q['groups'])
    for key,arms in q['groups'].items():
        earlier = link['groups'][key]
        require(earlier is not None and set(arms)==set(cov.MODELS), 'Need all original observations')
        for name,r in arms.items():
            require(set(r)=={'all_targets','before_quote','target','announcement'},'Every exposure screen')
            validate(r['all_targets'],22)
            validate(r['before_quote'],6)
            for k,n in [('target',22),('announcement',21)]:
                verify_group(r[k],n)
            monthly = r['all_targets']['clock']['monthly']
            signed = earlier['covariance']['whole_window']['covariance']
            source = ref['groups'][key]['market']['arms']
            def hits(arm):
                return source[arm]['scopes']['steel']['direction_hits']['output']
            require(monthly['model']==hits(name) and monthly['plan']==hits('same_information')
                    and monthly['observed_covariance']==signed['observed'] and
                    monthly['covariance']==signed[name], 'Same untransformed #572 and #580 checks')


def release(directory):
    root = Path(directory).resolve()
    require(not root.is_relative_to(ROOT), 'Separate private archive')
    proof = fingerprints(FILES)
    prior = read(base.PUBLIC)
    base.portable(prior)
    full = read(base.lag.PUBLIC)
    a,b = [base.calendar.clock_read(root.parent,v)[0] for v in 'AB']
    require(a==b,'Identical survey links')
    masks = base.masks(a,base.timing.private_flags(root.parent))
    groups = {}
    for key,ref in prior['groups'].items():
        paths = [root/'载荷核查572'/key/v/'audit.json' for v in 'AB']
        require(not paths[0].samefile(paths[1]) and all(p.resolve().is_relative_to(root) for p in paths),
                'Separate receipts')
        stamps = [digest(p) for p in paths]
        first,second = map(read,paths)
        check_hashes(first,base.lag.FILES)
        require(first==second and base.lag.projection(first)==full['groups'][key]
                and first['scored']['policy']==key and ref is not None
                and cov.summarize(first['scored'],masks)==ref['covariance'],'Same #580 inputs and summaries')
        groups[key] = evaluate(cov.panels(first['scored']),masks)
        require(stamps==[digest(p) for p in paths],'Stable private receipts')
    q = dict(id=586,sha256_lf=proof,groups=groups)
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
        require(q==read(PUBLIC),'Stable comparison')
        print('Verified #586','authorized' if args.base else 'portable')
    else:
        print(json.dumps(q,indent=2,allow_nan=False))
