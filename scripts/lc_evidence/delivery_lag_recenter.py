"""#589. Separate the mean of the model price component from its time variation."""
import argparse
import json
from pathlib import Path

import numpy as np

from . import delivery_lag_components as cmp
from .record import ROOT, read, require, check_hashes, fingerprints, digest

REG = ROOT/'references/lc_evidence_delivery_lag_recenter_20261226.json'
PUBLIC = ROOT/'docs/validation/lc_evidence_delivery_lag_recenter_20261226.json'
FILES = list(dict.fromkeys([*cmp.FILES,cmp.PUBLIC,REG,Path(__file__).resolve()]))
timing = cmp.base.timing
DAYS = cmp.base.DAYS
METHODS = ('unchanged','hindsight','printed','safe')
WINDOWS = {'all_targets':22,'before_quote':6}


def prior(clock, dates, style):
    require(style in ('printed','safe') and set(clock)==set(dates) and
            dates==sorted(set(dates)), 'One registered clock per target in calendar order')
    def available(old,new):
        cutoff = clock[new]['d0']
        return (clock[old]['score']<cutoff and
                timing.complete_status([clock[old][style][k] for k in timing.FIT],cutoff)=='before')
    result = np.array([[available(old,new) for old in dates] for new in dates],dtype=bool)
    require(not np.triu(result).any(), 'No lookahead or common price reference')
    return result


def correct(prediction, mask):
    z = np.asarray(prediction)
    require(z.ndim==1 and np.isfinite(z).all() and mask.shape==(len(z),len(z))
            and mask.dtype.kind=='b' and not np.triu(mask).any(), 'Past model changes only')
    return np.asarray([v-float(z[row].mean()) if row.any() else v
                       for v,row in zip(z,mask,strict=True)])


def diagnose(data, clocks, early):
    require(np.all(~clocks['safe'] | clocks['printed']), 'Verified dates cannot arrive earlier')
    measured = data['observed'][:,1]
    result = {}
    for name in cmp.cov.MODELS:
        model = data[name][:,1]
        out = {}
        corrections = {key:correct(model,z) for key,z in clocks.items()}
        for label,keep in [('all_targets',np.ones(22,dtype=bool)),('before_quote',early)]:
            y,x = measured[keep],model[keep]
            require(len(y)==WINDOWS[label] and abs(float((x*y).mean()-x.mean()*y.mean())
                    -cmp.cov.covariance(x,y))<=cmp.EPS, 'Centered and uncentered projections')
            arms = dict(unchanged=x,hindsight=x-x.mean(),
                        **{key:c[keep] for key,c in corrections.items()})
            scores = {k:cmp.incremental(y,v) for k,v in arms.items()}
            r = scores['unchanged']
            require(r['centered']==scores['hindsight']['cross'], 'Remove intercept only')
            out[label] = dict(n=len(y),mean_model=cmp.direction(x.mean()),mean_actual=cmp.direction(y.mean()),
                              mean_product=cmp.direction(x.mean()*y.mean()),
                              active={key:int(z[keep].any(1).sum()) for key,z in clocks.items()},
                              projections=scores)
        result[name] = out
    return result


def validate(row,source):
    require(set(row)==set(cmp.cov.MODELS),'Paired original and one-lag histories')
    for arm,x in row.items():
        require(set(x)==set(WINDOWS),'Two window definitions')
        for k,n in WINDOWS.items():
            z=x[k]
            require(set(z)=={'n','mean_model','mean_actual','mean_product','active','projections'}
                    and z['n']==n and all(z[q] in cmp.cov.SIGNS for q in ('mean_model','mean_actual','mean_product'))
                    and set(z['active'])=={'printed','safe'} and all(type(v) is int for v in z['active'].values())
                    and 0<=z['active']['safe']<=z['active']['printed']<=n,'Same windows and dated inputs')
            p = z['projections']
            require(set(p)==set(METHODS) and p['unchanged']==source[arm][k]['residuals']['relative']
                    and p['unchanged']['centered']==p['hindsight']['cross'],'Baseline and hindsight anchor')
            for q in p.values():
                cmp.directions(q,cmp.METRICS)
                require(q['cross']!='negative' or q['gain']=='negative','Negative projection and error')
            for style,a in z['active'].items():
                require(a or p[style]==p['unchanged'],'No-history case uses original change')


def portable(q):
    check_hashes(q,FILES)
    original = read(cmp.PUBLIC)
    cmp.portable(original)
    require(set(q)=={'id','sha256_lf','groups'} and q['id']==read(REG)['id']==589 and
            set(q['groups'])==set(original['groups']), 'Four original rules')
    cmp.base.lag.validate_counts(q['groups'])
    for label,v in q['groups'].items():
        validate(v,original['groups'][label])


def release(base):
    root = Path(base).resolve()
    require(not root.is_relative_to(ROOT),'Keep the survey outside Git')
    proof = fingerprints(FILES)
    clock = timing.snapshot(root.parent)
    flags = {d:timing.fit_status(r)=='before' for d,r in clock.items()}
    links = [cmp.base.calendar.clock_read(root.parent,v)[0] for v in 'AB']
    require(links[0]==links[1],'Common A/B exposure map')
    masks = cmp.base.masks(links[0],flags)
    selection = {k:prior(clock,DAYS,k) for k in ('printed','safe')}
    prior_data = read(cmp.PUBLIC)
    parent = read(cmp.base.PUBLIC)
    groups = {}
    for label,ref in prior_data['groups'].items():
        pair = [root/'载荷核查572'/label/edition/'audit.json' for edition in 'AB']
        pins = [digest(p) for p in pair]
        a,b = map(read,pair)
        check_hashes(a,cmp.base.lag.FILES)
        require(a==b and not pair[0].samefile(pair[1]) and a['scored']['policy']==label
                and cmp.cov.summarize(a['scored'],masks)==parent['groups'][label]['covariance'],
                'Original #580 cross-month decomposition')
        panels = cmp.cov.panels(a['scored'])
        require(cmp.evaluate(panels,masks)==ref and pins==[digest(p) for p in pair],
                'Reproduce the signed unadjusted tests')
        groups[label]=diagnose(panels,selection,masks['before_quote'][0])
    result = dict(id=589,sha256_lf=proof,groups=groups)
    portable(result)
    return result


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--base',type=Path)
    cli.add_argument('--check',action='store_true')
    args = cli.parse_args()
    require(args.base or args.check,'Authorized archive or portable check required')
    q = release(args.base) if args.base else read(PUBLIC)
    portable(q)
    if args.check:
        require(q==read(PUBLIC),'Stable history-only mean correction')
        print('Verified #589','authorized' if args.base else 'portable')
    else:
        print(json.dumps(q,indent=2,allow_nan=False))
