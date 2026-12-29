"""#876. Post-hoc influence audit on a fixed calendar, without changing any scores."""
import argparse
from itertools import combinations
from pathlib import Path

import numpy as np

from . import dispatch_industry_stock_moment as source
from .record import ROOT, VERIFY, read, require, digest, fingerprints

REG = ROOT/'references/lc_evidence_dispatch_industry_cov_bound_20261229.json'
PUBLIC = VERIFY/REG.name
FILES = list(dict.fromkeys([*source.FILES, source.PUBLIC, REG, Path(__file__).resolve(),
                             ROOT/'tests/test_lc_dispatch_industry_cov_bound.py']))
basis = source.stock.basis
DATES = source.c.DATES
MARKS = ('spot', 'close_common', 'settle_common')
STATES = ('higher', 'lower', 'bracketed', 'unresolved')
CELLS = 16
PAD = 1.e-10
TOTALS = {'one_change':22, 'two_changes':231, 'one_level':24}
CASES = {'full':(), 'jan_change':('2026-01',), 'jan_level':('2026-01','2026-02')}


def signature():
    require(read(REG)['id']==876 and len(DATES)==22 and source.X[:3]==MARKS
            and source.Y[0]=='plant' and source.c.BAND==.01, 'Fixed influence audit')
    return basis.canonical(fingerprints(FILES))


def omissions():
    # Construct endpoints from the two ends of each increment. A missing change
    # does not delete either endpoint if an adjacent recorded change uses it.
    dates = tuple(map(source.c._calendar_date, DATES))
    levels = sorted(set(dates).union(t-1 for t in dates))
    level_groups = [tuple(d for d,t in zip(DATES,dates,strict=True) if t-1<=s<=t)
                    for s in levels]
    require(len(level_groups)==24 and sum(map(len,level_groups))==44
            and level_groups[levels.index(source.c._calendar_date('2026-01'))]==CASES['jan_level'],
            'Each reading touches one or two changes')
    return dict(one_change=list(combinations(DATES,1)), two_changes=list(combinations(DATES,2)),
                one_level=level_groups)


def bound(blocks, dates, k=8):
    """Enclose every population covariance and retain extrema among feasible paths."""
    n = len(dates)
    require(len(blocks)==n>=2 and all(b.shape in ((k*k,2),(k**3,2))
            and np.isfinite(b).all() for b in blocks), 'Complete sibling blocks')
    center = np.mean([b.mean(0) for b in blocks],axis=0)
    centered = [(b-center).T for b in blocks]
    attained = []

    def upper(sign):
        # 4 Cov(x,y) = 4 E(xy) + [E(x-y)]² - [E(x+y)]².
        # The last term is nonpositive. For a cell center q and width h,
        # [E(x-y)]² <= 2q E(x-y)-q²+h²/4 when the mean lies in that cell.
        # Independent monthly extrema cover the shared mean's entire range.
        diff = [x-sign*y for x,y in centered]
        cross = [4*sign*x*y for x,y in centered]
        lo = np.mean([a.min() for a in diff])
        hi = np.mean([a.max() for a in diff])
        h = (hi-lo)/CELLS
        top = -np.inf
        for cell in range(CELLS):
            q = lo+(cell+.5)*h
            values = [v+2*q*z for v,z in zip(cross,diff,strict=True)]
            value,ids = source.reach.calendar_max(values,dates,k)
            top = max(top,value/n-q*q)
            x,y = np.array([b[i] for b,i in zip(blocks,ids,strict=True)]).T
            attained.append(source.covariance(x,y))
        return float((top+h*h/4)/4+PAD)

    hi,lo = upper(1),-upper(-1)
    require(lo<=min(attained)<=max(attained)<=hi,'Every sampled calendar path respects both bounds')
    return dict(lower=lo,upper=hi,attained_low=min(attained),attained_high=max(attained))


def classify(actual,limits):
    if actual>limits['upper']:
        return 'higher'
    if actual<limits['lower']:
        return 'lower'
    if limits['attained_low']<=actual<=limits['attained_high']:
        return 'bracketed'
    return 'unresolved'


def inputs(lab,ed):
    folder = lab/'夜间_20261229'/'同码现货'
    require(ed in ('A','B') and folder.resolve()==folder and not folder.is_relative_to(ROOT),
            'Authorized private rows')
    p = folder/f'rows{ed}.json'
    require(digest(p)==read(source.spot.PUBLIC)['private'],'Signed #873 physical and financial rows')
    raw = read(p)
    require(tuple(raw)==DATES, 'Frozen 22 dates')
    model,market = {},{}
    for d,r in raw.items():
        z = np.asarray(r['model'],float)
        a,b = (np.asarray(r['actual'][key],float) for key in source.spot.MARKS)
        require(z.shape==(512 if d=='2026-03' else 64,6) and a.shape==b.shape==(6,)
                and np.isfinite(z).all() and np.isfinite([a,b]).all()
                and np.array_equal(a[:3],b[:3]),'Same physical observations and full D support')
        # Original archive order p,Q,I,B,near,far. Use a single physical I per date.
        model[d] = np.column_stack((z[:,0],z[:,4:].mean(1),z[:,2]))
        market[d] = [a[0],a[4:].mean(),b[4:].mean(),a[2]]
    return market,model


def evaluate(market,model,skip):
    days = [d for d in DATES if d not in skip]
    dates = [source.c._calendar_date(d) for d in days]
    actual = np.asarray([market[d] for d in days])
    limits = [bound([model[d][:,[i,2]] for d in days],dates) for i in (0,1)]
    result = {}
    for j,key in enumerate(MARKS):
        observed = source.covariance(actual[:,j],actual[:,3])
        box = limits[int(j>0)]
        result[key] = dict(observed=observed,status=classify(observed,box),**box)
    return dict(n=len(days),values=result)


def compute(lab,ed):
    code = signature()
    market,model = inputs(lab,ed)
    groups = omissions()
    # Every level case coincides with one change subset. Reuse its two-sided
    # certificate, but never count these overlapping cases as new observations.
    cache = {():evaluate(market,model,())}
    results = {}
    for name,omits in groups.items():
        counts = {key:dict.fromkeys(STATES,0) for key in MARKS}
        for skip in omits:
            if skip not in cache:
                cache[skip] = evaluate(market,model,skip)
            for key,item in cache[skip]['values'].items():
                counts[key][item['status']] += 1
        results[name] = dict(n=len(omits),counts=counts)
    require(len(cache)==254,'One full, 22 single and 231 double change sets')
    old = read(source.PUBLIC)['windows']['all_22']['data']['values']
    for key in MARKS:
        for group,field in [('one_change','omit_one'),('two_changes','omit_two')]:
            vals = [cache[s]['values'][key]['observed'] for s in groups[group]]
            source.c._same([len(vals),sum(x>0 for x in vals),min(vals),max(vals)],
                           old[key][field][0],'Same prior omission statistics')
    detail = [{'skip':list(k),**v} for k,v in cache.items()]
    row = dict(id=876,code=code,prior=digest(source.PUBLIC,True),cells=CELLS,pad=PAD,
               private=basis.canonical(detail),groups=results,
               cases={name:cache[skip] for name,skip in CASES.items()})
    return dict(row,sha=basis.canonical(row))


def verify(r):
    source.spot.verify(read(source.spot.PUBLIC))
    parent = read(source.PUBLIC)
    source.verify(parent)
    require(r['id']==876 and r['code']==signature() and r['prior']==digest(source.PUBLIC,True)
            and r['cells']==CELLS and r['pad']==PAD and len(bytes.fromhex(r['private']))==32
            and r['sha']==basis.canonical({k:v for k,v in r.items() if k!='sha'})
            and r['groups'].keys()==TOTALS.keys() and r['cases'].keys()==CASES.keys(),
            'Frozen sources, private replay digest and public receipt')
    for name,total in TOTALS.items():
        item = r['groups'][name]
        require(item['n']==total and item['counts'].keys()==set(MARKS),'Complete decisions')
        for counts in item['counts'].values():
            require(counts.keys()==set(STATES) and all(type(v) is int and v>=0 for v in counts.values())
                    and sum(counts.values())==total,'Mutually exclusive cases')
    for name,skip in CASES.items():
        case = r['cases'][name]
        require(case['n']==22-len(skip) and case['values'].keys()==set(MARKS),'Unchanged case calendar')
        for key,x in case['values'].items():
            fields = ('lower','attained_low','attained_high','upper')
            seq = [x[k] for k in fields]
            require(np.isfinite(seq+[x['observed']]).all() and seq==sorted(seq)
                    and classify(x['observed'],x)==x['status'],'Two-sided decision and attained values')
            if key=='settle_common':
                require(all(x[k]==case['values']['close_common'][k] for k in fields),
                        'One D support for both marks')
            if not skip:
                old = parent['windows']['all_22']['data']['values'][key]['covariance'][0]
                source.c._same(x['observed'],old,'Original full covariance')
            else:
                group = 'one_change' if len(skip)==1 else 'two_changes'
                require(r['groups'][group]['counts'][key][x['status']]>0,'January retained in its group')
    return r['groups']


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--lab', type=lambda path:Path(path).resolve())
    p.add_argument('--publish',action='store_true')
    args = p.parse_args()
    require(args.lab or not args.publish,'Publication requires both authorized inputs')
    if args.lab:
        receipt,other = [compute(args.lab,ed) for ed in ('A','B')]
        require(receipt==other,'Identical A/B decisions, witnesses and fingerprints')
    else:
        receipt = read(PUBLIC)
    print(verify(receipt))
    if args.publish:
        basis.seal(PUBLIC,receipt)
