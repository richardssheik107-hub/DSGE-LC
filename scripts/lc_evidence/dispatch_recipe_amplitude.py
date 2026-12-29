"""#922. Common structural innovations on a frozen D valuation tangent."""
import argparse
from itertools import product
from pathlib import Path

import numpy as np

from . import dispatch_industry_curve_tangent as tangent
from . import dispatch_industry_reach as reach
from . import dispatch_industry_screen_curve as screen
from . import dispatch_industry_spot_leg as spots
from .record import ROOT, VERIFY, digest, fingerprints, read, require


REG = ROOT/'references/lc_evidence_dispatch_recipe_amplitude_20261230.json'
PUBLIC = VERIFY/REG.name
FILES = list(dict.fromkeys([*screen.FILES, screen.PUBLIC, *reach.FILES, reach.PUBLIC,
                            *spots.FILES, spots.PUBLIC, REG, Path(__file__).resolve(),
                            ROOT/'tests/test_lc_dispatch_recipe_amplitude.py']))
curve = tangent.price
canonical, seal = tangent.basis.canonical, tangent.basis.seal
NAMES = ('demand_sigma','ore_sigma')
STEPS = tangent.STEPS
MARKS = ('close','settle')
CORNERS = tuple(product((-1,1), repeat=2))
EPS = 1.e-12
TOL = 1.e-8


def signature():
    spec = read(REG)
    require(spec['id']==922 and tuple(spec['parameters'])==NAMES and tuple(spec['steps'])==STEPS and
            tuple(spec['marks'])==MARKS and tuple(spec['windows'])==tuple(curve.WINDOWS),
            'Registered two structural directions and unchanged natural calendar')
    return canonical(fingerprints(FILES))


def folder(lab):
    require(lab.is_absolute() and not lab.resolve().is_relative_to(ROOT), 'Licensed input directory')
    return lab/'结构续验_20261230'/'联合灵敏度'/'幅度'


def backward(costs, dates, k=8):
    """Value of future squared costs conditional on the last two letters."""
    require(len(costs)==len(dates)>0 and all(a<b for a,b in zip(dates,dates[1:])) and
            all(v.shape in ((k*k,), (k**3,)) and np.isfinite(v).all() for v in costs),
            'Complete native date costs')
    price = dict(zip(dates,costs,strict=True))
    value = np.zeros((k,k))
    for day in range(dates[-1],dates[0]-1,-1):
        row = price.get(day)
        current = 0. if row is None else row.reshape(-1,k,k)
        value = (current+value[None,:,:]).max(axis=2)
    return float(value.max())


def norms(rows, dates):
    """Upper bounds around a fixed center and an actual affine calendar witness."""
    center = np.mean([x.mean() for x in rows])
    cost = [np.square(x-center) for x in rows]
    total, witness = reach.calendar_max(cost,dates)
    cross = backward(cost,dates)
    tangent.near(total,cross,'Forward and backward calendar recursions',EPS*max(1.,total))
    selected = [float(x[i]) for x,i in zip(rows,witness,strict=True)]
    shared = float(np.sqrt(max(total,0.)/len(dates)))
    independent = float(np.sqrt(np.mean([v.max() for v in cost])))
    sd = float(np.std(selected))
    require(sd<=shared+EPS and shared<=independent+EPS,'Ordered path bounds')
    return dict(shared=shared, independent=independent, witness_sd=sd), dict(center=float(center),
                 address=witness, realized=selected, backward_gap=abs(total-cross))


def gram(rows, dates):
    """Grams for E[population variance], with shared and IID month addresses."""
    n = len(rows)
    dim = rows[0].shape[1]
    same = np.empty((dim,dim))
    for i in range(dim):
        for j in range(i,dim):
            same[i,j] = same[j,i] = curve.shared.exact([a[:,[i,j]] for a in rows],dates)
    means = np.stack([a.mean(0) for a in rows])
    across = means-means.mean(0)
    within = [(a-m).T@(a-m)/len(a) for a,m in zip(rows,means,strict=True)]
    iid = across.T@across/n+(1.-1./n)*np.mean(within,axis=0)
    return same,iid


def corner_norms(rows, dates, amount, slope_only=False):
    """Each centered norm is convex in one vector shared by all dates and branches."""
    items, witnesses = [],[]
    for signs in CORNERS:
        v = np.array([0. if slope_only else 1.,*(amount*np.asarray(signs))])
        score, panel = norms([x@v for x in rows],dates)
        items.append(score)
        witnesses.append(panel)
    return items,witnesses


def radius(rows, dates, step, observed, baseline, slope):
    """Bracket crossing of a mathematical outer bound, without a policy displacement."""
    def limit(scale):
        values,_ = corner_norms(rows,dates,step*scale)
        return max(v['shared'] for v in values)

    require(np.isfinite([step,observed,baseline,slope]).all() and step>0. and slope>=0. and
            observed>baseline+EPS, 'Positive baseline amplitude gap')
    triangle = None if slope==0. else max(0.,(observed-baseline-EPS)/slope)
    if slope==0.:
        return dict(excluded_radius=None, crossing_radius=None, bound_at_excluded=baseline,
                    bound_at_crossing=None, excluded_log_radius=None, triangle_radius=triangle)
    lo,hi = 0.,1.
    while limit(hi)+EPS<observed:
        lo,hi = hi,2.*hi
        require(hi<=2.**32,'Archive has no useful finite crossing bracket')
    for _ in range(32):
        mid = (lo+hi)/2.
        if limit(mid)+EPS<observed:
            lo = mid
        else:
            hi = mid
    low,high = limit(lo),limit(hi)
    require(low+EPS<observed<=high+EPS and triangle<=hi+1.e-7*hi,
            'Conservative crossing bracket and independent triangle lower bound')
    return dict(excluded_radius=lo,crossing_radius=hi,bound_at_excluded=low,bound_at_crossing=high,
                excluded_log_radius=step*lo,triangle_radius=triangle)


def _read(lab, ed, docs):
    signed = docs['868']
    home = tangent.folder(lab)
    paired = {day:([],[[] for _ in STEPS]) for day in curve.DATES}
    probes = {name:{str(h):[] for h in STEPS} for name in NAMES}
    for k,stamp in enumerate(signed['private']):
        lane = home/f'lane{k}'
        path = lane/f'{ed}.json'
        require(digest(path)==stamp,'Published #868 lane SHA')
        index = read(path)
        require(index['code']==signed['code'] and len(index['roster'])==22,'Original #868 lane docket')
        for day,sha in zip(curve.DATES,index['roster'],strict=True):
            p = lane/day/f'{ed}.json'
            require(digest(p)==sha,'Actual #868 signed date')
            a = read(p)
            require((a['code'],a['day'],a['lane'])==(signed['code'],day,k),'Same signed native address')
            a0 = np.asarray(a['base'],float)
            derivative = np.asarray(a['result']['analytical'],float)
            size = 64 if day=='2026-03' else 8
            require(a0.shape==(size,10) and derivative.shape==(18,size,2) and
                    np.isfinite(a0).all() and np.isfinite(derivative).all(),'Complete same-expiry directions')
            levels,blocks = paired[day]
            levels.append(a0[:,8:10])
            for j,h in enumerate(STEPS):
                rows = [2*tangent.NAMES.index(name)+j for name in NAMES]
                blocks[j].append(derivative[rows].mean(2).T)
                for name,i in zip(NAMES,rows,strict=True):
                    audit = a['result']['audit'][i]
                    require(len(audit['faces'])==len(audit['extrapolated'])==2 and
                            all(0.<=p<np.inf for p in audit['extrapolated']),'Signed endpoint diagnostics')
                    probes[name][str(h)].append((day,k,audit['faces'],audit['extrapolated']))
    price = lab/'夜间_20261229'/'曲线共变'/f'私人{ed}.json'
    confirm = lab/'夜间_20261229'/'同码现货'/f'rows{ed}.json'
    require(digest(price)==docs['860']['private'] and digest(confirm)==docs['873']['private'],
            'Signed same-expiry real marks, independently stored')
    market,quote = read(price)['markets'],read(confirm)
    require(tuple(quote)==curve.DATES and all(tuple(market[m])==curve.DATES for m in MARKS),
            'Original actual month order')
    x,y = {},{}
    for day,(legs,blocks) in paired.items():
        b = np.concatenate(legs)
        q = np.array(quote[day]['model'],float)
        tangent.near(b,q[:,-2:],'Same #873 retained address and both marks',EPS)
        x[day] = [np.column_stack((b.mean(1),np.concatenate(g))) for g in blocks]
        for m in MARKS:
            g = np.asarray(quote[day]['actual'][m],float)[-2:]
            tangent.near(g,market[m][day]['real'],'Same adjusted contract and deflator',EPS)
            y.setdefault(m,{})[day] = float(g.mean())
    require(sum(len(r[0]) for r in x.values())==1856,'No extra collateral observations')
    return x,y,probes


def qualification(probes):
    aggregate = {}
    for name,steps in probes.items():
        aggregate[name] = {}
        for h,rows in steps.items():
            faces = np.asarray([[bool(x) for x in a] for _,_,a,_ in rows],bool)
            peaks = np.asarray([a for *_,a in rows])
            require(faces.shape==peaks.shape==(176,2),'Positive and negative for every opening')
            good = peaks<=TOL
            passed = good & ~faces
            aggregate[name][h] = dict(change=faces.sum(0).tolist(), exceeds=(~good).sum(0).tolist(),
                joint=passed.sum(0).tolist(), paired=int(passed.all(1).sum()),
                worst=peaks.max(0).tolist(), globally_qualified=bool(passed.all()))
    return aggregate


def window(rows, actual, days, step):
    dates = [curve._calendar_date(d) for d in days]
    G,H = gram(rows,dates)
    base,witness = norms([r[:,0] for r in rows],dates)
    corners, corner_witness = corner_norms(rows,dates,step)
    gradients,_ = corner_norms(rows,dates,step,True)
    slope = max(z['shared'] for z in gradients)
    best = {k:max(r[k] for r in corners) for k in base}
    expectation = []
    for a,b in CORNERS:
        v = np.array([1.,a*step,b*step])
        expectation.append([float(np.sqrt(max(0.,v@M@v))) for M in (G,H)])
    bd = dict(base, expected_shared=float(np.sqrt(G[0,0])), expected_independent=float(np.sqrt(H[0,0])))
    best.update(expected_shared=max(a[0] for a in expectation),expected_independent=max(a[1] for a in expectation))
    marks = {}
    for mark,observed in actual.items():
        require(observed>base['shared']+EPS,'Original path bound below actual')
        bound = radius(rows,dates,step,observed,base['shared'],slope)
        marks[mark] = dict(observed=observed, excludes=bool(best['shared']+EPS<observed), **bound)
    private = dict(baseline=witness,corners=corner_witness,gram=G.tolist(),iid_gram=H.tolist(),
                   corners_summary=corners,expected_corners=expectation)
    return dict(n=len(days),baseline=bd,box=best,marks=marks),private


def inputs():
    sources = {'860':curve.PUBLIC,'866':reach.PUBLIC,'868':tangent.PUBLIC,
               '869':screen.PUBLIC,'873':spots.PUBLIC}
    return {k:read(p) for k,p in sources.items()},{k:digest(p) for k,p in sources.items()}


def compute(lab, ed):
    code = signature()
    docs,sha = inputs()
    require(ed in 'AB' and len(ed)==1,'Independent authorized edition')
    curve.verify(docs['860'])
    reach.verify(docs['866'])
    screen.verify(docs['869'])
    spots.verify(docs['873'])
    rows, observed, probes = _read(lab,ed,docs)
    cuts,detail = {},{}
    for label,days in curve.WINDOWS.items():
        actual = {m:float(np.std([observed[m][day] for day in days])) for m in MARKS}
        cuts[label],detail[label] = {},{}
        for j,h in enumerate(STEPS):
            answer,raw = window([rows[d][j] for d in days],actual,days,h)
            known = docs['860']['model'][label]['real']
            for key in ('shared','independent'):
                expected = known['one_draw_'+('shared' if key=='shared' else 'iid')]['sd']['common']
                tangent.near(answer['baseline']['expected_'+key],expected,'Original model expectation',EPS)
            for m in MARKS:
                tangent.near(actual[m],docs['860']['observed'][m]['matched'][label]['real']['sd']['common'],
                             'Original market dispersion',EPS)
            original = docs['866']['windows'][label]['common']
            uncentered,_,_ = reach.variation([rows[d][j][:,0] for d in days],
                                             [curve._calendar_date(d) for d in days])
            for field in ('upper','independent','witness_sd'):
                tangent.near(uncentered[field],original[field],'Original uncentered path envelope',EPS)
            cuts[label][str(h)] = answer
            detail[label][str(h)] = raw
    flags = qualification(probes)
    for name in NAMES:
        i = tangent.NAMES.index(name)*2
        require([sum(flags[name][str(h)]['change']) for h in STEPS]==docs['868']['faces'][i:i+2],
                'Same signed face census as #868')
    require(code==signature(),'Immutable source during array replay')
    raw = dict(windows=detail,probes=probes)
    excluded = all(z['excludes'] for w in cuts.values() for a in w.values() for z in a['marks'].values())
    return dict(id=922,code=code,ancestors=sha,private=canonical(raw),qualification=flags,
                windows=cuts,shape_gate='excluded' if excluded else 'unresolved'),raw


def verify(report):
    _,sha = inputs()
    require(report['id']==922 and report['code']==signature() and report['ancestors']==sha and
            len(bytes.fromhex(report['private']))==32 and set(report['windows'])==set(curve.WINDOWS) and
            set(report['qualification'])==set(NAMES),'Source-bound portable report')
    for name,steps in report['qualification'].items():
        require(set(steps)==set(map(str,STEPS)),'Both original steps')
        for a in steps.values():
            require(all(len(a[k])==2 and all(0<=x<=176 for x in a[k])
                        for k in ('change','exceeds','joint')) and
                    all(q<=176-max(c,e) for q,c,e in zip(a['joint'],a['change'],a['exceeds'],strict=True))
                    and 0<=a['paired']<=min(a['joint']) and a['globally_qualified']==(a['paired']==176)
                    and len(a['worst'])==2 and all(0.<=p<np.inf for p in a['worst']), 'Signed qualification')
    excluded = []
    for label,steps in report['windows'].items():
        require(set(steps)==set(map(str,STEPS)),'Both derivative scales per window')
        for h,a in steps.items():
            require(a['n']==len(curve.WINDOWS[label]) and set(a['marks'])==set(MARKS),'Unchanged window')
            for k in ('baseline','box'):
                b = a[k]
                require(all(0.<=v<np.inf for v in b.values()) and b['expected_shared']<=b['shared']+EPS and
                        b['expected_independent']<=b['independent']+EPS and
                        b['witness_sd']<=b['shared']+EPS and b['shared']<=b['independent']+EPS,'Bound hierarchy')
            require(a['box']['shared']>=a['baseline']['shared']-EPS,'Box includes the original parameters')
            for z in a['marks'].values():
                excluded.append(z['excludes'])
                require(z['excludes']==(a['box']['shared']+EPS<z['observed']) and z['observed']>0. and
                        z['bound_at_excluded']+EPS<z['observed'],'Observed dispersion versus path bound')
                lo,hi = z['excluded_radius'],z['crossing_radius']
                if lo is not None:
                    require(0.<=lo<=hi and hi-lo<=1.e-8*max(1.,hi) and
                            z['excluded_log_radius']==float(h)*lo and z['observed']<=z['bound_at_crossing']+EPS,
                            'Necessary tangent radius is not a sufficient radius')
    require(report['shape_gate']==('excluded' if all(excluded) else 'unresolved'),'Common dispersion gate')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--lab',type=lambda s:Path(s).resolve())
    p.add_argument('--edition',choices=('A','B'))
    p.add_argument('--publish',action='store_true')
    a = p.parse_args()
    if a.edition:
        require(a.lab and not a.publish,'Produce one licensed replay at a time')
        report,raw = compute(a.lab,a.edition)
        home = folder(a.lab)
        home.mkdir(parents=True,exist_ok=True)
        seal(home/f'{a.edition}.json',dict(report=report,detail=raw))
    elif a.lab:
        home = folder(a.lab)
        first,second = (read(home/f'{ed}.json') for ed in 'AB')
        require(first==second and first['report']['private']==canonical(first['detail']), 'Exact A/B agreement')
        report = first['report']
    else:
        require(not a.publish,'Publication requires the private replays')
        report = read(PUBLIC)
    verify(report)
    if a.publish:
        require(not PUBLIC.exists(),'Only initial publication from matching replays')
        seal(PUBLIC,report)
    if not a.edition:
        require(report==read(PUBLIC),'Portable report and private replay agree')
    print(report['id'],report['shape_gate'])


if __name__=='__main__':
    main()
