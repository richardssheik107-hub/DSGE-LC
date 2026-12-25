"""#453. Test a frozen correction against the plan and its model prior on two targets."""
import argparse
from collections import defaultdict
from itertools import product
from math import fsum, isfinite, log, log1p, sqrt
from pathlib import Path
from statistics import median

from .record import (ROOT, VERIFY, check_hashes, digest, fingerprints, finish, mapped, months,
                     private_directory, read, require, rows, write_json)


DOC = ROOT/'references/lc_evidence_live_output_increment_20261225.json'
OUT = VERIFY/DOC.name
require(digest(DOC, True)=='919444904ef63922fe0dbf8d5ac71f042a5d1c6282fafa1b573fc8c0d8b28d29',
        'Registered scope changed')
P = read(DOC)
UP = {k: VERIFY/f'lc_evidence_{k}_20261225.json' for k in P['certificates']}
FILES = [DOC, *UP.values(), Path(__file__).resolve(), ROOT/'tests/test_lc_live_output_increment.py']
WIN, Q, LEGS, OUTCOMES, RULES = (P[k] for k in ('windows','quotes','legs','scopes','methods'))
COMPARISONS = [(ref,k) for ref in P['baseline'] for k in RULES if ref!=k]
DATES = months('2024-07','2026-06')
T = P['precision']
SIZE = 14
KEYS = ['quote','leg','window','outcome','reference','method']


def equal(a,b,tol=T):
    require(isfinite(a) and isfinite(b) and abs(a-b)<=tol,'Frozen value or identity changed')


def log_errors(center,radius):
    """Offsets relative to the displayed log level, not alternative model inputs."""
    require(0.<=radius<center and isfinite(center),'Display width')
    return log1p(-radius/center),log1p(radius/center)


def evaluate(points,limits):
    """points = (previous month, month, outcome, reference, candidate), in order."""
    require(len(points)>=3 and all(x[0]<x[1] for x in points) and
            all(x[1]<=y[0] for x,y in zip(points,points[1:])),'Calendar order')
    gains,partial,weights = [],[],defaultdict(float)
    floor_wins = 0
    for a,b,y,r,c in points:
        change = (y-r)**2-(y-c)**2
        coef = 2.*(c-r)
        equal(change,(c-r)*(2.*y-c-r))
        gains.append(change)
        partial.append(fsum(gains))
        weights[a] -= coef
        weights[b] += coef
        floor_wins += change+min(coef*(limits[b][0]-limits[a][1]),
                                  coef*(limits[b][1]-limits[a][0]))>T
    for m in weights:
        require(limits[m][0]<=0.<=limits[m][1],'Contains printed actual')
    base = fsum((r-y)**2 for _,_,y,r,c in points)
    sse = fsum((c-y)**2 for _,_,y,r,c in points)
    norm = fsum(y*y for _,_,y,_,_ in points)
    gain = fsum(gains)
    equal(base-sse,gain)
    require(min(base,norm)>0.,'Quantities required')
    # Each calendar level has one perturbation even when used in two changes.
    def bounds(omit=None):
        if omit is None:
            coeff,value = weights,gain
        else:
            coeff,value = weights.copy(),gain
            for j in touched[omit]:
                a,b,_,r,c = points[j]
                value -= gains[j]
                coeff[a] += 2.*(c-r)
                coeff[b] -= 2.*(c-r)
        terms = [(x*limits[m][0],x*limits[m][1]) for m,x in coeff.items()]
        lo = value+fsum(map(min,terms))
        hi = value+fsum(map(max,terms))
        require(lo<=value<=hi,'Enclose printed score')
        return value,lo,hi

    touched = defaultdict(list)
    for i,(a,b,*_) in enumerate(points):
        touched[a].append(i)
        touched[b].append(i)
    deletions = []
    for m,ix in sorted(touched.items()):
        require(1<=len(ix)<=2,'Omit adjacent changes only')
        point,low,high = bounds(m)
        deletions.append(dict(month=m,retained=len(points)-len(ix),gain=point,lower=low,upper=high))
    _,low,high = bounds()
    wins = sum(x>T for x in gains)
    ties = sum(abs(x)<=T for x in gains)
    gross = fsum(x for x in gains if x>0.)
    biggest = max(0.,max(gains))
    best = points[gains.index(biggest)][1] if biggest else ''
    linked = sum(d['gain']>T for d in deletions)
    strong = sum(d['lower']>T for d in deletions)
    n = len(points)
    passed = (gain>T and 2*wins>n and linked==len(deletions) and
              low>T and strong==len(deletions))
    return dict(n=n,ref_sse=base,sse=sse,ref_relative=sqrt(base/norm),relative=sqrt(sse/norm),
        cumulative=partial,gain=gain,gain_pct=100.*gain/base,lower=low,upper=high,
        wins=wins,ties=ties,guaranteed=floor_wins,best_month=best,largest=biggest,
        largest_base_pct=100.*biggest/base,largest_gross_pct=100.*biggest/gross if gross else None,
        linked_n=len(deletions),linked=linked,linked_robust=strong,passed=passed),deletions


def load(study,v):
    """Check frozen tables without recomputing any economic decisions or weights."""
    live = study/'实据校核_20261225'
    source = {k:read(path) for k,path in UP.items()}
    ref = source['live_dated_children']
    require(v in ('A','B') and ref==read(live/('消息更新'+v)/'audit.json') and
            len(ref['cases'])==SIZE and not ref['omitted'],'Original #452 panel')
    pre = source['live_prequote']
    require(dict(read(live/('公告前更新'+v)/'audit.json'),replicas=['A','B'])==pre,'#449 edition')

    def fetch(tag,folder,name,root=live):
        return rows(root/(folder+v)/name,source[tag]['local_sha256'][name])
    issues = mapped(fetch('live_plan','排产','issues.csv'),'target')
    strip = mapped([r for r in fetch('live_curve','曲线','strip.csv') if r['rank']=='10'],'month')
    routes = mapped(fetch('emp_routes','工艺','routes.csv',study/'真实校准_20261225'),'month')
    observed = fetch('live_prequote','公告前更新','replay.csv')
    frames = fetch('live_dated_children','消息更新','response.csv')
    tree = {r['name']:r for r in ref['cases']}
    require(len(tree)==SIZE and DATES[1:]==months(*P['targets']),'Full planned calendar')
    forecasts = {(r['name'],r['quote'],r['leg'],r['month'],r['method']):r for r in frames}
    require(len(forecasts)==len(frames)==11760 and len(observed)==88,'Complete dated rows')
    shifts = {k:{} for k in OUTCOMES}
    for m in DATES:
        r,t = routes[m],issues[m]
        q = fsum(float(r[f+'_t']) for f in ('sc','mica','salt'))
        equal(q,float(strip[m]['q']),1.e-7)
        equal(q,float(r['primary_t']),1.e-7)
        shifts['primary'][m] = log_errors(q,3.*P['half_t_per_route'])
        shifts['survey'][m] = log_errors(float(t['reported']),float(t['actual_half']))
    tape = []
    for quote in Q:
        spot,field = quote.split('_')
        chosen = [r for r in observed if r['spot']==spot and r['quote']==field]
        require([r['month'] for r in chosen]==[d for d in DATES[1:] if d!=P['same_day']],
                'Strict disclosure dates only')
        samples = []
        for r in chosen:
            m = r['month']
            a = DATES[DATES.index(m)-1]
            old,z = issues[a],issues[m]
            prev,now = strip[a],strip[m]
            require(prev['day']==r['d0'] and now['day']==r['d'] and
                    prev['day']<=r['b_day']<z['forecast'][:10]<now['day']<z['release'][:10] and
                    old['release']==z['forecast']==r['forecast'] and
                    old['report_source']==z['plan_source'] and z['flags']==r['flags'] and
                    prev['code1']==now['code0'] and prev['code2']==now['code1'],'Timing and expiry')
            equal(float(z['prior']),float(old['reported']))
            equal(float(z['prior_half']),float(old['actual_half']))
            if not (r['same_ok']==r['next_ok']=='True'):
                continue
            g = log(float(z['planned'])/float(z['prior']))
            q = log(float(now['q'])/float(prev['q']))
            t = log(float(z['reported'])/float(z['prior']))
            equal(g,float(r['plan']))
            equal(q,float(r['q']))
            equal(t-g,log(float(z['reported'])/float(z['planned'])))
            masks = dict(early=True,initial=m<=P['initial_end'],extension=m>P['initial_end'],
                         clean=not z['flags'])
            require(masks['initial']==(r['primary']=='True') and masks['clean']==(r['clean']=='True'),
                    'Subsample tags')
            samples.append((dict(month=m,previous=a,release=z['forecast'],asof=r['b_day'],
                    later=z['release'],primary=q,survey=t,plain=g,**masks),r))
        require([sum(p[k] for p,_ in samples) for k in WIN]==P['sizes'][field],'Quality windows')
        for name in tree:
            for sample,row in samples:
                priors = []
                for leg in LEGS:
                    values = {}
                    for method in RULES:
                        d = forecasts.pop((name,quote,leg,sample['month'],method))
                        equal(float(d['shift']),float(row[leg]),1.e-11)
                        values[method] = sample['plain']+float(d['quantity'])
                    priors.append(values['prior'])
                    tape.append(dict(tree=name,quote=quote,leg=leg,**sample,**values))
                equal(*priors)
    require(not forecasts,'All stored predictions used')
    return tape,tree,shifts,pre


def aggregate(records):
    """Coarse 14-layer ranges. Order and location of all extrema remain local."""
    require(len(records)==SIZE and len({r['tree'] for r in records})==SIZE and
            len({r['n'] for r in records})==1,'No layer selection')
    n = records[0]['n']
    def band(key,digits=None):
        values = [r[key] for r in records if r[key] is not None]
        if not values:
            return []
        if digits is None:
            return [min(values),max(values)]
        return [round(x,digits) for x in (min(values),median(values),max(values))]
    return dict(n=n,positive=sum(r['gain']>T for r in records),
                majority=sum(2*r['wins']>n for r in records),
                linked=sum(r['linked']==r['linked_n'] for r in records),
                lower=sum(r['lower']>T for r in records),
                robust_linked=sum(r['linked_robust']==r['linked_n'] for r in records),
                passed=sum(r['passed'] for r in records),
                gain_pct=band('gain_pct',1),wins=band('wins'),guaranteed=band('guaranteed'),
                largest_base_pct=band('largest_base_pct',1),
                positive_gross=sum(r['largest_gross_pct'] is not None for r in records),
                largest_gross_pct=band('largest_gross_pct',0))


def specifications():
    return product(Q,LEGS,WIN,OUTCOMES,COMPARISONS)


def joint(passed):
    """All comparisons for a layer refer to the same unchanged tree and parent depth."""
    def hits(q,l,w):
        return set.intersection(*(passed[q,l,w,s,r,P['primary'][2]] for s in OUTCOMES for r in P['baseline']))
    main = hits(*P['primary'][:2],'early')
    combined = {(q,l,w):hits(q,l,w) for q,l,w in product(Q,LEGS,WIN)}
    broad = set.intersection(*combined.values())
    panels = [dict(quote=q,leg=l,counts=[len(combined[q,l,w]) for w in WIN],
                   all_windows=len(set.intersection(*(combined[q,l,w] for w in WIN))))
              for q,l in product(Q,LEGS)]
    return dict(main=len(main),all_checks=len(broad),main_pass=len(main)==SIZE,
                robust_pass=len(broad)==SIZE,panels=panels)


def calculate(study,v):
    tape,trees,shifts,pre = load(study,v)
    cells = defaultdict(list)
    for r in tape:
        for window in WIN:
            if r[window]:
                cells[r['tree'],r['quote'],r['leg'],window].append(r)
    stats,removals,output = [],[],[]
    passed = {}
    for q,leg,window,outcome,(ref,method) in specifications():
        keys = q,leg,window,outcome,ref,method
        spec = dict(zip(KEYS,keys,strict=True))
        records = []
        for name,tree in trees.items():
            points = [(r['previous'],r['month'],r[outcome],r[ref],r[method])
                      for r in cells[name,q,leg,window]]
            result,omit = evaluate(points,shifts[outcome])
            if outcome=='primary':
                expected = tree['panels'][q][leg]['windows'][window]
                for score,key in [(result['ref_relative'],ref),(result['relative'],method)]:
                    equal(score,expected[key]['relative'][0],5.00001e-5)
                spot,field = q.split('_')
                if ref=='plain':
                    equal(result['ref_relative'],pre['cases'][field][spot][window]['q'],5.0001e-7)
            label = dict(tree=name,**spec)
            records.append(dict(**label,**result))
            removals.extend(dict(**label,**r) for r in omit)
        stats.extend(records)
        output.append(dict(**spec,**aggregate(records)))
        passed[keys] = {r['tree'] for r in records if r['passed']}
    tables = {'forecasts.csv':tape,'scores.csv':stats,'omissions.csv':removals}
    record = dict(id=P['id'],sha256_lf=fingerprints(FILES),layers=len(trees),
                  records={k:len(v) for k,v in tables.items()},groups=output,common=joint(passed))
    return record,tables


def validate(info):
    check_hashes(info,FILES)
    require(set(info)=={'id','sha256_lf','layers','records','groups','common','local_sha256','replicas'}
            and info['id']==453 and info['layers']==SIZE and info['replicas']==['A','B']
            and len(info['groups'])==576 and info['records']['forecasts.csv']==2352
            and info['records']['scores.csv']==8064 and info['records']['omissions.csv']==140112 and
            set(info['records'])==set(info['local_sha256'])=={'forecasts.csv','scores.csv','omissions.csv'}
            and all(len(bytes.fromhex(x))==32 for x in info['local_sha256'].values()),
            'Complete confidential tables')
    bins = ['positive','majority','linked','lower','robust_linked','passed','positive_gross']
    ranges = ['wins','guaranteed','gain_pct','largest_base_pct','largest_gross_pct']
    hit = {}
    for r,(q,l,w,s,(a,b)) in zip(info['groups'],specifications(),strict=True):
        spec = q,l,w,s,a,b
        n = P['sizes'][q.split('_')[1]][WIN.index(w)]
        require(tuple(r[k] for k in KEYS)==spec and set(r)==set(KEYS+bins+ranges+['n'])
                and r['n']==n and all(type(r[k]) is int and 0<=r[k]<=SIZE for k in bins)
                and r['passed']<=min(r[k] for k in bins) and r['lower']<=r['positive']
                and r['robust_linked']<=r['linked'] and r['guaranteed'][0]<=r['wins'][0]
                and r['guaranteed'][-1]<=r['wins'][-1],'Panels, decisions and bounds')
        for k in ranges:
            values = r[k]
            length = 2 if k in ('wins','guaranteed') else (
                          0 if k=='largest_gross_pct' and not r['positive_gross'] else 3)
            require(len(values)==length and values==sorted(values) and
                    all(isfinite(x) and x==round(x,1) for x in values) and
                    (length!=2 or all(type(x) is int and 0<=x<=n for x in values)) and
                    (k!='largest_gross_pct' or all(0<=x<=100 and x==int(x) for x in values)),
                    'No high-precision or dated observations')
        hit[spec] = r['passed']
    c = info['common']
    require(set(c)=={'main','all_checks','main_pass','robust_pass','panels'}
            and len(c['panels'])==8 and c['main']==c['panels'][0]['counts'][0]
            and c['main_pass']==(c['main']==SIZE) and c['robust_pass']==(c['all_checks']==SIZE)
            and 0<=c['all_checks']<=min(x['all_windows'] for x in c['panels']),
            'Registered joint gates')
    for p,(q,l) in zip(c['panels'],product(Q,LEGS),strict=True):
        require((p['quote'],p['leg'])==(q,l) and set(p)=={'quote','leg','counts','all_windows'}
                and 0<=p['all_windows']<=min(p['counts']),'Joint calendars')
        for count,w in zip(p['counts'],WIN,strict=True):
            sets = [hit[q,l,w,s,r,'kernel'] for s in OUTCOMES for r in P['baseline']]
            require(max(0,sum(sets)-3*SIZE)<=count<=min(sets),'Intersection')
    return info


def run(study,v,dest,match=None,publish=False):
    require(v in ('A','B') and (v=='B')==(match is not None) and (not publish or match)
            and not dest.resolve().is_relative_to(ROOT),'Two-stage local reproduction')
    info,tables = calculate(study,v)
    finish(private_directory(dest),info,tables)
    if match is not None:
        require(match.resolve()!=dest.resolve() and read(match/'audit.json')==info and
                all(digest(match/f)==h for f,h in info['local_sha256'].items()),
                'Independent archive replays differ')
        answer = validate(dict(info,replicas=['A','B']))
        if publish:
            if OUT.exists():
                require(read(OUT)==answer,'Conflicting existing certificate')
            else:
                write_json(OUT,answer)
    print(v,info['records'],info['common'])


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--study',type=Path,required=True)
    cli.add_argument('--version',choices=('A','B'),required=True)
    cli.add_argument('--dest',type=Path,required=True)
    cli.add_argument('--match',type=Path)
    cli.add_argument('--public',action='store_true')
    a = cli.parse_args()
    run(a.study,a.version,a.dest,a.match,a.public)
