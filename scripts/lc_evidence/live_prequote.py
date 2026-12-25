"""#449. Reprice the target-month LC contract strictly before each production bulletin."""
import argparse
from bisect import bisect_left
from math import fsum, isfinite, log, sqrt
from pathlib import Path

from . import live_curve as curve, live_plan as plan
from .record import (ROOT, VERIFY, check_hashes, digest, fingerprints, finish, mapped,
                     months, private_directory, read, require, rows, write_json)

DOC = ROOT/'references/lc_evidence_live_prequote_20261225.json'
OUT = VERIFY/DOC.name
P = read(DOC)
FILES = list(dict.fromkeys([*plan.FILES, plan.OUT, *curve.FILES, curve.OUT,
                            DOC, Path(__file__).resolve()]))
QUOTES, SPOTS, LEGS = P['quotes'], P['spots'], P['contracts']
METHODS = ('baseline', *LEGS)
W = P['sizes']
EPS = 1.e-11


def close(a,b):
    require(isfinite(a) and isfinite(b) and abs(a-b) <= EPS, 'Numerical identity')


def prior_day(days, stamp, d0, d):
    event = stamp[:10]
    i = bisect_left(days,event)
    require(i>0 and d0<=days[i-1]<event<d and d0 in days and d in days, 'Strict publication day')
    return days[i-1]


def bar(code, day, source, quote):
    """Missing/zero prices remain unusable. A positive outlier keeps its own value."""
    require(quote in QUOTES, 'Price series')
    def number(key):
        v = None if source is None else source.get(key)
        if v is None or v=='':
            return None
        v = float(v)
        require(isfinite(v) and v.is_integer(), 'Unrecognized daily field')
        return int(v)
    vol,oi,lo,hi,value = [number(k) for k in ('v','p','l','h',quote[0])]
    good = value is not None and value>0
    valid_range = bool(good and lo is not None and hi is not None and 0<lo<=value<=hi)
    return dict(day=day,code=code,price=value if good else None,vol=vol,interest=oi,
                in_range=valid_range,missing=not good,low=lo,high=hi,raw_price=value,
                missing_bar=source is None,active=(vol or 0)>0 and (oi or 0)>0,
                thin=vol is not None and 0<vol<P['low_volume'])


def update(first,last):
    require(first['code']==last['code'] and first['day']<=last['day'], 'Fixed expiry')
    valid = all(z['active'] and z['in_range'] for z in (first,last))
    thin = any(z['thin'] for z in (first,last))
    if first['missing'] or last['missing']:
        return None,False,thin
    return log(last['price']/first['price']),valid,thin


def inputs(study,version):
    require(version in ('A','B'), 'Input edition')
    root = Path(study)/'实据校核_20261225'
    def source(mod,name,file):
        r = read(mod.OUT)
        check_hashes(r,mod.FILES)
        return rows(root/(name+version)/file,r['local_sha256'][file])
    issues = mapped(source(plan,'排产','issues.csv'),'target')
    strip = source(curve,'曲线','strip.csv')
    px = mapped([r for r in strip if int(r['rank'])==P['rank']],'month')
    days,_,raw,_ = plan.old.src.market(Path(study)/'真实校准_20261225')
    require(days==sorted(set(days)), 'Exchange calendar order')
    return issues,px,days,raw


def extract(data,quote):
    issues,px,days,raw = data
    book,details,skip = {},[],[]
    for t in months(*P['dates']):
        prev = plan.old.src.shift(t,-1)
        f,h,r = px[prev],px[t],issues[t]
        d0,d = f['day'],h['day']
        stamp = r['forecast']
        require(all([u for u in days if u[:7]==k][P['rank']-1]==v for k,v in [(prev,d0),(t,d)])
                and d0<stamp[:10]<=d<r['release'][:10] and r['direct']=='1'
                and stamp==issues[prev]['release'] and r['plan_source']==issues[prev]['report_source']
                and float(r['prior'])==float(issues[prev]['reported']), 'Date and bulletin vintage')
        if stamp[:10]==d:
            skip.append(t)
            continue
        b = prior_day(days,stamp,d0,d)
        span = days[days.index(d0):days.index(b)+1]
        require(len(span)>=2, 'Nonempty historical interval')
        point = dict(month=t,quote=quote,d0=d0,b=b,d=d,forecast=stamp,steps=len(span)-1,
                     remaining=days.index(d)-days.index(b))
        for j,leg in enumerate(LEGS):
            code = curve.src.name(t,j)
            require(code==f['code'+str(j+1)]==h['code'+str(j)], 'Original LC expiry')
            batch = [bar(code,day,raw[code].get(day),quote) for day in span]
            first,last = batch[0],batch[-1]
            close(first['price'],float(f[quote+str(j+1)]))
            change,ok,thin = update(first,last)
            point.update({leg:change,leg+'_ok':ok,leg+'_low':thin,
                          leg+'_d0':first,leg+'_b':last})
            details.extend(dict(month=t,quote=quote,leg=leg,
                          mark='d0' if z['day']==d0 else 'b' if z['day']==b else 'inside',**z)
                           for z in batch)
        book[t] = point
    require(skip==[P['same_day']] and len(book)==W['early'], 'Comparable months only')
    return book,details


def shifts(study,version='A',quote='close'):
    """22 month keys. same=delivery month, next=month after. Both are log returns.

    Each leg has _d0 and _b (bar metadata), _ok (eligible for scoring), _low
    (thin endpoint). Never use a flagged positive value as a replacement quote.
    The current day D identifies the calendar only. No D price enters either shift.
    """
    return extract(inputs(study,version),quote)[0]


def observation(first,last,r,spot,quote,info):
    """D outcomes are used to score the comparison, never to construct the two shifts."""
    prev = float(first[spot])
    now = float(last[spot])
    old = float(first[quote+'1'])
    current = float(last[quote+'1'])
    require(min(prev,now,old,current)>0 and float(last['vol1'])>0 and float(last['interest1'])>0
            and (quote=='close' or last['in_range1']=='1'), 'Main #361 quotes')
    def delta(field):
        return log(float(last[field])/float(first[field]))
    p = delta(spot)-delta('cpi')
    b = log(old/prev)
    g = log(float(r['planned'])/float(r['prior']))
    e = p-b
    close(e,log(now/old)-delta('cpi'))
    row = dict(month=info['month'],quote=quote,spot=spot,primary=info['month']<=P['initial_end'],
               clean=not r['flags'],flags=r['flags'],d0=info['d0'],b_day=info['b'],d=info['d'],
               forecast=info['forecast'],prior_basis=b,plan=g,p=p,q=delta('q'),u=delta('mysteel'),
               basis=log(current/now),baseline=e)
    for leg in LEGS:
        shift = info[leg]
        tail = None
        if shift is not None:
            tail = e-shift
            bridge = info[leg+'_b']['price']*(old/info[leg+'_d0']['price'])
            close(tail,log(now/bridge)-delta('cpi'))
            close(shift+tail,p-b)
        row.update({leg:shift,leg+'_ok':info[leg+'_ok'],leg+'_low':info[leg+'_low'],
                    leg+'_remainder':tail})
    return row


def summary(records):
    """Relative RMSE and exact uncentered squared-error terms on one common sample."""
    require(all(r['same_ok'] and r['next_ok'] for r in records), 'Common valid days')
    def dot(x,y):
        return fsum(a*b for a,b in zip(x,y,strict=True))
    def vec(k):
        return [r[k] for r in records]
    def ss(k):
        return dot(vec(k),vec(k))
    def ratio(x,den):
        require(den>0., 'Nonzero benchmark')
        return sqrt(dot(x,x)/den)
    n = len(records)
    require(n>=3 and min(ss(k) for k in ('p','q','u','basis','baseline'))>0., 'Defined reference')
    qscore = ratio([r['q']-r['plan'] for r in records],ss('q'))
    ref = ss('baseline')
    result = dict(n=n,q=qscore)
    for method in METHODS:
        residual = vec('baseline' if method=='baseline' else method+'_remainder')
        pscore = ratio(residual,ss('p'))
        result[method+'_p'] = pscore
        result[method+'_joint'] = .5*sqrt(pscore**2+qscore**2+2.)
        if method!='baseline':
            shift = vec(method)
            tail = dot(residual,residual)/ref
            part = dot(shift,shift)/ref
            cross = 2.*dot(residual,shift)/ref
            close(part+cross+tail,1.)
            close(pscore**2,result['baseline_p']**2*tail)
            result.update({method+'_shift':part,method+'_tail':tail,method+'_cross':cross,
                           method+'_reduction':1.-tail,method+'_wins':sum(
                               abs(a)<abs(b) for a,b in zip(residual,vec('baseline'),strict=True))})
    result['spread_rms'] = ratio([r['same']-r['next'] for r in records],ref)
    return result


def select(values,label):
    return [r for r in values if (label=='early' or (label=='initial' and r['primary'])
             or (label=='extension' and not r['primary']) or (label=='clean' and r['clean']))]


def coverage(records):
    return dict(n=len(records),missing=sum(z['missing'] for z in records),
         no_bar=sum(z['missing_bar'] for z in records),inactive=sum(not z['active'] for z in records),
         outside=sum(not z['missing'] and not z['in_range'] for z in records),
         thin=sum(z['thin'] for z in records))


def publishable(common):
    # Do not expose single-month complements via overlapping quality windows.
    return all(n==0 or n>=3 for n in
        (sum(r['primary']==i and r['clean']==j for r in common) for i in (True,False) for j in (True,False)))


def run(study,version):
    data = inputs(study,version)
    issues,px,_,_ = data
    cases,quality,private = {},{},dict(bars=[],replay=[],scores=[])
    clocks = {}
    for quote in QUOTES:
        book,detail = extract(data,quote)
        private['bars'].extend(detail)
        if not clocks:
            clocks = dict(n=len(book),before_target=sum(r['b'][:7]<t for t,r in book.items()),
                          prior_issue=sum(r['forecast'][:7]<t for t,r in book.items()),
                          intervals=[min(z['steps'] for z in book.values()),max(z['steps'] for z in book.values())],
                          remaining=[min(z['remaining'] for z in book.values()),max(z['remaining'] for z in book.values())])
        quality[quote] = {}
        for leg in LEGS:
            subset = [r for r in detail if r['leg']==leg]
            quality[quote][leg] = dict(
                endpoints=coverage([r for r in subset if r['mark']!='inside']),
                inside=coverage([r for r in subset if r['mark']=='inside']),
                ok=sum(r[leg+'_ok'] for r in book.values()),
                low=sum(r[leg+'_low'] for r in book.values()))
        cases[quote] = {}
        for spot in SPOTS:
            panel = [observation(px[plan.old.src.shift(t,-1)],px[t],issues[t],spot,quote,info)
                     for t,info in book.items()]
            private['replay'].extend(panel)
            valid = [r for r in panel if r['same_ok'] and r['next_ok']]
            liquid = [r for r in valid if not r['same_low'] and not r['next_low']]
            publish = publishable(valid)
            scores = {}
            for label,n in W.items():
                require(len(select(panel,label))==n, 'Calendar size')
                for choice,sample in [('valid',valid),('nonthin',liquid)]:
                    group = select(sample,label)
                    if len(group)<3:
                        if choice=='valid':
                            scores[label] = dict(n=len(group))
                        continue
                    result = summary(group)
                    private['scores'].append(dict(quote=quote,spot=spot,window=label,sample=choice,**result))
                    if choice=='valid':
                        scores[label] = {k:round(v,6) if type(v)==float else v for k,v in result.items()
                                         if k=='n' or publish and len(group)>=6}
            cases[quote][spot] = scores
    return dict(sha256_lf=fingerprints(FILES),clock=clocks,quality=quality,cases=cases),{
        k+'.csv':v for k,v in private.items()}


def validate(r):
    check_hashes(r,FILES)
    require(list(r['cases'])==QUOTES==list(r['quality']) and r['clock']['n']==W['early']
            and len(r['local_sha256'])==3, 'Evidence ledger')
    tol = 1.e-5
    for q,results in r['cases'].items():
        for leg in LEGS:
            mark = r['quality'][q][leg]
            require(mark['endpoints']['n']==2*W['early'] and 0<=mark['low']<=W['early']
                    and all(0<=value<=group['n'] for group in (mark['endpoints'],mark['inside'])
                            for value in group.values()), 'Endpoint count')
        require(list(results)==SPOTS,'Both physical quote sources')
        for spot,windows in results.items():
            require(list(windows)==list(W) and
                    windows['initial']['n']+windows['extension']['n']==windows['early']['n'],
                    'No missing comparisons')
            for label,z in windows.items():
                n = z['n']
                require(0<=n<=W[label] and n==results[SPOTS[0]][label]['n'] and
                        n<=min(r['quality'][q][leg]['ok'] for leg in LEGS), 'Sample count')
                if len(z)==1:
                    continue
                require(n>=6 and z['q']>=0.,'Reporting floor')
                for key in METHODS:
                    price,score = (z[key+k] for k in ('_p','_joint'))
                    require(price>=0. and abs(4.*score**2-price**2-z['q']**2-2.)<tol,'Score')
                    if key!='baseline':
                        a,b,c = [z[key+'_'+x] for x in ('shift','tail','cross')]
                        require(min(a,b)>=0. and abs(a+b+c-1.)<tol and abs(1.-b-z[key+'_reduction'])<tol
                                and abs(price**2-b*z['baseline_p']**2)<tol and
                                0<=z[key+'_wins']<=n,'Price decomposition')
    return r


def execute(study,version,dest,match=None,publish=False):
    require(not dest.resolve().is_relative_to(ROOT) and (not publish or version=='B' and match),
            'Independent A/B before publication')
    cert,tables = run(study,version)
    result = finish(private_directory(dest),cert,tables)
    validate(result)
    if match:
        require(match.resolve()!=dest.resolve() and read(match/'audit.json')==result and all(
                digest(match/name)==value for name,value in result['local_sha256'].items()), 'Different replicas')
    if publish:
        write_json(OUT,dict(result,replicas=['A','B']))
    return result


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--study',type=Path,required=True)
    cli.add_argument('--version',choices=['A','B'],required=True)
    cli.add_argument('--dest',type=Path,required=True)
    cli.add_argument('--match',type=Path)
    cli.add_argument('--public',action='store_true')
    args = cli.parse_args()
    execute(args.study,args.version,args.dest,args.match,args.public)
