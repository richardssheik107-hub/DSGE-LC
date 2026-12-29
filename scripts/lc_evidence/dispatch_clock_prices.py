"""#934. Check a signed retrospective price-mixing experiment without solving new trees."""
from argparse import ArgumentParser
from math import exp, fsum, log
from pathlib import Path

import numpy as np

from . import dispatch_recipe_prior as day, dispatch_recipe_numeraire as j, dispatch_recipe_identity as identity
from .record import ROOT, VERIFY, read, digest, fingerprints, require

REG = ROOT/'references/lc_evidence_dispatch_clock_prices_20261230.json'
PUBLIC = VERIFY/REG.name
FILES = list(dict.fromkeys([*day.FILES,day.PUBLIC,*identity.FILES,identity.PUBLIC,*j.FILES,j.PUBLIC,
                            REG,Path(__file__).resolve(),ROOT/'tests/test_lc_dispatch_clock_prices.py']))
MARKS = ('day10','avg','hull')
EPS = 1.e-10
same,canonical = j.marks.same,j.marks.canonical


def source():
    s = read(REG)
    require(s['id']==934 and s['prior']==[924,925,926,927] and tuple(s['sources'])==MARKS
            and s['windows']==[20,10] and s['addresses']==13824 and s['display']==.5
            and s['pickup']==j.d.R and s['band']==j.d.BAND==.01
            and [s[k] for k in ('first','shared','last')]==['2025-06','2025-07','2025-08'],
            'Original windows and common price')
    return canonical(fingerprints(FILES))


def sealed(lab):
    home = lab/'结构续验_20261230'/'独立需求'/'成交价格边界'
    reg = read(REG)
    receipt = home/'SHA256SUMS'
    require(lab.is_absolute() and home.resolve()==home and not home.is_relative_to(ROOT)
            and digest(receipt)==reg['receipt'], 'Private evidence before this replay')
    names = {}
    for row in receipt.read_text(encoding='utf8').splitlines():
        h,name = row.split('  ',1)
        require((home/name).resolve().parent==home and digest(home/name)==h and name not in names,'Original file')
        names[name] = h
    require(names['登记.md']==reg['plan'] and [names[k] for k in
            ('首轮后核验登记.md','共价附核.md','共价宽档附核.md')]==reg['after']
            and all(names[k+'_A.json']==names[k+'_B.json'] for k in ('sources','analysis')),'Prior records')
    return home


def calendar(lab,ed,home):
    study = lab.parents[1]
    _,files = j.d.use.sealed(lab,j.d.use.plan())
    core,use,strict,_ = j.d.use.clocks(files,ed)
    quotes = day.cw.benchmark(study.parents[1]/'IC-DSGE/data'/day.cw.lo.PLAN['spot']['filename'])
    trading = day.strip._sources(study,ed)[0]
    signed = read(home/f'sources_{ed}.json')['prices']
    require(tuple(signed)==tuple(identity.ref.DAYS),'All target months')
    counts = [0,0,0,0,0]
    for m,r in signed.items():
        dates = sorted(t for t in quotes if t[:7]==m)
        days = [t for t in trading if t[:7]==m]
        num = float(core[m]['cpi'])
        col = [quotes[t]/num/1.e5 for t in dates]
        missing,extra = sorted(set(days)-set(dates)),sorted(set(dates)-set(days))
        require(r['count']==len(col) and r['d10']==days[9]==core[m]['day'] and core[m]['source_p']=='book'
                and r['calendar_month']==int(use[m]['value']) and r['strict']==(m in strict)
                and r['missing']==missing and r['extra']==extra and r['last']==dates[-1],
                'Original session, all dated same-column quotes, use and publication filter')
        same([r['day10'],r['avg'],r['lo'],r['hi'],r['cpi']],
             [quotes[days[9]]/num/1.e5,fsum(col)/len(col),min(col),max(col),num],'Available quotation range')
        counts = [a+b for a,b in zip(counts,[len(dates),len(missing),len(extra),
                  sum(t>max(quotes) for t in days),len(missing)*int(m in strict)],strict=True)]
    return signed,counts


def lines(w,mode,vary,band,split=1):
    """Outer restrictions A p1+B u <= p2 <= C p1+D u, u=1/(100000 lambda)."""
    L1,L2,C,star,_,f1,k,_,dz = w['path']
    q,half = w['production']
    half = half if mode=='print_outer' else 0.
    x,y = w['use']
    parts = []
    for i in range(split):
        center = q+half*(2*i+1-split)/split
        r = []
        for side in (1,-1):
            L = L2-side*C*(j.d.R if vary else 0.)
            if mode=='use_first':
                f,g = f1,(f1+L1)*(y+side*.5)/(x-side*.5)-L
            else:
                f = w['Q']*(x-side*.5)/(center+side*half/split)-L1
                g = w['Q']*(y+side*.5)/(center-side*half/split)-L
            require((g.min() if side==1 else f.min())>0. and L.min()>0.,'Nonempty positive envelope')
            num = np.exp(dz/1.2)*np.maximum(f,0.)**(15/16)*(L/L1)**(1/24)
            slope = np.divide(num,np.maximum(g,0.)**(15/16),out=np.zeros_like(num),where=g>0.)
            const = k*(slope*np.maximum(f-star,0.)-np.maximum(g-star,0.))
            slope[g<=0.] = np.inf
            r.extend((slope*exp(-side*band),const*exp(-side*band)))
        parts.append(r)
    return np.concatenate(parts,axis=1)


def interval(coeff,box):
    """Currency reciprocal on each address, with favorable observations on each side."""
    A,B,C,D = coeff
    (l,h),(x,y) = box
    lo,hi = np.zeros(len(A)),np.full(len(A),np.inf)
    for a,b in ((B,y-A*l),(-D,C*h-x)):
        edge = np.divide(b,a,out=np.zeros_like(a),where=a!=0.)
        lo = np.where(a<0.,np.maximum(lo,edge),lo)
        hi = np.where(a>0.,np.minimum(hi,edge),hi)
        hi[(a==0.)&(b<0.)] = -1.
    return lo,hi,(lo<=hi)&(hi>0.)


def shared(left,right):
    """Common July quote. Enlarge each address pair by optimizing its two sides separately."""
    ends = []
    for i,(coeff,box) in enumerate((left,right)):
        lo,hi,ok = interval(coeff,box)
        A,B,C,D = coeff[:,ok]
        m,b = (D,C*box[0][1]) if not i else (-D/C,box[1][0]/C)
        require(np.isfinite([b,m]).all() and np.any(ok),'Nonempty July constraints')
        ends.append((lo[ok],hi[ok],b,m))
    p,q,y,z = [a[:,None] for a in ends[0]]
    r,s,h,k = ends[1]
    low,high = np.maximum(p,r),np.minimum(q,s)
    keep = (low<=high)&(high>0.)
    require(keep.any() and np.isfinite(high[keep]).all(),'Common-scale candidates')
    lower = h+np.where(k>=0.,low,high)*k
    upper = y+np.where(z>=0.,high,low)*z
    a,b = left[1][1]
    require(right[1][0]==(a,b),'One shared quotation box')
    gap = np.min(np.log(np.maximum(a,lower[keep])/np.minimum(b,upper[keep])))
    return dict(addresses=[len(p),len(r)],pairs=int(keep.sum()),log_gap=float(gap))


def disjoint(rows):
    """Outer reachable price intervals for a common reciprocal, including its closure."""
    top = np.inf
    for coeff,box in rows:
        _,hi,ok = interval(coeff,box)
        require(ok.any(),'Every individual edge has candidates')
        top = min(top,hi[ok].max())
    require(np.isfinite(top) and top>0.,'Finite reciprocal bound')
    todo = [(0.,top,0)]
    while todo:
        a,b,d = todo.pop()
        l,h = rows[0][1][0]
        for (A,B,C,D),(_,box) in rows:
            low = np.maximum(box[0],A*l+B*np.where(B>=0.,a,b))
            high = np.minimum(box[1],C*h+D*np.where(D>=0.,b,a))
            ok = low<=high+EPS
            if not ok.any():
                break
            l,h = low[ok].min()-EPS,high[ok].max()+EPS
        else:
            if d>=25:
                return False
            m = (a+b)/2
            todo.extend([(a,m,d+1),(m,b,d+1)])
    return True

def price_box(pair,key):
    return [(a['lo'],a['hi']) if key=='hull' else (a[key],a[key]) for a in pair]


def witness(rows,saved,errors):
    """Read the archived address and pickup, reconstruct both price levels and all inputs."""
    path = saved['rows'] if errors else saved['witness']
    u = saved['s'] if errors else saved['scale']
    prices,peak,miss = {},0.,0.
    require(u>0. and len(rows)==len(path)==20,'Entire witness')
    for i,(w,z) in enumerate(zip(rows,path,strict=True)):
        L1,L2,C,star,_,f,k,_,dz = w['path']
        a = z['address']
        require(0<=a<len(f) and i==z['i'],'Original address')
        unit = w['Q'][a]/w['production'][0] if errors else (f[a]+L1[a])/w['use'][0]
        L = np.array([L1[a],z['amount']])
        buy = unit*np.array(w['use'])-L
        require(min(buy)>0. and min(L)>0. and abs(L[1]-L2[a])<=j.d.R*C[a]+EPS,'Positive residual and old lot')
        P = np.array([z['start'],z['finish']])/u
        deviations = []
        for m,p,t in zip(w['months'],P,w['quotes'],strict=True):
            q = saved['mapping'][m]['quote'] if errors else p*u
            require(t['lo']-EPS<=q<=t['hi']+EPS and prices.setdefault(m,(p,q))==(p,q),
                    'Same effective and quoted levels at the repeated month')
            deviations.append(log(p*u/q))
        miss = max(miss,max(map(abs,deviations)),abs(deviations[1]-deviations[0]))
        pi = P+k[a]*np.maximum(buy-star[a],0.)
        peak = max(peak,abs(1.2*log(pi[1]/pi[0])+1.125*log(buy[1]/buy[0])
                            -.05*log(L[1]/L[0])-dz[a]))
    require(len(prices)==22 and peak<=EPS and miss<=EPS+(.01 if errors else 0.),'Shared monthly prices')
    return dict(n=len(path),peak=float(peak),error=float(miss))


def edition(lab,home,ed):
    quotes,counts = calendar(lab,ed,home)
    old = read(home/f'analysis_{ed}.json')
    p = identity.load(lab,ed)
    f = j.marks.forecast.load(lab.parents[1],ed)
    rows = []
    for i,(m,z) in enumerate(j.d.book.load(lab,ed)):
        a,b = p['month'][i]
        names = a,b
        idx = f['dates'].index(m)
        require(a==m and b==j.marks.roll.clock.strip.src.src.shift(a,1),'No gap')
        pair = [quotes[k] for k in names]
        same(p['real_spot'][i],[r['day10']*1.e5 for r in pair],'Original D10 levels')
        same(p['use_t'][i],[r['calendar_month'] for r in pair],'Original use')
        path = j.d.pair(z)
        sl = slice(*p['offset'][i:i+2])
        same(np.diff(p['Z'][sl],axis=1).ravel(),path[-1],'Left side of demand identity')
        rows.append(dict(months=names,quotes=pair,path=path,strict=bool(p['strict'][i].all()),
                         Q=np.broadcast_to(z['Q1'][:,:,None],z['Q2'].shape).ravel(),use=p['use_t'][i],
                         production=[f['production'][k][idx] for k in ('q1','q1_half')]))
    require(len(rows)==20 and sum(r['strict'] for r in rows)==10 and
            sum(len(r['Q']) for r in rows)==13824,'Full and dated support')
    table,july = {},{}
    critical = [r for r in rows if r['months'][0] in ('2025-06','2025-07')]
    require(len(critical)==2 and all(r['strict'] for r in critical) and
            all(not a['missing'] and not a['extra'] for r in critical for a in r['quotes']),'Common sessions')
    for mode in j.TYPES:
        for vary in (False,True):
            co = [lines(r,mode,vary,.01) for r in rows]
            for tag in MARKS:
                key = tag+'-0.01-'+mode+('-vary' if vary else '-fixed')
                parts = []
                for row,c in zip(rows,co,strict=True):
                    l,h,ok = interval(c,price_box(row['quotes'],tag))
                    require(ok.sum()==old[key]['windows'][row['months'][0]]['anyscale'],'Single-window count')
                    parts.append((float(l[ok].min()),float(h[ok].max())) if ok.any() else None)
                strict = [q for r,q in zip(rows,parts,strict=True) if r['strict']]
                count = [sum(v is not None for v in g) for g in (parts,strict)]
                floor = max(1.,max(v[0] for v in strict)/min(v[1] for v in strict)) if all(strict) else None
                original = old[key]['dated']['spread']
                require(floor==original or (floor is not None and original is not None and abs(floor-original)<1.e-8),
                        'Scale ratio bound')
                table[key] = dict(possible=count,ratio=floor)
        report = shared(*[(lines(r,mode,False,.01),price_box(r['quotes'],'hull')) for r in critical])
        signed = next(q for q in read(home/'shared.json') if q['mode']==mode and q['band']==.01)
        require(report['pairs']==signed['combinations'] and report['addresses']==signed['admissible']
                and abs(report['log_gap']-signed['same_gap'])<=EPS,'Same central quote contradiction')
        july[mode] = report
    chain = [r for r in rows if '2025-06'<=r['months'][0]<'2026-01']
    require(len(chain)==7 and all(r['strict'] for r in chain) and
            all(r['months'][1]==s['months'][0] for r,s in zip(chain,chain[1:])), 'Seven dated links')
    excluded = disjoint([(lines(r,'print_outer',True,0.,2),price_box(r['quotes'],'hull')) for r in chain])
    exact = witness(rows,read(home/'independent.json')['witness']['use_first_0.0'],False)
    relaxed = witness(rows,read(home/'levels_grid.json'),True)
    return dict(calendar=counts,last=max(a['last'] for a in quotes.values()),table=table,july=july,
                exact_use=exact,measured_output=relaxed,shared_output_excluded=excluded)


def build(lab):
    code = source()
    home = sealed(lab)
    for mod in (day,j):
        mod.verify(read(mod.PUBLIC))
    a,b = [edition(lab,home,e) for e in 'AB']
    require(a==b and code==source(),'Both archives agree')
    return dict(id=934,source=code,editions=2,summary=a,hash=canonical(a))


def verify(z):
    r = z['summary']
    require(z['id']==934 and z['editions']==2 and z['source']==source() and z['hash']==canonical(r)
            and r['calendar']==[448,12,20,11,0] and r['last']=='2026-06-12','Signed truncated coverage')
    require(len(r['table'])==18 and r['shared_output_excluded'] and set(r['july'])==set(j.TYPES),
            'All original restrictions')
    for mode in j.TYPES:
        w = r['july'][mode]
        require(0<w['pairs']<=np.prod(w['addresses'])<=512**2 and EPS<w['log_gap']<np.inf,
                'Conflicting common July prices')
        for tag in MARKS:
            a,b = [r['table'][tag+'-0.01-'+mode+'-'+k] for k in ('fixed','vary')]
            for row in (a,b):
                n,m = row['possible']
                require(0<=m<=10 and m<=n<=m+10 and
                        ((m<10 and row['ratio'] is None) or (m==10 and 1.<=row['ratio']<np.inf)),
                        'Dated and full windows')
            require(np.all(np.array(a['possible'])<=b['possible']),'Fixed deliveries nested')
    for key,band in (('exact_use',0.),('measured_output',.01)):
        w = r[key]
        require(w['n']==20 and 0.<=w['peak']<=EPS and 0.<=w['error']<=band+EPS,'Witness limits')
    return r['july']['print_outer']


if __name__=='__main__':
    cli = ArgumentParser()
    cli.add_argument('--lab',type=lambda v:Path(v).resolve())
    cli.add_argument('--publish',action='store_true')
    args = cli.parse_args()
    result = build(args.lab) if args.lab else read(PUBLIC)
    print(verify(result))
    if args.publish:
        require(args.lab and not PUBLIC.exists(),'First public receipt')
        j.marks.seal(PUBLIC,result)
    if PUBLIC.exists():
        require(result==read(PUBLIC),'Original aggregate')

