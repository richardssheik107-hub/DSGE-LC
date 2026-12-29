"""#933. Can the same buyer perimeter absorb both printed flow measurements?"""
import argparse
from datetime import date, timedelta
from fractions import Fraction as F
from itertools import combinations, product
from pathlib import Path

from . import dispatch_clock_coverage as clock, dispatch_industry_stock_history as history
from .record import ROOT, VERIFY, digest, fingerprints, read, require, write_json

REG = ROOT/'references/lc_evidence_dispatch_clock_scope_20261230.json'
PUBLIC = VERIFY/REG.name
FILES = [REG, Path(__file__).resolve(), ROOT/'tests/test_lc_dispatch_clock_scope.py',
         clock.PUBLIC, *history.FILES]
A = F(99,100)
CASES = ('two','cathode','fixed','free')
RADII = (F(1,2),F(2))
DATES = ('2025-08','2025-09','2025-10')
HASH = clock.use.canonical


def specification():
    p = read(REG)
    require(p['id']==933 and p['retention']==[.99,1] and tuple(p['cases'])==CASES
            and p['windows']==10 and p['editions']==['A','B'] and tuple(p['radii'])==RADII
            and p['extension']['edition']=='F302' and tuple(p['extension']['dates'])==DATES,
            'Fixed retrospective selection and new bounds')
    clock.verify(read(clock.PUBLIC))
    return p


def feasible(lines):
    """Find a point under b*h+c*t <= rhs. h is bounded; t=|k| >= 0."""
    for (b,c,r),(p,q,s) in combinations(lines,2):
        det = b*q-c*p
        if det:
            x,y = F(r*q-s*c,det),F(b*s-p*r,det)
            if all(u*x+v*y<=w for u,v,w in lines):
                return x,y
    return None


def screen(stocks,use,width,case,sign):
    """Independent vertex replay. With nonzero sign, relax the middle stock."""
    require(case in CASES and sign in (-1,0,1) and width in RADII and len(stocks)==3 and
            len(use)==2 and min(use)>width and all(c>width and o>=0 for c,o in stocks) and
            (case not in ('fixed','free') or all(o>width for _,o in stocks)),
            'Positive measurements and a complete pair')
    fixed,free = case=='fixed',case=='free'
    lines = [(-1,0,0),(1,0,int(fixed)),(0,-1,0)]
    if not sign:
        lines.append((0,1,0))
    for j,u in enumerate(use,1):
        C,O = stocks[j]
        for i in ([j-1] if sign else range(j)):
            c,o = stocks[i]
            a = A**(j-i)
            # J_j.lower <= J_i.upper + kU and J_j.upper >= a J_i.lower + kU.
            # With k=0, impose all three pairwise constraints on the shared middle endpoint.
            lines.append(((O-width-o-width)*fixed, -sign*u-width*abs(sign),
                          c+width+(o+width)*free-C+width))
            lines.append(((a*(o-width)-O-width)*fixed,sign*u-width*abs(sign),
                          C+width+(O+width)*free-a*(c-width)))
    return feasible(lines) is not None


def reverse(stocks,width):
    """Minimum first accumulation and second depletion with common Other share."""
    require(width in RADII and len(stocks)==3 and min(min(c,o) for c,o in stocks)>width,
            'Three positive cathode and Other levels')
    (c0,o0),(c1,o1),(c2,o2) = stocks
    c0,o0,c1,o1,c2,o2 = c0+width,o0+width,c1-width,o1-width,c2+width,o2+width
    gap1 = c1+o1-c0-o0
    gap2 = A*(c1+o1)-c2-o2
    require(o0>=o1 and o2>=A*o1 and min(gap1,gap2)>0,'Selected sign reversal at the relaxed corners')
    return (c0,o0,c1,o1,c2,o2),gap1,gap2


def bound(stocks,use,width):
    """Two separate margins. Return exact minima and verify their attaining paths."""
    levels,b,g = reverse(stocks,width)
    c0,o0,c1,o,c2,o2 = levels
    require(len(use)==2 and min(use)>width,'Two strictly positive reported uses')
    u,v = [(n-width,n+width) for n in use]
    def metrics(pair):
        x,y = pair
        return (b*y+g*x)/(o*(y+A*x)), (b*y+g*x)/max(x,y)
    corners = list(product(u,v))
    equal = (max(b,g/A)/o,b+g)
    slope = tuple(min(metrics(pair)[i] for pair in corners) for i in (0,1))
    ratios = (u[0]/v[1],u[1]/v[0])
    require(slope==(min((b+t*g)/(o*(1+A*t)) for t in ratios),
                    min((b+t*g)/max(1,t) for t in ratios)), 'Cross-check the use-ratio endpoints')

    def witness(shares,k,x,y,spread,flow):
        h0,h1,h2 = shares
        j0,j1,j2 = c0+o0*h0,c1+o*h1,c2+o2*h2
        # The two admissible survival factors are 1 and .99 in this witness.
        require(min(shares)>=0 and max(shares)<=1 and max(abs(h0-h1),abs(h2-h1))==spread and
                abs(j1-j0-k*x)+abs(j2-A*j1-k*y)==flow,'Exact inventory witness for each margin')

    d,total = equal
    j = c1+o*(1-d)
    witness(((j-c0)/o0,1-d,(A*j-c2)/o2),0,*use,d,0)
    witness((1,1,1),0,*use,0,total)
    d,total = slope
    x,y = min(corners,key=lambda pair:metrics(pair)[0])
    witness((1,1-d,1),(b-o*d)/x,x,y,d,0)
    x,y = min(corners,key=lambda pair:metrics(pair)[1])
    witness((1,1,1),-g/y if y>=x else b/x,x,y,0,total)
    require(all(0<a<=z for a,z in zip(slope,equal,strict=True)), 'Free slope is a relaxation')
    return dict(equal=equal,separate=slope)


def private(lab,plan):
    home = lab/'结构续验_20261230'/'需求取舍'/'映射反例'
    prior = plan['prior']
    book = home/'SHA256SUMS'
    require(home.resolve()==home and not home.is_relative_to(ROOT) and
            digest(book)==prior['receipt'],'Private prescreen')
    for row in book.read_text(encoding='utf8').splitlines():
        sha,name = row.split('  ',1)
        require((home/name).resolve().parent==home and digest(home/name)==sha,'Frozen prior materials')
    a,s = read(home/'audit.json'),read(home/'sources.json')
    require(digest(home/'登记.md')==a['registration']==prior['plan'] and
            digest(home/'audit.json')==prior['comparison'] and
            digest(home/'sources.json')==a['inputs']==prior['evidence'] and
            len(s['sources'])==14 and len(s['clock'])==22 and len(a['detail'])==80,
            'Earlier screen only, no parameter or tolerance changes')
    study = lab.parent.parent
    for item in s['sources'].values():
        path = (study/item['file']).resolve()
        expected = item['sha'] if 'sha' in item else item['index']['sha256']
        require(path.is_relative_to(study) and digest(path)==expected,'Original release or archived report')
    return a,s


def paired(lab,ed,old,s):
    from pypdf import PdfReader
    _,files = clock.use.sealed(lab,clock.use.plan())
    _,published,strict,timing = clock.use.clocks(files,ed)
    require(timing==read(clock.use.PUBLIC)['aggregate']['timing'],'Original body and release screens')
    hist,tables = clock.stocks(lab,files,ed)
    require(history.load(lab,ed)[0]['series']['early_aug2023']==hist,'Original source receipts')
    other = {}
    for key,n in zip(tables,(12,12,12,16,16),strict=True):
        with files[key].open('rb') as f:
            page = PdfReader(f).pages[4].extract_text()
        extra = clock.use.prior.table_row(page,'其中：其他',n)
        other[key] = dict(zip(tables[key],extra[:len(tables[key])],strict=True))
        require({m:[c,other[key][m]] for m,c in tables[key].items()}==s['inventory'][key]['series'],
                'Historical cells only, same page and horizon')
    pairs = []
    for period,span in clock.use.PERIODS.items():
        group = clock.months(*span)
        for m in group:
            line = s['clock'][m]
            require((m in strict)==line['strict'] and line['use']==int(published[m]['value'])
                    and line['date']==published[m]['published'] and line['url']==published[m]['url'],
                    'The same observed use, dates and URLs')
        for left,right in zip(group,group[1:]):
            if left in strict and right in strict:
                before = (date.fromisoformat(left+'-01')-timedelta(days=1)).isoformat()[:7]
                pairs.append(((before,left,right),period=='early'))
    require(len(pairs)==10 and sum(early for _,early in pairs)==1 and
            sum(days==DATES for days,_ in pairs)==1,'Strict consecutive sample')
    prior = {(tuple(z['dates']),z['series'],z['mode'],F(z['width'])):z for z in old['detail']}
    require(len(prior)==80,'No duplicate inputs')
    result,extra = {},{}
    for width in RADII:
        counts = {case:[0,0] for case in CASES}
        for dates,early in pairs:
            sources = clock.coverage(hist,tables,dates,early)
            use = [int(strict[m]['value']) for m in dates[1:]]
            for case in CASES:
                origin = 'two' if case=='two' else 'five'
                code,C = sources[origin,'full']
                stocks = [[c,other[code][m] if origin=='five' else 0] for m,c in zip(dates,C,strict=True)]
                tag = {'two':'C','cathode':'C','fixed':'shared','free':'free'}[case]
                saved = prior[dates,origin,tag,width]
                require(saved['stocks']==stocks and saved['use']==use and saved['version']==code,
                        'All three inventory endpoints must be in one original')
                ok = [screen(stocks,use,width,case,sign) for sign in (0,1,-1)]
                require(ok==[saved['equal'],bool(saved['h_by_sign']['1']),bool(saved['h_by_sign']['-1'])]
                        and (not ok[0] or all(ok[1:])), 'Original sign sets, independent vertices')
                counts[case][0] += int(not ok[0])
                counts[case][1] += int(not any(ok[1:]))
                if case=='fixed' and dates==DATES:
                    require(code=='F302','Same selected print')
                    values = bound(stocks,use,width)
                    extra[str(width)] = {key:[int(10000*r),int(t)] for key,(r,t) in values.items()}
        result[str(width)] = counts
    return dict(excluded=result,margins_floor_bp_t=extra,windows=len(pairs),vertices=len(prior)*3,
                months=sum(z['months'] for z in timing.values()),
                strict=sum(z['strict'] for z in timing.values()),
                current=sum(z['before'] for z in timing.values()),
                following=sum(z['before_next'] for z in timing.values()))


def replay(lab):
    plan = specification()
    lab = lab.resolve()
    old,sources = private(lab,plan)
    a,b = [paired(lab,e,old,sources) for e in plan['editions']]
    require(a==b,'Both archived reads, one survey comparison')
    return dict(id=933,sha256_lf=fingerprints(FILES),prior=plan['prior'],summary=a,hash=HASH(a))


def validate(a):
    require((a['windows'],a['vertices'],a['months'],a['strict'],a['current'],a['following'])==
            (10,240,22,14,0,10) and set(a['excluded'])==set(a['margins_floor_bp_t'])=={'1/2','2'},
            'Complete population and timing')
    for key,counts in a['excluded'].items():
        require(counts==dict(two=[10,9],cathode=[10,10],fixed=[10,7],free=[0,0]),
                'Previously signed joint-scope counts')
        limits = a['margins_floor_bp_t'][key]
        require(set(limits)=={'equal','separate'} and all(len(v)==2 and
                all(type(j) is int and j>0 for j in v) and v[0]<=10000 for v in limits.values()) and
                all(x<=y for x,y in zip(limits['separate'],limits['equal'],strict=True)),
                'Positive outward bounds in basis points of Other and aggregate tonnes')
    narrow,wide = [a['margins_floor_bp_t'][k] for k in ('1/2','2')]
    require(all(w<=n for key in wide for w,n in zip(wide[key],narrow[key],strict=True)),
            'Wider publication uncertainty cannot raise a lower bound')


def verify(doc):
    require(set(doc)=={'id','sha256_lf','prior','summary','hash'} and doc['id']==933 and
            doc['prior']==specification()['prior'] and doc['sha256_lf']==fingerprints(FILES)
            and doc['hash']==HASH(doc['summary']), 'Sealed scope, registration and aggregate')
    validate(doc['summary'])
    return doc['summary']


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--lab',type=Path)
    cli.add_argument('--publish',action='store_true')
    args = cli.parse_args()
    require(not args.publish or args.lab is not None,'Publishing requires the signed originals')
    doc = replay(args.lab) if args.lab else read(PUBLIC)
    print(verify(doc))
    if args.publish and not PUBLIC.exists():
        write_json(PUBLIC,doc)
    if args.lab:
        require(read(PUBLIC)==doc,'Stable aggregate')

