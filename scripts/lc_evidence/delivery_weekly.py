"""#482. What a short finished-product inventory panel says about net changes and custody."""
import argparse
from datetime import date, datetime, timedelta
from fractions import Fraction as F
from itertools import product
from pathlib import Path

from . import delivery_vintage as vtg
from .record import (ROOT, VERIFY, check_hashes, digest, finish, fingerprints, private_directory,
                     read, require, rows, write_json)

DOC = ROOT/'references/lc_evidence_delivery_weekly_20261226.json'
require(digest(DOC,True)=='eb996c7a10cf0979f87aac73ab1b567b6aa0d66fb53579bbe7c120597c704a97',
        'Original design and registered additional intersection')
P = read(DOC)
OUT = VERIFY/DOC.name
OLD = VERIFY/'lc_evidence_emp_steel_demand_20261225.json'
FILES = list(dict.fromkeys([*vtg.FILES,vtg.OUT,OLD,DOC,Path(__file__).resolve(),
                             ROOT/'tests/test_lc_delivery_weekly.py']))
FIELDS = ('锂盐厂吨','贸易商吨','材料厂及终端吨','合计吨')
LABELS = [(date(2026,11,4)+timedelta(days=7*i)).isoformat() for i in range(8)]
# Twice the rounding error, with total = sum of disjoint reporting buckets.
CORNERS = [(a,b,c,a+b+c) for a,b,c in product([-1,1],repeat=3) if abs(a+b+c)==1]
NAMES = ['plant','trader','downstream','total','plant_and_trader']
STAMP = '%Y-%m-%d %H:%M'


def pin():
    require(digest(vtg.OUT,True)==P['pins']['delivery_vintage'] and
            digest(OLD,True)==P['pins']['emp_steel_demand'],'Inventory archive vintages')
    return vtg.validate(read(vtg.OUT))


def load(study,version):
    ref = pin()
    path = study/'数据归档_20261226'/('归档'+version)
    vtg.verify(path)
    def source(name):
        file = '10_surveys/'+name+'.csv'
        return rows(path/file,ref['files'][file])
    weekly = source(vtg.WEEK)
    monthly = source(vtg.STOCK)
    original = path/'baseline'/'08_surveys'
    prior = rows(original/(vtg.WEEK+'.csv'))
    strict = source('正文筛选表')
    long = source('数值长表')
    prev = rows(original/'正文筛选表.csv')
    added = source('本轮变更')
    selected = [z for z in strict if z['数据表']==vtg.WEEK]
    require([z['统计日'] for z in weekly]==LABELS and len({z['来源'] for z in weekly})==8
            and len(prior)==8 and len(selected)==32 and [z for z in long if z['数据表']==vtg.WEEK]==selected
            and len([z for z in added if z['数据表']==vtg.WEEK and z['入选']=='1'])==28 and
            len([z for z in prev if z['数据表']==vtg.WEEK])==4,'Same survey, documented upgrades')
    calendar = []
    x = []
    for record,earlier in zip(weekly,prior,strict=True):
        t = record['统计日']
        publication = datetime.strptime(record['发布时点'],STAMP)
        day = date.fromisoformat(t)
        lag = (publication.date()-day).days
        note = int('代持' in record['备注'])
        require(all(record[k]==earlier[k] for k in record if k not in ('备注','证据')) and
                record['频率']=='周' and day.weekday()==2 and lag in (0,1) and
                record['证据'] in (vtg.BODY,'网页正文') and int(record['分项加总差吨'])==0,'Weekly source')
        here = [r for r in selected if r['统计期']==t]
        require(len(here)==4 and {r['指标'] for r in here}==set(FIELDS) and
                all(r['来源']==record['来源'] and r['单位']=='吨' and r['频率']=='周' and
                    not r['样本家数'] and r['发布时点']==record['发布时点'] and
                    r['证据']==record['证据'] and int(r['数值'])==int(record[r['指标']])
                    and int('代持' in r['备注'])==note for r in here),'Four reviewed additive buckets')
        levels = tuple(int(record[k]) for k in FIELDS)
        require(min(levels)>0 and sum(levels[:3])==levels[3],'Positive additive survey levels')
        x.append(levels)
        calendar.append(dict(day=t,published=record['发布时点'],lag=lag,custody_note=note,
                             plant=levels[0],trader=levels[1],materials=levels[2],total=levels[3]))
    overlap = [r for r in monthly if r['统计月'] in {t[:7] for t in LABELS}]
    require([r['统计月'] for r in overlap]==['2026-11'],'One calendar month in both sets')
    month = overlap[0]
    pair = [r for r in strict if r['数据表']==vtg.STOCK and r['统计期']==month['统计月']]
    require(len(pair)==1 and pair[0]['指标']=='数量吨' and pair[0]['单位']=='吨' and
            pair[0]['数值']==month['数量吨'] and pair[0]['发布时点']==month['发布时点'] and
            not pair[0]['区间终日'] and month['频率']=='月' and
            pair[0]['来源']==month['来源'] and month['证据']==vtg.BODY,
            'No exact inventory day on the monthly record')
    center = date(2026,11,30)
    right = next(i for i,t in enumerate(LABELS) if date.fromisoformat(t)>center)
    require(right==4 and LABELS[3]<center.isoformat()<LABELS[4] and
            calendar[3]['published']<month['发布时点']<calendar[4]['published'] and
            date.fromisoformat(LABELS[0])>date(2026,6,30),'Separate old sample and late release')
    return x,calendar,int(month['数量吨'])


def changes(left,right):
    d = [y-x for x,y in zip(left,right,strict=True)]
    require(sum(d[:3])==d[3],'No unexplained change in the sum')
    return (*d,d[0]+d[1])


def variation(delta):
    u,t,d,s,both = map(abs,delta)
    gross = u+t+d
    pair = u+t-both
    other = both+d-s
    require(gross==s+pair+other and min(pair,other)>=0,'Cancellation identity')
    # Two times the offset amount. There is no inferred bilateral shipment.
    return gross,pair,other


def paths(values):
    """Linear pieces on the rounding boxes, checked before optimizing their sums."""
    out = []
    for row in values:
        out.append([tuple(2*x+z for x,z in zip(row,e,strict=True)) for e in CORNERS])
    transitions = []
    for p,q in zip(out,out[1:]):
        block = [[changes(x,y) for y in q] for x in p]
        for k in range(5):
            box = [v[k] for row in block for v in row]
            require(max(box)<0 or min(box)>0,'A sign can change inside the rounding box')
        transitions.append([[variation(v) for v in row] for row in block])
    return transitions


def extrema(edges,numerator,cut):
    """Bounds for 100*numerator - cut*denominator, sharing each intermediate vertex."""
    def f(term):
        g,p,d = term
        return 100*(p+d)-cut*g if numerator=='cancel' else 100*p-cut*(p+d)
    lo = hi = [0]*len(edges[0])
    for step in edges:
        # Contributions on consecutive links use the same inner observation.
        costs = [[f(z) for z in row] for row in step]
        lo = [min(a+x for a,x in zip(lo,r,strict=True)) for r in zip(*costs)]
        hi = [max(a+x for a,x in zip(hi,r,strict=True)) for r in zip(*costs)]
    return min(lo),max(hi)


def brackets(edges):
    require(extrema(edges,'cancel',0)[0]>0,'Positive offset and variation totals')
    rows_,ranges = [],{}
    for kind in ('cancel','within'):
        line = []
        for cut in range(0,101,5):
            lo,hi = extrema(edges,kind,cut)
            line.append((cut,lo,hi))
            rows_.append(dict(metric=kind,cut=cut,lower=lo,upper=hi))
        ranges[kind] = [max(k for k,a,b in line if a>=0),min(k for k,a,b in line if b<=0)]
    return ranges,rows_


def sign(x):
    return int(x>0)-int(x<0)


def dynamic(x):
    """Each period may allocate any fraction in [0,1] of dealer stock to a composite."""
    any_sign = 0
    for a,b in zip(x,x[1:]):
        # Require strict overlap even in the least favorable rounding direction.
        low = 2*b[0]+1-(2*(a[0]+a[1])-2)
        high = 2*(b[0]+b[1])-2-(2*a[0]+1)
        any_sign += int(low<0<high)
    common = max(2*z[0]+1 for z in x)<min(2*(z[0]+z[1])-2 for z in x)
    return dict(ambiguous_links=any_sign,constant_possible=common)


def check_fixed(values,monthly):
    """Affine sign tests. Exact rational breakpoints, no fitted ownership fraction."""
    d = [changes(a,b) for a,b in zip(values,values[1:])]
    positions = {F(0),F(1)}
    def root(a,b):
        if b:
            z = F(-a,b)
            if 0<z<1:
                positions.add(z)
    for e in (-1,0,1):
        for u,t,_,s,_ in d:
            root(sign(s)*u+e,sign(s)*t+e)
        for a in values[3:5]:
            # difference from the monthly level; half-tonne rounding per amount.
            root(2*(a[0]-monthly)+2*e,2*a[1]+e)
    points = sorted(positions)
    positions.update((a+b)/2 for a,b in zip(points,points[1:]))
    table = []
    for x in sorted(positions):
        changes_ = [sign(s)*(u+t*x) for u,t,_,s,_ in d]
        gap = [row[0]+row[1]*x-monthly for row in values[3:5]]
        lo,hi = min(gap),max(gap)
        # These outer inequalities grant each change its best possible rounding.
        # Positive results under this relaxation do not establish joint feasibility.
        table.append(dict(fraction=str(x),aligned=sum(v>0 for v in changes_),
                    guaranteed=sum(v>1+x for v in changes_),allowed=sum(v>-(1+x) for v in changes_),
                    monthly=int(lo<=0<=hi),outer=int(lo<=1+x/2 and hi>=-1-x/2),
                    inner=int(lo<=-1-x/2 and hi>=1+x/2)))
    def best(field,limit=None):
        return max((z[field] for z in table if not limit or z[limit]),default=-1)
    target = len(d)
    verdict = ('excluded' if best('allowed','outer')<target else
               'guaranteed' if best('guaranteed','inner')==target else
               'display_only' if best('aligned','monthly')==target else 'open')
    summary = dict(aligned=[best('guaranteed'),best('aligned'),best('allowed')],
                   monthly_joint=verdict,plant_inside=bool(table[0]['inner']),
                   combined_possible=bool(table[-1]['outer']))
    return summary,table



def calculate(study,v):
    levels,calendar,month = load(study,v)
    changes_ = [changes(x,y) for x,y in zip(levels,levels[1:])]
    bounds,limits = brackets(paths(levels))
    fixed,line = check_fixed(levels,month)
    loose = dynamic(levels)
    notes = [r['custody_note'] for r in calendar]
    require(notes==[0]*6+[1,1],'Only explicit delegation statements')
    opposite = {name:sum(z[j]*z[3]<0 for z in changes_) for j,name in enumerate(NAMES)}
    comparison = read(OLD)['weekly']
    require(comparison['direct_pairs']==0 and
            dict(refiner=opposite['plant'],trader=opposite['trader'],downstream=opposite['downstream'])
            ==comparison['exploratory_opposite'],'Exact replication of earlier summary')
    detail = []
    for i,z in enumerate(changes_):
        g,p,r = variation(z)
        a,b = levels[i:i+2]
        detail.append(dict(left=LABELS[i],right=LABELS[i+1],tagged=notes[i]*notes[i+1],
                      **dict(zip(NAMES,z,strict=True)),gross=g,twice_pair=p,twice_remaining=r,
                      realloc_min=b[0]-a[0]-a[1],realloc_max=b[0]+b[1]-a[0]))
    ledger = {'weekly.csv':calendar,'changes.csv':detail,'support.csv':limits,'fractions.csv':line}
    summary = dict(sha256_lf=fingerprints(FILES),timing=dict(weeks=len(calendar),body_values=4*len(levels),
                   pairs=len(changes_),tagged=sum(notes),tagged_pairs=sum(r['tagged'] for r in detail),
                   same_day=sum(t['lag']==0 for t in calendar),next_day=sum(t['lag']==1 for t in calendar),
                   old_dates=0,month_labels=1,exact_month_ends=0,later_right_label=True),
                   opposite=opposite,totals_nonzero=sum(z[3]!=0 for z in changes_),
                   positive_offsets=sum(sum(variation(z)[1:])>0 for z in changes_),
                   rounded_shares=bounds,fixed=fixed,variable=loose)
    return summary,ledger


def validate(c):
    pin()
    check_hashes(c,FILES)
    require(set(c)=={'sha256_lf','local_sha256','timing','opposite','totals_nonzero',
            'positive_offsets','rounded_shares','fixed','variable'} and
            set(c['local_sha256'])=={'weekly.csv','changes.csv','support.csv','fractions.csv'} and
            all(len(bytes.fromhex(h))==32 for h in c['local_sha256'].values()),'Aggregate release')
    require(c['timing']==dict(weeks=8,body_values=32,pairs=7,tagged=2,tagged_pairs=1,same_day=3,next_day=5,
               old_dates=0,month_labels=1,exact_month_ends=0,later_right_label=True),'Actual clocks')
    require(list(c['opposite'])==NAMES and c['opposite']['total']==0 and c['totals_nonzero']==7
            and all(type(a) is int and 0<=a<=7 for a in [*c['opposite'].values(),c['positive_offsets']]),
            'Sign counts')
    require(list(c['rounded_shares'])==['cancel','within'],'Additive partitions')
    for x,y in c['rounded_shares'].values():
        require(0<=x<=y<=100 and x%5==y%5==0,'Coarse aggregate percentages')
    s,h = c['fixed'],c['variable']
    require(set(s)=={'aligned','monthly_joint','plant_inside','combined_possible'} and
            set(h)=={'ambiguous_links','constant_possible'} and
            all(type(x) is bool for x in (s['plant_inside'],s['combined_possible'],h['constant_possible']))
            and s['monthly_joint'] in {'guaranteed','excluded','display_only','open'} and
            0<=h['ambiguous_links']<=7 and (not h['constant_possible'] or h['ambiguous_links']==7),
            'No implied transfer or measured holdings')
    x,y,z = s['aligned']
    require(0<=x<=y<=z<=7 and x>=7-min(c['opposite'][k] for k in ('plant','plant_and_trader')),
            'Attribution interval contains its endpoints')
    return c


def run(study,v,dest):
    require(not dest.resolve().is_relative_to(ROOT),'Keep reports local')
    report,tables = calculate(study,v)
    return validate(finish(private_directory(dest),report,tables))


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--study',type=Path,required=True)
    p.add_argument('--version',choices=['A','B'],required=True)
    p.add_argument('--dest',type=Path,required=True)
    p.add_argument('--public',action='store_true')
    args = p.parse_args()
    report = run(args.study,args.version,args.dest)
    if args.public:
        write_json(OUT,report)
    elif OUT.exists():
        require(read(OUT)==report,'Published comparison')
    print(args.version,report['timing'],report['fixed'],report['rounded_shares'])
