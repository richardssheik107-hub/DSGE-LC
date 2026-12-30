"""#938. Fixed cell-quote proxy against the original D discrete support."""
from argparse import ArgumentParser
from collections import Counter
from datetime import date, datetime
from hashlib import sha256
import json
from math import exp, fsum, isfinite, log
from pathlib import Path
import re

import numpy as np

from . import (dispatch_forecast_inputs as frozen, dispatch_formula_anchor as anchor,
               dispatch_hours_demand as survey, dispatch_industry_finance as calendar,
               dispatch_recipe_identity as identity, live_demand)
from .record import ROOT, VERIFY, digest, fingerprints, read, require, write_json


REG = ROOT/'references/lc_evidence_dispatch_formula_cell_20261230.json'
PUBLIC = VERIFY/REG.name
DOC = ROOT/'docs/938_lc_dispatch_formula_cell.md'
FILES = list(dict.fromkeys([REG,DOC,Path(__file__),ROOT/'tests/test_lc_dispatch_formula_cell.py',
                            live_demand.DESIGN,live_demand.OUT,identity.PUBLIC,survey.PUBLIC,
                            calendar.PUBLIC,anchor.usage.CATALOG,
                            *(Path(m.__file__) for m in (frozen,anchor,survey,calendar,identity))]))
SHARE, EPS = .15,.01
CUT = '2026-06-12'
CLOCKS = ('monthly','d10')
ROLES = ('primary','previous')
GROUPS = ('all','early','late','strict','early_strict','late_strict','same','same_full','full')
SIZES = dict(zip(GROUPS,(22,8,14,14,4,10,22,21,21),strict=True))


def canonical(result):
    return sha256(json.dumps(result,ensure_ascii=False,sort_keys=True,separators=(',',':'),
                             allow_nan=False).encode()).hexdigest()


def plan():
    reg = read(REG)
    m,q = reg['model'],reg['quote']
    dw = read(live_demand.DESIGN)['sources']['dw']
    require(reg['id']==938 and reg['vintage']==CUT and (m['share'],m['log_halfwidth'])==(SHARE,EPS)
            and (frozen.DAYS[0],frozen.DAYS[7])==tuple(m['early'])
            and (frozen.DAYS[8],frozen.DAYS[-1])==tuple(m['late']) and len(frozen.DAYS)==22
            and '2025-04' not in frozen.DAYS and q['book_sha256']==dw['sha256']
            and q['sheet_cell']==['电池','A','D',2,1222,'元/Wh'] and dw['price_sheet']=='电池'
            and q['sheet_salt']==['锂','A','F',4,'万元/吨'] and q['salt_scale']==10000,
            'Original quote mapping and fixed retrospective specification')
    return reg


def stamp(x):
    if isinstance(x,(datetime,date)):
        return x.isoformat()[:10]
    if isinstance(x,str):
        try:
            return date.fromisoformat(x).isoformat()
        except ValueError:
            pass
    return None

def series(sheet, head, col, tail, name, scale):
    rows = sheet.iter_rows(min_row=head,max_row=tail,max_col=col,values_only=True)
    require(next(rows)[-1]==name,'Column title')
    result = {}
    for i,r in enumerate(rows,head+1):
        d,v = stamp(r[0]),r[-1]
        if d and type(v) in (int,float) and isfinite(v) and v>0:
            require(d not in result and d<=CUT,'Dates')
            result[d] = (i,scale*v)
    return result

def extract(book):
    from openpyxl import load_workbook
    wb = load_workbook(book,read_only=True,data_only=False,keep_links=False)
    try:
        require(wb['电池']['B1223'].value=='方形三元','#367 footer')
        x = series(wb['电池'],1,4,1222,'方形铁锂（元/wh）',1)
        y = series(wb['锂'],3,6,wb['锂'].max_row,'SMM电池级碳酸锂',10000)
    finally:
        wb.close()
    return x,y

def means(x,y):
    groups = {}
    days = sorted(set(x)&set(y))
    nx,ny = [Counter(d[:7] for d in series_) for series_ in (x,y)]
    for d in days:
        groups.setdefault(d[:7],[]).append(d)
    return {m:dict(n=len(ds),cell_n=nx[m],salt_n=ny[m],first=ds[0],last=ds[-1],
                   weekends=sum(date.fromisoformat(d).weekday()>=5 for d in ds),
                   cell=fsum(x[d][1] for d in ds)/len(ds),salt=fsum(y[d][1] for d in ds)/len(ds))
            for m,ds in groups.items()}

def intersect(a,b):
    out=[]
    i=j=0
    while i<len(a) and j<len(b):
        lo,hi=max(a[i][0],b[j][0]),min(a[i][1],b[j][1])
        if lo<=hi:
            out.append((lo,hi))
        if a[i][1]<b[j][1]:
            i+=1
        else:
            j+=1
    return out

def unions(x,eps):
    out=[]
    for v in x:
        lo,hi=v-eps,v+eps
        if out and lo<=out[-1][1]:
            out[-1]=(out[-1][0],hi)
        else:
            out.append((lo,hi))
    return out

def exact(panel,eps):
    common=[(-np.inf,np.inf)]
    for v in panel.values():
        common=intersect(common,unions(v,eps))
        if not common:
            break
    return common

def score(panel):
    require(bool(panel), 'Missing sample is not an empirical test')
    panel = {m:np.asarray(v) for m,v in panel.items()}
    require(all(v.ndim==1 and len(v)>0 and np.isfinite(v).all() for v in panel.values()), 'Nonempty finite support each month')
    panel = {m:np.unique(v) for m,v in panel.items()}
    lm=max(panel,key=lambda d:panel[d][0])
    hm=min(panel,key=lambda d:panel[d][-1])
    a,b=panel[lm][0],panel[hm][-1]
    gap=max(0.,(a-b)/2)
    n=exact(panel,EPS)
    lo,hi=0.,max(v[-1] for v in panel.values())-min(v[0] for v in panel.values())+1.
    if exact(panel,0):
        hi=0.
    else:
        for _ in range(36):
            mid=(lo+hi)/2
            if exact(panel,mid):
                hi=mid
            else:
                lo=mid
    return dict(n=len(panel),convex_ok=bool(a-EPS<=b+EPS),discrete_ok=bool(n),
                extrema_kg=[exp(a-EPS),exp(b+EPS)],binding=[lm,hm],
                exact_count=len(n),
                min_convex_log=gap,min_discrete_log=hi)

def intensity(x,c,s):
    f,l,p,pi=x[:,:4].T
    require(np.isfinite(x).all() and (x[:,:4]>0).all() and (pi>=p-1e-12).all(),'Model inputs')
    m=p*(f+l)/(pi*f/SHARE)
    require(np.allclose(m,SHARE*(1+l/f)/(pi/p),rtol=2e-15,atol=0),'Share identity')
    return np.unique(np.log(1e6*c/s*m))


def _engineering_values(spec, ratios):
    ningguo,hunan = (spec[k] for k in ('ningguo','hunan_yuneng'))
    tonnes,gwh,ng_voltage = (ningguo[k] for k in ('lfp_t_a','gwh_a','volts'))
    expected_capacity,hn_voltage,standard = (hunan[k] for k in
                                            ('full_cell_mah_g','conditional_volts','input_standard'))
    low,high = ratios
    require(min(tonnes,gwh,ng_voltage,expected_capacity,hn_voltage)>0. and 0.<standard<low<high<1.,
            'Positive unit conversions and a separate standard coefficient')
    ng = tonnes/(1000.*gwh)
    hn = 1000./expected_capacity
    def row(gwh_mass,ah_mass):
        return dict(lfp_g_Wh=gwh_mass,lfp_g_Ah=ah_mass,
                    carbonate_standard_kg_kWh=gwh_mass*standard,
                    carbonate_sensitivity_kg_kWh=[gwh_mass*low,gwh_mass*high])
    return dict(ningguo_design=row(ng,ng*ng_voltage),
                hunan_full_cell_spec=row(hn/hn_voltage,hn),
                hunan_tonne_per_tonne=[low,high])


def _engineering_input(lab,span):
    from pypdfium2 import PdfDocument
    study = lab.parent.parent
    hunan = span['hunan_yuneng']
    archive = lab/'三月履约_891后'/'买方披露'
    candidates = list(archive.glob('B01_*.pdf'))
    stored = study/'第一阶段_产业依据与方程检验/研究复核/实证准备_20261216/30_耗用与采购原件/YN_2022.pdf'
    require(len(candidates)==1 and digest(candidates[0])==hunan['spec_sha256']
            and digest(stored)==hunan['input_sha256'],'Authentic full-cell and materials disclosures')

    def page(path,n):
        with PdfDocument(path) as doc:
            selected = doc[n-1]
            text = selected.get_textpage()
            try:
                return re.sub(r'\s+','',text.get_text_bounded())
            finally:
                text.close()
                selected.close()

    contents = page(candidates[0],49)
    require('YN-5YN-7YN-9YN-13' in contents,'Matching full-cell specification products')
    field = contents.split('比容量（全电）')[1].split('能量密度')[0]
    values = [int(v) for v in re.findall(r'(\d+)mAh/g',field)]
    require(values==[146,146,hunan['full_cell_mah_g'],hunan['full_cell_mah_g'],146,146],
            'YN-5 and YN-7 full-cell product values')
    require('标准生产耗用比⑤23.42%' in page(stored,112)
            and '可以使用电池级碳酸锂和准电池级碳酸锂' in page(stored,114)
            and hunan['input_standard']==.2342,'Included grade and distinct standard coefficient')
    return anchor.engineering(study)


def _edition(lab,edition,expected):
    study = lab.parent.parent
    dw = read(live_demand.DESIGN)['sources']['dw']
    path = Path.home()/'Desktop/IC-DSGE/data'/dw['file']
    require(digest(path)==dw['sha256'],'Original workbook SHA-256')
    x,y = extract(path)
    avg = means(x,y)
    core,_,targets,_ = frozen._market_rows(study,edition)
    pub = read(calendar.PUBLIC)
    calendar.verify(pub)
    clock_path = calendar.basis.folder(lab)/f'finance{edition}.json'
    require(digest(clock_path)==pub['private'],'Original #825 futures calendar')
    records = read(clock_path)['levels']['10']
    labels = {r['month']:r['day'] for r in records}
    require(len(labels)==len(records)==37,'Unique LC trading sessions by month')
    for m,r in core.items():
        d = labels[m]
        require(r['day']==d and d in y and abs(y[d][1]-float(r['spot']))<3.e-7,
                'Exact original date and carbonate unit in #723')
    d10 = {m:dict(cell=x[d][1],salt=y[d][1]) for m,d in labels.items() if d in x and d in y}
    _,files = survey.sealed(lab,survey.plan())
    cal,_,strict,_ = survey.clocks(files,edition)
    dates = frozen.DAYS
    require(all(cal[m]['day']==core[m]['day']==targets[m]['price_day'] for m in dates),
            'Independent dated survey roster agrees with the frozen market windows')
    model = identity.load(lab,edition)
    require(read(identity.PUBLIC)['parameters']['s']==SHARE,'Original marginal technology share')
    first,second = {},{}
    for i,(a,b) in enumerate(model['month']):
        v = model['x'][slice(*model['offset'][i:i+2])]
        require(np.array_equal(v[:,0],np.repeat(v[::8,0],8,axis=0))
                and tuple(model['strict'][i])==(a in strict,b in strict) and a not in first and b not in second,
                'Signed addresses, mechanical duplicates and unchanged masks')
        first[str(a)],second[str(b)] = v[::8,0],v[:,1]
    require(set(first)|set(second)==set(dates),'Exact original 22-month calendar')
    common = set(avg)&set(d10)
    groups = dict(all=dates,early=dates[:8],late=dates[8:],
                  strict=[m for m in dates if m in strict],
                  early_strict=[m for m in dates[:8] if m in strict],
                  late_strict=[m for m in dates[8:] if m in strict],
                  same=[m for m in dates if m in common],
                  same_full=[m for m in dates if m in common and m<CUT[:7]],
                  full=[m for m in dates if m<CUT[:7]])
    comparison = {}
    for mark,book in zip(CLOCKS,(avg,d10),strict=True):
        for role,blocks in zip(ROLES,(second|first,first|second),strict=True):
            key = mark+'/'+role
            values = {m:intensity(blocks[m],book[m]['cell'],book[m]['salt']) for m in dates if m in book}
            comparison[key] = {}
            for sample,ms in groups.items():
                a = score({m:values[m] for m in ms if m in values})
                previous = {k:v for k,v in expected['results'][key][sample].items() if k!='exact_kg'}
                require(a==previous,'Exact independent comparison with the frozen first private audit')
                comparison[key][sample] = a
    overlap = sorted(x.keys() & y.keys())
    coverage = dict(monthly=[min(avg),max(avg),len(avg)],
                    common_days=[overlap[0],overlap[-1],len(overlap)],
                    days_per_month=[min(v['n'] for v in avg.values()),max(v['n'] for v in avg.values())],
                    paired_weekends=sum(v['weekends'] for v in avg.values()),
                    signed_d10=[min(d10),max(d10),len(d10)],core_d10=len(core.keys() & d10.keys()),
                    model_monthly=len(set(dates)&avg.keys()),model_d10=len(set(dates)&d10.keys()))
    require(all(expected['coverage'][k]==v for k,v in coverage.items() if k not in
                ('common_days','days_per_month','paired_weekends','signed_d10','model_monthly','model_d10'))
            and expected['coverage']['common']==coverage['common_days']
            and expected['coverage']['paired_d10']==coverage['signed_d10'],
            'Same original quote coverage')
    return dict(coverage=coverage,comparison=comparison)


def replay(lab):
    spec = plan()
    lab = lab.resolve()
    held = lab/'结构续验_20261230'/'需求取舍'/'电芯报价'
    expected = held/'复算.json'
    receipt = spec['private_replay']
    require(not lab.is_relative_to(ROOT) and digest(expected)==receipt['report']
            and digest(held/'登记.md')==receipt['registration'],'Frozen private exploratory replay')
    expected = read(expected)
    a,b = [_edition(lab,e,expected) for e in 'AB']
    require(a==b,'Both input editions match exactly')
    ratios = _engineering_input(lab,spec['engineering'])
    a['engineering'] = _engineering_values(spec['engineering'],ratios)
    return dict(id=938,sha256_lf=fingerprints(FILES),editions=2,
                aggregate_sha256=canonical(a),aggregate=a,
                source=dict(initial=receipt['report'],
                            markets=read(calendar.PUBLIC)['private'],model=read(identity.PUBLIC)['private'],
                            workbook=spec['quote']['book_sha256']))
def verify(result):
    spec = plan()
    require(result['id']==938 and result['editions']==2 and result['sha256_lf']==fingerprints(FILES)
            and result['source']==dict(initial=spec['private_replay']['report'],
                                       markets=read(calendar.PUBLIC)['private'],model=read(identity.PUBLIC)['private'],
                                       workbook=spec['quote']['book_sha256']),
            'Portable signature of the publication and source receipts')
    a = result['aggregate']
    require(set(a)=={'coverage','comparison','engineering'} and result['aggregate_sha256']==canonical(a),
            'Aggregate-only signed schema')
    c = a['coverage']
    require(set(c)=={'common_days','monthly','days_per_month','paired_weekends','signed_d10','core_d10',
                     'model_monthly','model_d10'}
            and c['monthly']==['2021-01','2026-06',66] and c['signed_d10']==['2023-12','2026-06',31]
            and c['common_days']==['2021-01-08',CUT,1173] and c['days_per_month']==[3,25]
            and 0<=c['paired_weekends']<=c['common_days'][2]
            and (c['core_d10'],c['model_monthly'],c['model_d10'])==(30,22,22),
            'Paired-day and model coverage')
    marks = a['comparison']
    require(set(marks)=={c+'/'+r for c in CLOCKS for r in ROLES},'Both clocks and history choices')
    for panel in marks.values():
        require(set(panel)==set(SIZES),'All registered samples')
        for group,n in SIZES.items():
            s = panel[group]
            require(set(s)=={'n','convex_ok','discrete_ok','exact_count','extrema_kg','binding',
                             'min_convex_log','min_discrete_log'} and s['n']==n
                    and s['extrema_kg'][0]>s['extrema_kg'][1]>0. and not s['convex_ok']
                    and not s['discrete_ok'] and s['exact_count']==0
                    and set(s['binding'])<=set(frozen.DAYS) and len(set(s['binding']))==2,
                    'Two ordered incompatible extrema and preserved failures')
            lower,upper = s['extrema_kg']
            minimum = .5*log(lower/upper)+EPS
            require(abs(minimum-s['min_convex_log'])<1.e-12
                    and s['min_discrete_log']+1.e-9>=minimum>EPS,
                    'One symmetric log halfwidth and the convex necessary inequality')
    e = a['engineering']
    require(e==_engineering_values(spec['engineering'],e['hunan_tonne_per_tonne']),
            'Engineering conversions in separate physical units')
    return dict(id=938,editions=2,months=22,
                no_common_intensity=all(not x['all']['discrete_ok'] for x in marks.values()),
                minimum_log_radius={c:marks[c+'/primary']['all']['min_discrete_log'] for c in CLOCKS})


def main():
    p = ArgumentParser()
    p.add_argument('--lab',type=Path)
    p.add_argument('--publish',action='store_true')
    opts = p.parse_args()
    require(not opts.publish or opts.lab is not None,'Double archival replay before publication')
    result = replay(opts.lab) if opts.lab else read(PUBLIC)
    summary = verify(result)
    if opts.publish and not PUBLIC.exists():
        write_json(PUBLIC,result)
    require(result==read(PUBLIC),'Published receipt equals the double replay')
    print(json.dumps(summary,ensure_ascii=False))


if __name__=='__main__':
    main()
