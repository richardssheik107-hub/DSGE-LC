"""Dates, mine shipments and conditional import/stock bounds. No relabelling of physical ownership."""
import argparse
import re
from datetime import date, datetime
from pathlib import Path

import numpy as np

from . import line_availability as la
from .record import (VERIFY, check_hashes, digest, fingerprints, finish, private_directory,
                     read, require, rows, write_json)

OUT = VERIFY/'lc_evidence_supply_duration_20261223.json'
FILES = [la.OUT, Path(la.__file__), Path(__file__).resolve()]
SMM = 'https://news.smm.cn/news/'
ASX = 'https://announcements.asx.com.au/asxpdf/'
PAGES = dict(
    smm6=('2025-07-01', SMM+'R5MA6GLYNTB7AJZGEQBVJ35SP7YTW2VIDE6XJPY'),
    smm7=('2025-08-01', SMM+'103455139'),
    smm8=('2025-08-29', SMM+'103505762'),
    smm9=('2025-09-30', SMM+'103557995'),
    smm10=('2025-10-31', SMM+'103599641'),
    smm6i=('2025-07-25', SMM+'103441449'),
    smm7i=('2025-08-22', SMM+'103493509'),
    smm8i=('2025-09-30', SMM+'103544906'),
    smm9i=('2025-10-22', SMM+'103582232'),
    mofc=('2025-08-11', 'https://price.mofcom.gov.cn/article/yjzx/hyzx/hskc/202508/63481.html'),
    news=('2025-08-14', 'https://www.nbd.com.cn/articles/2025-08-14/4012995.html'),
    stcn2=('2026-08-26', 'https://www.stcn.com/article/detail/4126764.html'))
PDF = dict(
    igo2=('2025-07-30', ASX+'20250730/pdf/06m92l8wvl3860.pdf', (1,4,11)),
    igo3=('2025-10-30', 'https://www.igo.com.au/site/PDF/8429b1b4-4add-4542-83aa-ada2164d6e9e/1Q26QuarterlyActivitiesReport', (1,3,10)),
    igo5=('2026-04-24', ASX+'20260424/pdf/06yt6pymx1z5vc.pdf', (1,13)),
    xz=('2025-09-07', 'https://www.xzfutures.com/files/document/20250907/6389286364589746096751795.pdf', (1,13)))
PLAN = dict(roles=la.PLAN['roles'], paths=la.PLAN['paths'], months=la.PLAN['dates'][-4:],
            rounding_t=la.PLAN['tonnes'], import_lags=[0,1,2,3], clocks=['month','daily'],
            cases=['draw','preserve'], unit='tonnes of carbonate equivalent, conditional 1:1 yield ceiling',
            note='Additional national import excess versus June, net of anything already counted. '
                 'Neither actual plant deliveries nor an identified supply shock.')


def sources(home):
    """Use archived responses, not the possibly revised web versions or cached parsed text."""
    from bs4 import BeautifulSoup
    from pypdf import PdfReader
    meta, text = {}, {}
    for key, (day, url, *pages) in {**PAGES, **PDF}.items():
        item = read(home/(key+'.json'))
        path = home/(key+('.pdf' if pages else '.html'))
        require(item['url']==url==item['final'] and digest(path)==item['sha']
                and path.stat().st_size==item['bytes'] and path.name==item['filename']
                and datetime.fromisoformat(item['time_utc']).date()>=date.fromisoformat(day),
                f'Wrong source: {key}')
        meta[key] = dict(publication=day, url=url, retrieved=item['time_utc'], sha256=item['sha'],
                         bytes=item['bytes'], pages=list(pages[0]) if pages else [])
        if pages:
            pdf = PdfReader(path)
            text[key] = {j:re.sub(r'\s+', ' ', pdf.pages[j-1].extract_text()) for j in pages[0]}
            stamp = date.fromisoformat(day).strftime('%d/%m/%Y') if key.startswith('igo') else '2025 年 9 月 7 日'
            require(stamp in text[key][1], key)
        else:
            html = BeautifulSoup(path.read_text(encoding='utf-8-sig'),'html.parser')
            text[key] = ''.join(html.stripped_strings)
            stamp = day if key!='mofc' else '新华财经北京8月11日电'
            require(stamp in text[key], key)
    return meta, text


def imports(text):
    table = []
    for j in range(6,10):
        pattern = (rf'2025年{j}月锂辉石进口总量约为([\d.]+)万吨，环比[^，]*，折合(?:约为)?([\d.]+)万吨LCE'
                   if j!=9 else r'2025年9月中国锂辉石进口量达([\d.]+)万实物吨，环比[^，]*，折合碳酸锂当量（LCE）约([\d.]+)万吨')
        matches = set(re.findall(pattern,text[f'smm{j}i']))
        require(len(matches)==1, f'Unique import reading {j}')
        ore,lce = matches.pop()
        require(0.<float(lce)<float(ore) and '.' in lce, 'Physical vs equivalent tonnes')
        table.append(dict(month=f'2025-{j:02}', physical_t=round(float(ore)*1e4), lce_t=round(float(lce)*1e4),
                          half_t=5000.*10.**(-len(lce.split('.')[1]))))
    return table


def mine(text):
    # IGO fiscal quarters: 4Q25 ends June 2025, 1Q26 ends September 2025.
    source = {}
    for key,page,labels in [('igo2',11,'1Q25 2Q25 3Q25 4Q25'),('igo3',10,'2Q25 3Q25 4Q25 1Q26'),
                            ('igo5',13,'4Q25 1Q26 2Q26 3Q26')]:
        raw = text[key][page]
        require(labels in raw and 'Greenbushes' in raw and '100%' in raw, key)
        def column(label):
            m = re.search('Spodumene '+label+r' t ((?:[\d,]+ ){4})',raw)
            require(m, key+' '+label)
            return [int(v.replace(',','')) for v in m[1].split()]
        for quarter,p,s in zip(labels.split(),column('production'),column('sales'),strict=True):
            require((p,s)==source.setdefault(quarter,(p,s)) and min(p,s)>0, 'Report overlap')
    require('port congestion' in text['igo2'][4] and 'inventory draw down' in text['igo3'][3],
            'Evidence for transport delay and stock release')
    table = [dict(fiscal=q, production_t=p, sales_t=s, net_t=p-s) for q,(p,s) in source.items()]
    selected = np.array([source[q] for q in ('3Q25','4Q25','1Q26','2Q26','3Q26')])
    net = selected[:,0]-selected[:,1]
    return dict(quarters=len(source), overlap_checks=12-len(source),
                june_sales_to_output=float(selected[1,1]/selected[1,0]),
                sep_sales_to_output=float(selected[2,1]/selected[2,0]),
                opening_floor_vs_h1=float(max(0,-np.cumsum(net).min())/selected[:2,0].sum()),
                rebuild_vs_h1_draw=float(net[2:].sum()/(-net[:2].sum()))),table


def observations(text, survey):
    for key, token in [('mofc','8月9日到期后已暂停开采作业'),('news','8月10日起'),
                       ('stcn2','2025年8月9日采矿证到期后矿山处于停产状态'),
                       ('smm6','锂云母端碳酸锂总产出持续增量'),('smm7','产线检修'),
                       ('smm8','矿石库存及零单采购'),('smm9','矿石库存的不断消化'),
                       ('smm10','积极采购、提升开工率')]:
        require(token in text[key], key)
    rates = []
    for j in range(7,11):
        m = re.search(r'锂云母端碳酸锂：总产量环比(下降|增加)(\d+)%',text[f'smm{j}'])
        require(m, 'Mica change')
        rates.append(int(m[2])*(-1 if m[1]=='下降' else 1)/100.)
    reported = np.array(rates)
    eps = PLAN['rounding_t']
    lo,hi = [(survey[1:,1]+a)/(survey[:-1,1]-a) for a in [-eps,eps]]
    require(np.all((1.+reported[:3]-.005<=hi) & (1.+reported[:3]+.005>=lo)), 'Survey compatibility')
    xz = re.search(r'截至8月31日，锂盐厂锂精矿库存(\d+)万吨LCE，库存([\d.]+)个月',
                   text['xz'][13].replace(' ',''))
    require(xz and float(xz[2])>0, 'Plant stock benchmark')
    return dict(mine_report_span_days=(date.fromisoformat(PAGES['stcn2'][0])-date(2025,8,10)).days,
                survey_matches=3,
                october_vs_august=[float(np.prod(1.+reported[2:]+v)) for v in [-.005,.005]],
                october_vs_june=[float((survey[-1,1]+a)/(survey[0,1]-a)*(1.+reported[-1]+v))
                                 for a,v in [(-eps,-.005),(eps,.005)]]), int(xz[1])*10000


def available(values, half, days, lag):
    """Low and high cumulative amounts of eligible excess LCE, allowing display precision only."""
    require(lag in PLAN['import_lags'] and values.shape==half.shape==(4,) and days.shape==(3,)
            and (values>half).all() and (half>=0).all(), 'Import inputs')
    bounds = []
    for direction in (-1.,1.):
        delta = values[1:]+direction*half[1:] - days*(values[0]-direction*half[0])
        require(np.all(delta>=0), 'Negative import change needs a separate accounting rule')
        bounds.append(np.cumsum(np.r_[np.zeros(lag),delta][:3]))
    return bounds


def fraction(need, eligible):
    """Min constant effective fraction, all prefix balances nonnegative; inf if too late."""
    require(need.ndim==2 and need.shape[1:]==eligible.shape and (eligible>=0).all() and
            np.isfinite(need).all() and np.isfinite(eligible).all(), 'Prefix dimensions')
    ratio = np.divide(np.maximum(need,0.),eligible,where=eligible>0,
                      out=np.where(need>0.,np.inf,0.))
    return ratio.max(1)


def analyze(table, survey, raw, benchmark, previous):
    values = np.array([r['lce_t'] for r in table],float)
    half = np.array([r['half_t'] for r in table])
    data = {(r['role'],r['clock'],int(r['path']),r['date']):
            (float(r['initial']),float(r['low']),float(r['high'])) for r in raw if r['route']=='sc'}
    n = PLAN['paths']
    require(len(data)==n*3*2*2 and len(raw)==n*3*2*2*2,'All archived rows')
    report, rows1 = {},[]
    scale = survey[0,0]+PLAN['rounding_t']
    for role in PLAN['roles']:
        report[role] = {}
        for clock in PLAN['clocks']:
            days = np.ones(3) if clock=='month' else np.array([31.,31.,30.])/30.
            x = np.array([[data[role,clock,i,t] for t in PLAN['months'][1:]] for i in range(n)])
            initial, low, high = x.transpose(2,0,1)
            require((initial==initial[:,[0]]).all() and (low<=high).all(), 'Matching start')
            ref = previous['cases'][role]['ledger'][clock]['sc']
            np.testing.assert_allclose(la.box(np.max(low-initial,axis=1)),ref['need'],rtol=0,atol=1.e-12)
            # Difference of adjacent lower prefixes is sharp: the same June level is favourable.
            sep = (low[:,2]-low[:,1])*scale
            aug = initial[:,1]-low[:,1]
            require(np.all(aug>=0.) and np.all(sep>0.),'August can be reached, September needs stock')
            report[role][clock] = dict(august_reset_fraction=la.box(sep/benchmark))
            for case in PLAN['cases']:
                need = (low-(initial if case=='draw' else 0.))*scale
                result = report[role][clock][case] = {}
                for lag in PLAN['import_lags']:
                    smaller, larger = available(values,half,days,lag)
                    a,b = fraction(need,larger),fraction(need,smaller)
                    finite = np.isfinite(a)
                    require(np.all(a<=b) and np.array_equal(finite,np.isfinite(b)), 'Ordered bounds')
                    result[str(lag)] = dict(
                        late=int((~finite).sum()), within=int((a<=1.).sum()),
                        most_favourable=la.box(a[finite]) if finite.any() else None,
                        less_imports=la.box(b[finite]) if finite.any() else None)
                    for i in range(n):
                        rows1.append(dict(role=role,clock=clock,path=i,stock=case,lag=lag,
                            jul_need=need[i,0],aug_need=need[i,1],sep_need=need[i,2],
                            late=int(not finite[i]),more=a[i] if finite[i] else '',
                            less=b[i] if finite[i] else '',sep_reset=sep[i]/benchmark))
    return report,rows1


def validate(v):
    check_hashes(v,FILES)
    require(v['plan']==PLAN and set(v['sources'])==set(PAGES)|set(PDF)
            and list(v['cases'])==list(PLAN['roles']), 'Coverage')
    for k,(day,url,*pages) in {**PAGES,**PDF}.items():
        s = v['sources'][k]
        require(s['url']==url and s['publication']==day and s['bytes']>0
                and s['pages']==(list(pages[0]) if pages else []) and
                re.fullmatch('[0-9a-f]{64}',s['sha256']), 'Source register')
    mine1 = v['greenbushes']
    require(mine1['quarters']==7 and mine1['overlap_checks']==5
            and mine1['june_sales_to_output']>1>mine1['sep_sales_to_output']>0
            and 0<mine1['opening_floor_vs_h1']<1 and 0<mine1['rebuild_vs_h1_draw']<1,
            'Mine reporting periods and balances')
    m = v['mica']
    require(m['survey_matches']==3 and m['mine_report_span_days']==381 and
            0<m['october_vs_june'][0]<m['october_vs_june'][1]<m['october_vs_august'][0]
            <m['october_vs_august'][1]<1., 'Date and output ranges')
    for role in PLAN['roles']:
        for clock in PLAN['clocks']:
            d = v['cases'][role][clock]
            require(0<d['august_reset_fraction'][0]<=d['august_reset_fraction'][-1]<1,'Reset')
            for case in PLAN['cases']:
                last = 0.
                for lag in PLAN['import_lags']:
                    result = d[case][str(lag)]
                    lo,hi = result['most_favourable'],result['less_imports']
                    n = PLAN['paths']
                    if result['late']==n:
                        require(lo is hi is None and result['within']==0, 'Timing failure')
                        last = np.inf
                    else:
                        require(result['late']==0 and 0<=result['within']<=n and len(lo)==len(hi)==3 and
                                lo==sorted(lo) and hi==sorted(hi) and np.all(np.array(lo)<=hi)
                                and last<=lo[0] and np.isfinite(hi).all() and
                                (lo[-1]<=1.)==(result['within']==n), 'Envelope and count')
                        last = lo[0]
    return v


def run(base,out):
    private_directory(out)
    previous = la.validate(read(la.OUT))
    source = base/'高库存持续降载_20261223/降载证据A'
    meta,text = sources(source)
    q = la.panel(base)[0][-4:]
    table = imports(text)
    project,flows = mine(text)
    mica,benchmark = observations(text,q)
    raw = rows(base/'库存产线_20261223/设备核对B/materials.csv',previous['local_sha256']['materials.csv'])
    summary,paths = analyze(table,q,raw,benchmark,previous)
    v = dict(plan=PLAN,sha256_lf=fingerprints(FILES),sources=meta,mica=mica,
             greenbushes=project,cases=summary)
    return finish(out,validate(v),{'imports.csv':table,'project.csv':flows,'scenarios.csv':paths})


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--base',type=Path,required=True)
    cli.add_argument('--out',type=Path,required=True)
    cli.add_argument('--publish',action='store_true')
    args = cli.parse_args()
    value = run(args.base,args.out)
    if args.publish:
        write_json(OUT,value)
