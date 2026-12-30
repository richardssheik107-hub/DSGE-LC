"""#942. Retrospective material quotes. Never extend #935's estimation sample."""
from argparse import ArgumentParser
from datetime import date
from decimal import Decimal
from math import fsum, isfinite
from pathlib import Path
import re

from . import dispatch_formula_anchor as anchor
from . import dispatch_forecast_inputs as forecasts
from . import dispatch_industry_strip as strip
from .record import ROOT, VERIFY, digest, fingerprints, mapped, months, read, require, rows, write_json

REG = ROOT/'references/lc_evidence_dispatch_formula_quotes_20261230.json'
PUBLIC = VERIFY/REG.name
FILES = [REG, Path(__file__), ROOT/'tests/test_lc_dispatch_formula_quotes.py',
         anchor.REG, anchor.PUBLIC, anchor.prices.DESIGN, strip.REG, strip.curve.OUT,
         Path(anchor.__file__), Path(forecasts.__file__), Path(strip.__file__)]
CASES = anchor.CASES
PERIODS = months('2025-07', '2026-01')
PRIOR = '05475de589de9d00205e1d8661ac8c5b63c9c384377b96b1264b9c8282c9feb9'
canonical = anchor.canonical


def registration():
    p = read(REG)
    require(p['id'] == 942 and p['private_check_sha256'] == PRIOR and
            tuple(p['cases']) == CASES == ('2026-01','2025-10') and
            months(*p['coverage']) == PERIODS and len(anchor.TRAIN) == 52 and
            len(anchor.TARGETS) == 13 and not set(CASES).intersection(anchor.prices.CAL)
            and [r['id'] for r in p['sources']['reports']] ==
            ['F044','F046','F089','F178','F182','F201'], 'Fixed #942 scope')
    return p['sources']


def ratio(pairs):
    """Input pairs are LFP then salt, in CNY per tonne on the same date."""
    require(len(pairs) and all(len(row)==2 and all(isfinite(v) and v>0 for v in row)
                               for row in pairs), 'Paired positive levels')
    q, c = zip(*pairs, strict=True)
    r = fsum(c)/fsum(q)
    require(abs(r-anchor.monthly([(y,x) for x,y in pairs])[1]) < 1e-12,
            'Mean salt divided by mean LFP')
    return r


def clocks(pairs, days, tenth):
    """Preserve exchange sessions even if a workbook has more dates."""
    require(len(days)>=10 and list(days)==sorted(set(days)) and tenth==days[9]
            and all(t[:7]==tenth[:7] for t in [*days,*pairs]) and set(days)<=set(pairs),
            'One complete calendar, original tenth and no replacement')
    return dict(d10=ratio([pairs[tenth]]), monthly=ratio([pairs[d] for d in days]),
                all_rows=ratio(list(pairs.values())))


def grid(wb, name, first, idx, cols):
    from openpyxl.utils.datetime import from_excel
    table = {}
    for i, row in enumerate(wb[name].iter_rows(min_row=first, max_col=max(cols)+1,
                                               values_only=True), first):
        t = row[idx]
        if type(t) in (int,float) and 40000 <= t <= 47000:
            t = from_excel(t,wb.epoch)
        if not isinstance(t,date) or not '2020-01' <= t.isoformat()[:7] <= '2026-06':
            continue
        day = t.isoformat()[:10]
        require(day not in table, 'Duplicate date in '+name)
        table[day] = (i, *(Decimal(str(row[j])) if type(row[j]) in (float,int)
                           and isfinite(row[j]) and row[j]>0 else None for j in cols))
    return table


def books(study, reg):
    from openpyxl import load_workbook
    base = study.parents[1]/'IC-DSGE'
    src = read(anchor.prices.DESIGN)['sources']
    panels = {}
    for k in ('smm','dw'):
        f = base/'data'/src[k]['file']
        require(digest(f)==src[k]['sha256'], '#367 original '+k)
        with f.open('rb') as stream:
            wb = load_workbook(stream,read_only=True,data_only=False,keep_links=False)
            try:
                if k=='smm':
                    s = src[k]['price_sheet']
                    require(wb[s]['C3'].value=='碳酸锂（99.5%电池级/国产,元/吨）'
                            and wb[s]['Q3'].value=='磷酸铁锂（动力型,元/吨）','SMM grades')
                    panels[k] = grid(wb,s,4,1,[16,14,15,2])
                else:
                    require(wb['正极材料']['B1'].value=='正极材料SMM'
                            and wb['正极材料']['B2'].value=='磷酸铁锂'
                            and wb['锂']['F3'].value=='SMM电池级碳酸锂','Material, not cell')
                    panels[k] = grid(wb,'正极材料',3,0,[1])
                    panels['salt'] = grid(wb,'锂',4,0,[5])
            finally:
                wb.close()
    paths = {digest(p):p for p in (base/'216').glob('*.xlsx')}
    for j,key in enumerate(reg['p216_sha256']):
        with paths[key].open('rb') as stream:
            wb = load_workbook(stream,read_only=True,data_only=False,keep_links=False)
            try:
                w = wb.active
                require([w[col].value for col in ('F1','F3','F4','B4','E4')]==
                        ['中国:价格:正极材料:磷酸铁锂(国产)','万元/吨','根据新闻整理','Wind','安泰科'],
                        '216 domestic unspecified LFP')
                alt = {k:v[1:] for k,v in grid(wb,w.title,5,0,[5,1,4]).items()}
                require(not j or panels['news']==alt, 'Two 216 sheets')
                panels['news'] = alt
            finally:
                wb.close()
    return panels


def same_days(raw, dw, lo, hi):
    dates = {d for d,v in raw.items() if lo<=d[:7]<=hi and all(v[1:])}
    common = dates & dw.keys()
    flags = [(abs(dw[d][0]-raw[d][1])<1e-5,abs(dw[d][1]-raw[d][4])<1e-5) for d in common]
    return dict(n_smm=len(dates),overlap=len(common),lfp=sum(a for a,b in flags),
                lc=sum(b for a,b in flags),both=sum(a and b for a,b in flags))


def report_page(f, n):
    import pypdfium2 as pdf
    doc = pdf.PdfDocument(f)
    p = doc[n-1]
    text = p.get_textpage()
    try:
        return re.sub(r'\s+','',text.get_text_bounded())
    finally:
        text.close()
        p.close()
        doc.close()


def reported(k,t):
    """Printed report columns. Keep the second publisher group separate."""
    if k=='F182':
        require('今日价格（截止1月29日）上月价格（12月31日）' in t,'Zhonghui dates')
        dates = ['2026-01-29','2025-12-31']
        q = r'磷酸铁锂储能型元/吨.{0,24}动力型元/吨(\d{5})(\d{5})'
        c = r'碳酸锂电池级元/吨(\d{6})(\d{6})'
    else:
        if k=='F089':
            require('01/09/2612/31/25'in t,'Dongzheng dates')
            dates = ['2026-01-09','2025-12-31']
        else:
            m = re.search(r'单位(\d{4}-\d\d-\d\d)(\d{4}-\d\d-\d\d)涨跌幅',t)
            require(m is not None,'Report dates')
            dates = m.groups()
        q = r'磷酸铁锂(?:现货均价)?[（(]动力型[)）]元/吨(\d{2},\d{3})(\d{2},\d{3})'
        c = r'电池级碳酸锂(?:现货均价)?（99\.5%）元/吨(\d{2,3},\d{3})(\d{2,3},\d{3})'
    def cols(pattern):
        hits = re.findall(pattern,t)
        require(len(hits)==1,'Unique, explicit report label')
        return [int(i.replace(',','')) for i in hits[0]]
    return list(zip(dates,cols(q),cols(c),strict=True))


def reports(study, reg, dw, old):
    home = study/'产业研报'
    index = mapped(rows(home/'产业研报本地索引_20261227.csv',reg['reports_index_sha256']),'编号')
    counts = {}
    for entry,prior in zip(reg['reports'],old,strict=True):
        k = entry['id']
        f = home/index[k]['本地相对路径']
        require(k==prior['name'] and digest(f)==entry['sha256']==index[k]['SHA256'].lower()
                and index[k]['索引日期']==entry['date']==prior['date'],'Report version')
        values = reported(k,report_page(f,entry['pdf_page']))
        for (d,q,c), item in zip(values,prior['items'],strict=True):
            require((d,q,c)==(item['day'],item['lfp'],item['lc']) and d<=entry['date'],
                    'Printed comparison without inferred dates')
            if d[:7] not in CASES:
                continue
            x,y = dw[d]
            flag = (q==x,c==y)
            require(all(flag)==item['exact'],'Retain conflicts')
            group = 'other' if k=='F182' else 'explicit'
            values_by_date = counts.setdefault(group,{})
            require(d not in values_by_date,'No duplicate printed date')
            values_by_date[d] = flag
    return {k:dict(days=len(v),both=sum(all(p) for p in v.values()),
                   salt=sum(p[1] for p in v.values())) for k,v in counts.items()}


def replay(lab, edition):
    reg = registration()
    require(edition in ('A','B') and not lab.is_relative_to(ROOT),'Private archive A or B')
    path = lab/'结构续验_20261230/配方试验/外窗对价/对价.json'
    require(digest(path)==PRIOR,'Prior independent private inspection')
    old = read(path)
    study = lab.parents[1]
    dates,_,_ = strip._sources(study,edition)
    core,_,targets,stamps = forecasts._market_rows(study,edition)
    require(stamps==old['archive_receipts'],'Unchanged #723 sources')
    archive = study/'数据归档_20261227'/('归档'+edition)
    calendar = mapped(rows(archive/'calendar.csv',reg['calendar_sha256']),'month')
    data = books(study,reg)
    dw = {d:(10000*q,10000*data['salt'][d][1]) for d,(_,q) in data['dw'].items()
          if q and d in data['salt'] and data['salt'][d][1]}
    intervals = {'all':('2020-01','2025-10'),'2025H1':('2025-01','2025-06'),
                 'Q3':('2025-07','2025-09'),'stub':('2025-10','2025-10')}
    overlap = {k:same_days(data['smm'],dw,*v) for k,v in intervals.items()}
    require(max(data['smm'])=='2025-10-10' and overlap==old['comparison'],'Overlap history')
    printed = reports(study,reg,dw,old['checks'])
    series, count = {}, {}
    for m in PERIODS:
        pre = old['months'][m]
        days = [t for t in dates if t[:7]==m]
        pairs = {t:tuple(map(float,dw[t])) for t in sorted(dw) if t[:7]==m}
        tenth = targets[m]['price_day']
        rates = clocks(pairs,days,tenth)
        require(tenth==core[m]['day'] and abs(pairs[tenth][1]-float(core[m]['spot']))<1.e-6,
                'D10 same battery carbonate in the original market panel')
        require([(v['day'],v['lfp'],v['lc'],v['session']) for v in pre['quotes']]==
                [(d,q,c,d in days) for d,(q,c) in pairs.items()],'Prior daily observations')
        for k,x in rates.items():
            require(abs(x-pre['sessions' if k=='monthly' else k]['ratio'])<1.e-12,
                    'Daily and monthly ratio replay')
        extra = set(pairs)-set(days)
        require(all(dw[d]==dw[max(t for t in dates if t<d)] for d in extra),
                'Check non-session repeated values')
        other = {t:v for t,v in data['news'].items() if t[:7]==m and v[0]}
        cal = calendar[m]
        require(len(other)==int(cal['p216_lfp_news_count']) and
                max(other)==cal['p216_lfp_news_last_day'] and
                abs(float(sum(v[0] for v in other.values())*10000/len(other))-
                    float(cal['p216_lfp_news_mean']))<1.e-5,'Archived 216 coverage')
        wind = sum(t in days and bool(v[1]) for t,v in other.items())
        unmatched = sum(t in data['smm'] and v[0]*10000==data['smm'][t][1]
                        for t,v in other.items())
        require(wind==pre['p216_wind_session_pairs'] and
                unmatched==pre['p216_vs_smmatched_LFP'],'Other grade check')
        count[m] = dict(days=len(days),extra=len(extra),news=len(other),wind_pairs=wind,
                        partial=int(cal['p216_lfp_news_partial']),news_matches=unmatched)
        series[m] = dict(rates,day=tenth,days=len(days))
    result = {k:{m:series[m][k] for m in CASES} for k in ('d10','monthly')}
    result['metadata'] = {'calendar':series,'overlap':overlap,'reports':printed}
    certificate = dict(id=942,sha256_lf=fingerprints(FILES),inputs=canonical(result),
                       prior=PRIOR,coverage=count,overlap=overlap,reports=printed)
    return result,dict(certificate,hash=canonical(certificate))


def verify(body):
    registration()
    anchor.verify(read(anchor.PUBLIC))
    require(body['id']==942 and body['sha256_lf']==fingerprints(FILES)
            and body['prior']==PRIOR and len(bytes.fromhex(body['inputs']))==32 and
            canonical({k:v for k,v in body.items() if k!='hash'})==body['hash'],
            'Portable source and aggregate receipt')
    expected = {'all':(1396,1381,1318,1333,1271),'2025H1':(117,117,103,114,100),
                'Q3':(66,66,66,66,66),'stub':(2,2,2,2,2)}
    require(body['overlap']=={k:dict(zip(('n_smm','overlap','lfp','lc','both'),v,strict=True))
                              for k,v in expected.items()},'Agreement and disagreements retained')
    require(body['reports']==dict(explicit=dict(days=7,both=6,salt=7),
                                  other=dict(days=1,both=0,salt=0)),'Distinct report scopes')
    for j,m in enumerate(PERIODS):
        n = (23,21,22,17,20,23,20)[j]
        extra = 6 if m=='2025-10' else 0
        partial = m=='2026-01'
        require(body['coverage'][m]==dict(days=n,extra=extra,news=12 if partial else n+extra,
                                          wind_pairs=10 if partial else n,partial=int(partial),
                                          news_matches=0),'Alternate source and session coverage')
    return body['overlap']


def load(lab, edition):
    """Return d10 and monthly salt/LFP maps for the two months, plus separate metadata."""
    result, body = replay(Path(lab).resolve(),edition)
    verify(body)
    require(body==read(PUBLIC),'Signed #942 input match')
    return result


def build(lab):
    a,b = [replay(Path(lab).resolve(),ed) for ed in ('A','B')]
    require(a==b,'Identical archive checks and source ratios')
    return a[1]


if __name__=='__main__':
    cli = ArgumentParser()
    cli.add_argument('--lab',type=Path)
    cli.add_argument('--publish',action='store_true')
    args = cli.parse_args()
    require(args.lab or not args.publish,'Private inputs required to publish')
    result = build(args.lab) if args.lab else read(PUBLIC)
    print(verify(result))
    if args.publish and not PUBLIC.exists():
        write_json(PUBLIC,result)
    if args.lab:
        require(result==read(PUBLIC),'Private recomputation')
