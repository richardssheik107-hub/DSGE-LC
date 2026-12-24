"""Reopen dated prices, output and an interval-only chart without fitting a model."""
import argparse
from datetime import date, datetime, timedelta
import json
import math
from pathlib import Path
import re

from .record import (ROOT, VERIFY, check_hashes, close, digest, doc, fingerprints, finish,
                     intake, mapped, measurement, months, private_directory, read, require,
                     rows, write_json)

REG = ROOT/'references/lc_evidence_late_overlap_20261225.json'
OUT = VERIFY/REG.name
PLAN = read(REG)
ANCHORS = months(PLAN['reference'],PLAN['extension'][1])
BRIDGE = months(*PLAN['overlap'])
RESERVE = PLAN['reserved_from']
CHAIN = ROOT/'data/derived/nbs_monthly_chain_2020-01_2026-11.csv'
NBS = ROOT/'data/public_downloads/nbs_monthly_price_indices.csv'
FUTURES = ROOT/PLAN['futures']['source']
PLANT = VERIFY/'lc_evidence_plant_coverage_20261220.json'
TARGET = VERIFY/'lc_evidence_contract_target_20261223.json'
FRONTIER = VERIFY/'lc_evidence_supply_frontier_20261223.json'
FILES = [REG,CHAIN,NBS,FUTURES,PLANT,TARGET,FRONTIER,doc('measurement'),doc('intake'),
         doc('gfex_extra'),Path(__file__).with_name('supply_frontier.py'),Path(__file__).resolve()]
SCHEMA = 'month day contract spot close settle cpi q sc mica salt recycle stock_smm stock_mysteel chart_date chart_lo chart_mid chart_hi'.split()
TABLES = ['levels.csv','weekly_interval.csv','spot_bridge.csv','quotes.csv','daily_check.csv']
LAYER = ['other','downstream','smelter']


def spot_book(path):
    from openpyxl import load_workbook
    spec = PLAN['spot']
    require(digest(path)==spec['sha256'],'Unexpected spot workbook')
    wb = load_workbook(path,read_only=True,data_only=True)
    result = {}
    try:
        sheet = wb[spec['sheet']]
        it = sheet.iter_rows(min_row=3,max_col=6,values_only=True)
        require(next(it)[5]==spec['header'],'Battery grade')
        for day,*_,v in it:
            if not isinstance(day,datetime):
                continue
            d = day.date().isoformat()
            if d>=RESERVE:  # No reserved price in any computation or output.
                break
            if d<'2023-07-21' or v is None:
                continue
            price = float(v)*spec['scale']
            require(d not in result and price>0 and math.isfinite(price),'Daily spot support')
            result[d] = price
    finally:
        wb.close()
    return result


def sources(home):
    """Retain all date keys; discard quotes outside the declared calendar immediately."""
    reg = mapped(read(FUTURES)['files'],'name')
    data,calendar,last = {},set(),{}
    for month in months('2024-01','2026-09'):
        code = 'LC'+month[2:].replace('-','')
        name = 'sina_'+code.lower()+'.txt'
        meta = reg[name]
        file = home/'补采_期货'/name
        require(meta['url'].endswith('symbol='+code) and digest(file)==meta['sha256'],'Source '+name)
        match = re.search(r'var _'+code.lower()+r'=\((\[.*\])\);',file.read_text(encoding='utf8'),re.S)
        days = []
        for row in json.loads(match[1]):
            day = date.fromisoformat(row['d']).isoformat()
            days.append(day)
            if day<RESERVE:
                data[code,day] = row
        require(days==sorted(set(days)) and days[0]==meta['sample_span'][0]
                and max(d for d in days if d<='2025-09-30')==meta['sample_span'][1],'Raw dates')
        calendar.update(days)
        last[code] = days[-1]
    return data,sorted(calendar),last


def quote(row):
    o,h,l,c,v,p,s = (float(row[k]) for k in 'ohlcvps')
    require(all(a.is_integer() for a in (o,h,l,c,v,p,s)) and 0<l<=min(o,c)<=max(o,c)<=h and
            v>0 and min(p,s)>0,'LC quote fields')
    return int(c),int(s),bool(l<=s<=h)


def prices(base,home,path):
    spot = spot_book(path)
    raw,days,last = sources(home)
    daily = mapped(measurement(home,'daily_local.csv','计算结果'),'date')
    old = rows(home/'补采_期货/数据表/market.csv',read(doc('gfex_extra'))['local_sha256']['market.csv'])
    bars = {(v['contract'],v['trade_date']):v for v in old}
    targets = mapped(rows(base/'夜间推进_20261223/合约终值_D/contracts.csv',
                          read(TARGET)['local_sha256']['contracts.csv']),'contract')
    overlap = []
    for d in days:
        if d>'2025-09-30':
            break
        p = float(daily[d]['P'])
        alt = spot.get(d)
        flag = 'missing' if alt is None else ('equal' if abs(p-alt)<1.e-6 else 'different')
        overlap.append(dict(day=d,source=p,alternative=alt,status=flag))
    scope = months(BRIDGE[0],ANCHORS[-1])
    calendar = {m:[d for d in days if d[:7]==m] for m in months(scope[0],RESERVE[:7])}
    records,completed = [],[]
    for month in scope:
        nxt = list(calendar)[list(calendar).index(month)+1]
        code = 'LC'+nxt[2:].replace('-','')
        day = calendar[month][9]
        c,s,in_range = quote(raw[code,day])
        p = spot[day]
        if month in BRIDGE:
            close(p,float(daily[day]['P']))
            oldbar = bars[code,day]
            require((c,s)==(int(oldbar['close_price']),int(oldbar['settlement_price'])),'Overlap F')
            if code in targets:
                row = targets[code]
                require(day==row['start'] and calendar[nxt][9]==row['expiry'],'Original target')
                for price,key in zip([c,s,p],['close10','settle10','spot10'],strict=True):
                    close(price,float(row[key]))
        else:
            for d in calendar[month]:
                a,b,ok = quote(raw[code,d])
                completed.append(dict(day=d,contract=code,spot=spot[d],close=a,settle=b,in_range=ok))
        proxy,observed = calendar[nxt][9],last[code]
        require(day<observed and observed[:7]==nxt and
                ((code,observed) in raw or observed>=RESERVE),'Maturity month')
        records.append(dict(month=month,day=day,contract=code,spot=p,close=c,settle=s,
                            settle_in_range=in_range,proxy=proxy,last_bar=observed,
                            proxy_equals_last=proxy==observed,
                            proxy_spot=spot[proxy] if proxy<RESERVE else None,
                            last_bar_spot=spot[observed] if observed<RESERVE else None))
    info = dict(bridge=len(overlap),equal=sum(r['status']=='equal' for r in overlap),
                missing=sum(r['status']=='missing' for r in overlap),anchor_equal=len(BRIDGE),
                added_days=len(completed),added_flagged=sum(not r['in_range'] for r in completed),
                maturity_mismatches=[r['contract'] for r in records if not r['proxy_equals_last']],
                withheld=[r['contract'] for r in records if r['proxy_spot'] is None],
                raw_files=len(last),d10=[r['day'] for r in records if r['month'] in ANCHORS])
    return records,overlap,completed,info


def deflators():
    direct = mapped([r for r in rows(NBS) if r['series']=='CPI' and r['measure']=='mom'],'month')
    chain = mapped(rows(CHAIN),'month')
    out,value = {},1.
    for m in months('2020-01',ANCHORS[-1]):
        if m!='2020-01':
            value *= 1+float(direct[m]['rate_pct'])/100
        close(value,float(chain[m]['cpi_chain_2020_01']),2.e-10)
        out[m] = value
    require(chain['2026-01']['basket_changed']=='1','CPI break')
    return out


def bounds(height,span,unit=0.12):
    """One PDF grid step at each stack edge and each end of the axis."""
    e = 2*unit
    require(height>e and height<span and span>e,'Positive internal layer')
    return (160000*(height-e)/(span+e),160000*height/span,160000*(height+e)/(span-e))


def dates(xs,ticks,known):
    # Monthly ticks anchor distances, not the day number of the first week.
    calendar = [date.fromisoformat(t+'-01') for t in months('2025-03','2026-02')]
    origin = calendar[0]
    width = (ticks[-1]-ticks[0])/(calendar[-1]-origin).days
    require(max(abs((t-ticks[0])/width-(d-origin).days) for d,t in zip(calendar,ticks,strict=True))
            <.2,'X axis dates')
    elapsed = [(x-xs[0])/width for x in xs]
    err = max(abs(y-round(y)) for y in elapsed)
    require(err<.2 and all(b>a for a,b in zip(xs,xs[1:])),'Date geometry')
    choices = []
    for i in range(31):
        stamps = [(origin+timedelta(days=i+round(y))).isoformat() for y in elapsed]
        earlier = [t for t in stamps if t<'2025-10-01']
        if earlier==[k for k in sorted(known) if k>=stamps[0]]:
            choices.append(stamps)
    require(len(choices)==1,'Date ambiguous')
    return choices[0],err


def extract(pdf,known):
    import pdfplumber
    with pdfplumber.open(pdf) as d:
        page = d.pages[16]
        words = page.extract_words()
        require(page.width==960 and page.height==540 and
                any('碳酸锂周度库存' in w['text'] for w in words),'Chart and page')
        # Match each swatch to its printed label before comparing to known figures.
        swatches = sorted((r['x1'],r['non_stroking_color']) for r in page.rects
                          if r['fill'] and 640<r['x0']<720 and 280<r['top']<283)
        legend = sorted((w['x0'],w['text']) for w in words if 650<w['x0']<738 and 277<w['top']<283)
        require([v for _,v in legend]==['其他','下游','冶炼厂'] and len(swatches)==3 and
                all(0<x-y<5 for (x,_),(y,_) in zip(legend,swatches,strict=True)),'Chart legend')
        layers = [[r for r in page.rects if r['fill'] and r['non_stroking_color']==color and
                   532<r['x0']<879 and 125<r['top']<255] for _,color in swatches]
        require(all(len(b)==49 for b in layers),'Weekly columns')
        axis = {int(w['text']):(w['top']+w['bottom'])/2 for w in words
                if 498<w['x0']<526 and 122<w['top']<257}
        require(sorted(axis)==list(range(0,160001,20000)),'Printed y ticks')
        span = axis[0]-axis[160000]
        require(max(abs(axis[0]-k*span/160000-y) for k,y in axis.items())<.12,'Y axis')
        ticks = sorted(r['x0'] for r in page.lines if 530<r['x0']<881 and
                       abs(r['top']-axis[0])<.01 and r['height']>0)
        require([w['text'] for w in sorted(words,key=lambda w:w['x0'])
                 if 520<w['x0']<880 and 259<w['top']<261]==
                [m[2:].replace('-','/') for m in months('2025-03','2026-02')],'Month labels')
        xs = [(r['x0']+r['x1'])/2 for r in layers[-1]]
        stamps,err = dates(xs,ticks,known)
        bars = []
        for day,stack in zip(stamps,zip(*layers,strict=True),strict=True):
            if day>=RESERVE:
                continue
            row = dict(date=day)
            bottom = axis[0]
            for k,r in zip(LAYER,stack,strict=True):
                close(r['x0'],stack[0]['x0'])
                close(r['x1'],stack[0]['x1'])
                close(r['bottom'],bottom,.01)
                bottom = r['top']
                close(bottom/.12,round(bottom/.12))
                for suffix,v in zip(('lo','mid','hi'),bounds(r['height'],span),strict=True):
                    row[k+'_'+suffix] = v
            bars.append(row)
    return bars,err


def inventory(home):
    pdf = home/'来源原件/TH2603.pdf'
    require(digest(pdf)==PLAN['production']['sha256'],'TH2603')
    old = mapped(intake(home,'lc_inventory.csv'),'date')
    figures = mapped(measurement(home,'stocks_local.csv','计算结果'),'date')
    weekly,err = extract(pdf,old)
    bridge = [r for r in weekly if r['date'] in old]
    require(len(bridge)==28 and weekly[28]['date']==max(figures)=='2025-10-09','Extra week')
    maximum = {k:0. for k in LAYER}
    for r in weekly[:29]:
        d = r['date']
        for k,j in zip(LAYER,('other','down','producer'),strict=True):
            original = float(figures[d][j])
            if d in old:
                close(original,float(old[d][k+'_t']))
            require(r[k+'_lo']<=original<=r[k+'_hi'],'Layer overlap')
            maximum[k] = max(maximum[k],abs(r[k+'_mid']-original))
    report = dict(page=17,layers=LAYER,first=weekly[0]['date'],last=weekly[-1]['date'],
                  total=len(weekly),common=len(bridge),test=weekly[28]['date'],max_error=maximum,
                  x_error_days=err,grid_points=.12,covered=29*3)
    return weekly,report


def build(base,book):
    from . import supply_frontier as sf
    home = base/'第一阶段_产业依据与方程检验/研究复核'
    check_hashes(read(FRONTIER),sf.FILES)
    _,_,survey,source = sf.survey(base)
    require(source['sha256']==PLAN['production']['sha256'] and sf.ROUTES==['sc','mica','salt'],
            'Output definition')
    physical = mapped(survey,'month')
    monthly = mapped(rows(base/'排产时点_20261220/库存口径/正式/monthly.csv',
                          read(PLANT)['local_sha256']['monthly.csv']),'month')
    require(max(monthly)==PLAN['reference'],'Original monthly coverage')
    quotes,overlap,daily,summary = prices(base,home,book)
    week,diagnostics = inventory(home)
    cpi = deflators()
    levels = []
    for row in quotes:
        t = row['month']
        if t not in ANCHORS:
            continue
        inv = monthly.get(t,{})
        latest = max((r for r in week if r['date'][:7]==t),key=lambda r:r['date'])
        a,b,c = (latest['smelter_'+k] for k in ('lo','mid','hi'))
        if inv:
            require(inv['book_date']==latest['date'] and a<=float(inv['book'])<=c,'September bridge')
        q = physical[t]
        total = q['sc']+q['mica']+q['salt']
        close(total,q['total']-q['recycle'])
        item = {k:row[k] for k in SCHEMA[:6]}
        item.update(cpi=cpi[t],q=total,sc=q['sc'],mica=q['mica'],salt=q['salt'],recycle=q['recycle'],
                    stock_smm=inv.get('book'),stock_mysteel=inv.get('text'),chart_date=latest['date'],
                    chart_lo=a,chart_mid=b,chart_hi=c)
        require(list(item)==SCHEMA,'Output schema')
        levels.append(item)
    require([r['month'] for r in levels]==ANCHORS,'Monthly sequence')
    diagnostics.update(dates=[r['chart_date'] for r in levels],original_missing=len(levels)-1,
                       maximum_half_width=max((r['chart_hi']-r['chart_lo'])/2 for r in levels))
    audit = dict(plan=PLAN,sha256_lf=fingerprints(FILES),schema=SCHEMA,quotes=summary,
                 inventory=diagnostics,levels=len(levels),output_overlap=4,scale_break='2026-01')
    return audit,dict(zip(TABLES,[levels,week,overlap,quotes,daily],strict=True))


def validate(v):
    check_hashes(v,FILES)
    require(v['plan']==PLAN and v['schema']==SCHEMA and v['levels']==6 and v['output_overlap']==4
            and v['scale_break']=='2026-01' and set(v['local_sha256'])==set(TABLES)
            and all(re.fullmatch('[a-f0-9]{64}',x) for x in v['local_sha256'].values()),'Inputs and scope')
    q,s = v['quotes'],v['inventory']
    require([q[k] for k in ('bridge','equal','missing','anchor_equal','added_days','added_flagged',
                            'raw_files')]==[535,526,1,17,94,0,33] and
            q['maturity_mismatches']==['LC2409','LC2505','LC2602'] and q['withheld']==['LC2603'] and
            [d[:7] for d in q['d10']]==ANCHORS,'Price bridge')
    require(s['page']==17 and s['layers']==LAYER and s['first']=='2025-03-20' and
            s['last']=='2026-02-26' and s['total']==48 and s['common']==28 and s['test']=='2025-10-09'
            and s['covered']==87 and s['x_error_days']<.2 and s['grid_points']==.12 and
            s['original_missing']==5 and [d[:7] for d in s['dates']]==ANCHORS and
            all(0<=s['max_error'][k]<200 for k in LAYER) and 0<s['maximum_half_width']<500,
            'Interval validation')
    return v


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    for key in ('base','book','out'):
        cli.add_argument('--'+key,type=Path,required=True)
    cli.add_argument('--publish',action='store_true')
    cfg = cli.parse_args()
    report,tables = build(cfg.base,cfg.book)
    private_directory(cfg.out)
    v = validate(finish(cfg.out,report,tables))
    if cfg.publish:
        write_json(OUT,v)
    print(v['quotes'],v['inventory'])
