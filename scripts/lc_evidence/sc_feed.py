"""National spodumene feed evidence. Never insert a customs line into a plant ledger."""
import argparse
from collections import defaultdict
from datetime import date,datetime,timezone
from decimal import Decimal
from pathlib import Path
import re
import subprocess
import time

import numpy as np

from . import route_scale as rs, supply_duration as prior
from .record import (ROOT,VERIFY,check_hashes,digest,fingerprints,finish,mapped,months,
                     private_directory,read,require,rows,write_json)

DOC = ROOT/'references/lc_evidence_sc_feed_20261225.json'
OUT = VERIFY/DOC.name
REG = read(DOC)
PLAN,SOURCES = REG['plan'],REG['sources']
DATES = months(*PLAN['range'])
TIMES = months(*PLAN['timing'])
TH = ['th2505','th2509','th2603','th0723','th0828']
FILES = list(dict.fromkeys([*rs.FILES,rs.OUT,*prior.FILES,prior.OUT,DOC,Path(__file__).resolve()]))
TABLES = ['monthly.csv','blocks.csv','versions.csv','greenbushes.csv','matched.csv','screen.csv',
          'notes.csv','sources.csv']


def fetch(folder):
    """Optional fresh retrieval of the public source files. Record changes; never overwrite."""
    import requests
    private_directory(folder)
    different = []
    for k,r in SOURCES.items():
        file = folder/r['filename']
        now = datetime.now(timezone.utc).isoformat()
        try:
            response = requests.get(r['url'],timeout=45)
            data = response.content
            with file.open('xb') as f:
                f.write(data)
            meta = dict(url=r['url'],final=response.url,status=response.status_code,time=now,
                        size=len(data),sha256=digest(file),type=response.headers.get('Content-Type'),
                        filename=file.name)
            if meta['sha256']!=r['sha256'] or meta['status']!=200:
                different.append(k)
        except requests.RequestException as err:
            meta = dict(url=r['url'],time=now,error=str(err))
            different.append(k)
        write_json(folder/(k+'.meta'),meta)
        time.sleep(2.)
    require(not different,'Different or unavailable responses; archive separately: '+str(different))


def sources(folder):
    from bs4 import BeautifulSoup
    pdf,html = {},{}
    for key,r in SOURCES.items():
        file = folder/r['filename']
        receipt = read(folder/(key+'.meta'))
        require(all(r[k]==receipt[k] for k in ('url','status','filename','sha256','size')) and
                r['url']==receipt['final'] and file.stat().st_size==r['size'] and
                digest(file)==r['sha256'] and r['status']==200,'Source mismatch '+key)
        if r['pages']:
            body = subprocess.check_output(['pdftotext','-layout','-enc','UTF-8',str(file),'-'],
                                           stderr=subprocess.DEVNULL).decode('utf8').split('\f')
            pdf[key] = {j:body[j-1] for j in r['pages']}
            if len(r['issued'])==10:
                d = date.fromisoformat(r['issued'])
                header = re.sub(r'\s+','',body[0]).replace('年','/').replace('月','/').replace('日','/')
                require(any(a in header for a in (d.strftime('%d/%m/%Y'),d.strftime('%Y/%m/%d'),
                         f'{d.year}/{d.month}/{d.day}')), 'Publication date '+key)
        else:
            page = BeautifulSoup(file.read_text(encoding='utf-8-sig'),'html.parser')
            text = re.sub(r'\s+','',''.join(page.stripped_strings))
            require(r['issued'] in text,'Article release '+key)
            html[key] = text.split('QQ空间',1)[1][:1250] if key.startswith('smm') else text
    return pdf,html


def print_rows(page,fields):
    found = {}
    for line in page.splitlines():
        m = re.search(r'(202[456])/(\d{1,2})/(\d{1,2})\s+(.+)$',line)
        if not m:
            continue
        t = f'{m[1]}-{int(m[2]):02d}'
        if t not in DATES:
            continue
        parts = m[4].split()
        if fields==4 and t=='2024-12' and len(parts)==2:
            # The oldest row on the August 2026 table omits both MoM percentages.
            parts = [parts[0],'',parts[1],'']
        day = date(int(m[1]),int(m[2]),int(m[3]))
        require(t not in found and date.fromordinal(day.toordinal()+1).day==1 and
                len(parts)==fields,'Dated row '+t)
        found[t] = parts
    return found


def tables(pdf):
    version = []
    data = defaultdict(dict)
    revisions = []
    for key in TH:
        for p,text in pdf[key].items():
            if p==14:
                continue
            tag = {5:'氢氧化锂平衡表',7:'锂精矿进口量',8:'样本矿山产量'}[p]
            require(tag in text,'Wrong report page '+key)
            panel = print_rows(text,4 if p==8 else 6)
            require(sorted(panel)==months(min(panel),max(panel)),'Hole in printed series')
            for t,values in panel.items():
                if p==8:
                    fields = dict(domestic_sample=int(values[2]))
                    if values[3]:
                        require(values[1].endswith('%') and values[3].endswith('%'),'Mine units')
                        fields['sample_mom_pct']=float(values[3][:-1])
                    else:
                        require((key,t)==('th0828','2024-12'),'Expected missing growth only')
                elif p==7:
                    fields = dict(zip(['conc_t','au_conc_t','br_conc_t','conc_usd_t',
                                       'au_usd_t','br_usd_t'],map(int,values),strict=True))
                    require(fields['conc_t']>=fields['au_conc_t']+fields['br_conc_t']>0,'Origins')
                else:
                    # Only the first column. Do not splice cumulative balances across rebased reports.
                    fields = dict(hydroxide_supply=int(values[0]))
                for name,value in fields.items():
                    if name in data[t] and data[t][name]!=value:
                        revisions.append([t,key,name])
                    data[t][name]=value
                    version.append(dict(month=t,source=key,issued=SOURCES[key]['issued'],page=p,
                                        field=name,value=value))
                data[t][{5:'oh_source',7:'trade_source',8:'mine_source'}[p]]=key
    require(sorted(data)==DATES and all(len(v)==12 for v in data.values()),'Monthly coverage')
    for a,b in zip(DATES,DATES[1:]):
        r = 100.*(data[b]['domestic_sample']/data[a]['domestic_sample']-1.)
        require(abs(r-data[b]['sample_mom_pct'])<=.00500001,'Sample change '+b)
    return data,version,revisions


def scaled(value,unit):
    v = Decimal(value)
    multiplier = 10000 if unit=='万' else 1
    return float(v*multiplier),float(Decimal(10)**v.as_tuple().exponent*multiplier/2)


NUMBER = r'(\d+(?:\.\d+)?)(万?)(?:实物)?吨'


def smm(text):
    """Keep the two reported Jan-Feb flows separate only where there are explicit monthly amounts."""
    records,blocks = {},[]
    def emit(key,dates,physical,lce,pooled=None):
        scope = 'concentrate' if dates[0]<'2025-01' else 'spodumene_including_ore'
        physical_sum = sum(v for v,_ in physical)
        gross,half = pooled or (physical_sum,sum(h for _,h in physical))
        require(abs(physical_sum-gross)<=half+sum(h for _,h in physical) and 0<lce[0]<gross,
                'Gross and equivalent tonnes '+key)
        blocks.append(dict(first=dates[0],last=dates[-1],source=key,physical_t=gross,half_t=half,
                           lce_t=lce[0],lce_half_t=lce[1],scope=scope))
        for t,(value,bound) in zip(dates,physical,strict=True):
            require(t not in records and SOURCES[key]['issued'][:7]>t,'Release chronology '+key)
            records[t] = dict(smm_source=key,smm_issued=SOURCES[key]['issued'],smm_scope=scope,
                              smm_physical_t=value,smm_physical_half_t=bound,
                              smm_lce_t=lce[0] if len(dates)==1 else '',
                              smm_lce_half_t=lce[1] if len(dates)==1 else '')
    for t in DATES:
        key = 'smm'+t[2:].replace('-','')
        if t=='2024-12':
            key += 'b'
        if t in ('2025-04','2025-05'):
            key += 'a'
        if t in ('2025-02','2026-02'):
            continue
        page = text[key]
        if t=='2025-01':
            u = re.search(r'1-2月国内锂辉石进口共计'+NUMBER+r'，折合碳酸锂当量为'+NUMBER,page)
            own = []
            for j in '12':
                value, = set(re.findall(j+r'月锂矿进口([\d.]+)万',page))
                own.append(scaled(value,'万'))
            emit(key,[t,'2025-02'],own,scaled(*u.groups()[2:]),scaled(*u.groups()[:2]))
        elif t=='2026-01':
            for j in [1,2]:
                u = re.search(f'{j}月进口'+NUMBER+r'[^；。]*?折合碳酸锂当量约?'+NUMBER,page)
                emit(key,[f'2026-0{j}'],[scaled(*u.groups()[:2])],scaled(*u.groups()[2:]))
        else:
            if t<'2025-01':
                pattern = r'国内锂精矿进口总?量约为'+NUMBER+r'[,，]折合(?:LCE当量|碳酸锂(?:当量)?)约?为'+NUMBER
            else:
                pattern = (str(int(t[-2:]))+r'月[^。；]{0,19}?锂辉石进口[^。；]{0,28}?'+NUMBER+
                           r'[^。；]{0,220}?折合(?:碳酸锂当量(?:（LCE）)?|LCE)?约?为?'+NUMBER)
            if t=='2026-05':
                pattern = r'5月锂辉石进口量级[^。]*?达'+NUMBER+r'.{0,300}?来矿折合碳酸锂当量'+NUMBER
            u = re.search(pattern,page)
            require(u is not None,'Source wording '+t)
            emit(key,[t],[scaled(*u.groups()[:2])],scaled(*u.groups()[2:]))
    require(list(records)==DATES and len(blocks)==24,'Monthly versus pooled readings')
    return records,blocks


def cross_checks(pdf,html,tables,ore):
    def compact(k,p):
        return re.sub(r'\s+','',pdf[k][p])
    require('新增子目2530.9092' in compact('hsdoc',2) and 'ex2530.90992530.9092' in compact('hsdoc',2)
            and '25309092锂辉石' in compact('hs25',4) and '新口径数据与旧口径数据不做统计对比' in html['mysteel'],
            'New tariff heading, no official continuous customs growth')
    require('折合LCE当量约为4.7吨' in html['smm2412'] and
            '折合碳酸锂为4.7万吨LCE' in compact('yh2412',9) and
            ore['2024-12']['smm_lce_t']==47000., 'December unit conflict')
    notes = []
    def add(key,page,month,label,value,unit):
        notes.append(dict(source=key,page=page,month=month,label=label,value=value,unit=unit))
    add('smm2412','','2024-12','excluded_unit_conflict',4.7,'printed_t')
    add('yh2412',9,'2024-12','corroborates_smm2412b',4.7,'10kt_LCE')
    for key,page,t in [('hc2505',5,'2025-04'),('hc2606',6,'2026-05')]:
        number = tables[t]['domestic_sample']
        require('中国样本锂矿资源产量（碳酸锂当量，吨）' in compact(key,5) and
                f'样本锂辉石产量{number}吨' in compact(key,page),'Mine sample cross-check')
        add(key,page,t,'matched_sample',number,'t_LCE')
    page = compact('hc2505',5)
    require('锂盐厂锂矿月度库存为9.12万吨' in page and '仓库库存5.1万吨' in page
            and '贸易商库存8.5万吨' in page and '不含工厂原料库存' in page,'Stock scope')
    add('hc2505',5,'2025-04-30','salt_plant_ore_unspecified_grade',9.12,'reported_10kt')
    add('hc2505',5,'2025-05-23','warehouse_ex_factory',5.1,'reported_10kt')
    add('hc2505',5,'2025-05-23','trader_ex_factory',8.5,'reported_10kt')
    require('5月25日-5月31日' in compact('hc2606',6) and '澳洲锂精矿发运至中国总量4.8万吨'
            in compact('hc2606',6),'Weekly shipping scope')
    add('hc2606',6,'2026-05-25/31','australia_dispatch_week',4.8,'reported_10kt')
    require('巴西' in html['smm2606'] and '原矿粉' in html['smm2606'],'Concentrate and raw ore')
    return notes


def greenbushes(pdf,previous):
    series,annual_error = {},{}
    for k,p,quarters in [('igo2409',10,['2Q24','3Q24','4Q24','1Q25']),
                         ('igo25',11,['1Q25','2Q25','3Q25','4Q25']),
                         ('igo26',14,['1Q26','2Q26','3Q26','4Q26'])]:
        body = ' '.join(pdf[k][p].split()).lower()
        require(' '.join(quarters).lower() in body and 'greenbushes' in body and '100%' in body,k)
        def column(name):
            m = re.search(name+r' ((?:[\d,.]+ ){4}[\d,.]+)',body)
            require(m is not None,k+name)
            return [float(a.replace(',','')) for a in m[1].split()]
        grade = column('grade ore mined % li2o')
        production = column('spodumene (?:concentrate )?production t')
        sales = column('spodumene (?:concentrate )?(?:sales|sold) t')
        for i,q in enumerate(quarters):
            item = (grade[i],production[i],sales[i])
            require(series.setdefault(q,item)==item,'Company vintage mismatch')
        if k!='igo2409':
            annual_error[k] = [int(sum(x[:4])-x[4]) for x in (production,sales)]
    for item in previous:
        require(series[item['fiscal']][1:]==(float(item['production_t']),float(item['sales_t'])),
                'Section 191 overlap')
    require('port congestion' in pdf['igo25'][4] and 'shipment from last quarter' in pdf['igo26'][4],
            'Shipment delays')
    result = []
    for q,(grade,output,sales) in list(series.items())[2:]:
        fy = int(q[2:])+2000
        year = fy-1 if int(q[0])<=2 else fy
        period = (int(q[0])+1)%4+1
        result.append(dict(fiscal=q,calendar=f'{year}Q{period}',grade_mined_li2o_pct=grade,
                           production_t=output,sales_t=sales,production_minus_sales_t=output-sales))
    return result,annual_error


def monthly(base,night,pdf,data,ore,previous):
    dates,_,_,q,_ = rs.os.load(base,night)
    require(dates==DATES[1:] and q.shape==(25,4),'Carbonate output alignment')
    rates = print_rows(pdf['th0723'][14],5)
    require(rates==print_rows(pdf['th0828'][14],5) and sorted(rates)==DATES,'Published utilization')
    series = {}
    for t,row in zip(DATES,q,strict=True):
        trade,reading = data[t],ore[t]
        series[t] = dict(month=t,sc_t=float(row[0]),sc_rate_pct=float(rates[t][2]),
                         mica_t=float(row[1]),salt_t=float(row[2]),recycle_t=float(row[3]),
                         **trade,**reading)
        if t<'2025-01':
            require(abs(trade['conc_t']-reading['smm_physical_t'])<=.5+reading['smm_physical_half_t'],
                    'Earlier concentrate definition')
        else:
            require(trade['conc_t']<reading['smm_physical_t'],'Concentrate versus total raw mass')
    for r in previous:
        row = series[r['month']]
        require([row[k] for k in ['smm_physical_t','smm_lce_t','smm_lce_half_t']]==
                [float(r[k]) for k in ['physical_t','lce_t','half_t']], 'Earlier accessions')
    a,b,u,v = rs.inputs(base,night)
    for names,amount,rate in [(rs.PLAN['early'],a,u),(rs.PLAN['late'],b,v)]:
        np.testing.assert_allclose([[series[t][k+'_t'] for k in rs.PLAN['routes']] for t in names],
                                   amount,atol=0.,rtol=0.)
        np.testing.assert_allclose([series[t]['sc_rate_pct'] for t in names],rate[:,0]*100.,
                                   atol=1.e-12,rtol=0.)
    return series


def comparison(s):
    fields = ['sc_t','conc_t','au_conc_t','br_conc_t','domestic_sample','hydroxide_supply']
    pairs = []
    for t,u in zip(rs.PLAN['early'],rs.PLAN['late'],strict=True):
        a,b = s[t],s[u]
        pairs.append(dict(early=t,late=u,new_heading=t>='2025-01',
                          **{k:b[k]/a[k]-1. for k in fields}))
    summary = {}
    for label,idx in [('all',pairs),('cross_heading',pairs[:5]),('same_heading',pairs[5:])]:
        summary[label] = {}
        for k in fields:
            lo,hi = [sum(s[row[p]][k] for row in idx) for p in ['early','late']]
            summary[label][k] = dict(n=len(idx),growth=hi/lo-1.,up=sum(r[k]>0 for r in idx))
    return pairs,summary


def timing(series,lag):
    """Extrema of simultaneous prefix requirements at adverse and favorable rounding."""
    require(lag in PLAN['lags'],'Registered lag')
    d = PLAN['q_half_t']
    path = []
    for t in TIMES:
        source = DATES[DATES.index(t)-lag]
        entry = series[source]
        m,h = entry['smm_lce_t'],entry['smm_lce_half_t']
        q = series[t]['sc_t']
        require(m!='' and h!='' and 0<h<m and q>d and source>='2025-03','Missing flow or prior regime')
        path.append((t,source,q,m,h))
    detail = [dict(lag=lag,target=t,arrival=source,output_t=q,lce_t=m,lce_half_t=h)
              for t,source,q,m,h in path]
    result = {}
    for label,sign in [('low',-1),('reported',0),('high',1)]:
        q,m,h = np.array([a[2:] for a in path]).T
        y = q+sign*d
        z = m-sign*h
        cumulative = y.cumsum()/z.cumsum()
        one = y/z
        gap = np.maximum(0.,(y-z).cumsum())
        for r,c,a,b in zip(detail,cumulative,one,gap,strict=True):
            r['prefix_'+label] = c
            r['instant_'+label] = a
            r['short_'+label] = b
        result[label] = dict(horizon=float(cumulative[-1]),carry=float(max(cumulative)),
                             carry_peak=TIMES[int(cumulative.argmax())],instant=float(max(one)),
                             instant_peak=TIMES[int(one.argmax())],above=int((one>1.).sum()),
                             extra_lce_t=float(max(gap)))
    return result,detail


def validate(v):
    check_hashes(v,FILES)
    old = prior.validate(read(prior.OUT))
    current = rs.validate(read(rs.OUT))
    require(v['plan']==PLAN and v['counts']==dict(months=25,origins=2,individual_lce=23,blocks=24,
            old_overlap=4,matched=10,resets=4,quarters=9,versions=760,receipts=len(SOURCES))
            and v['revisions']==[] and PLAN['lags']==old['plan']['import_lags']
            and PLAN['q_half_t']==old['plan']['rounding_t'],'Sources and screens')
    require(v['annual_error']=={'igo25':[0,0],'igo26':[-2,1]},'Do not silently adjust annual totals')
    matched = v['matched']['all']['sc_t']
    require(matched['up']==current['up'][0] and len(v['screen'])==4,'Section 288 connection')
    for j,grp in enumerate(v['screen']):
        require(grp['lag']==j,'Lag ordering')
        for key in ('instant','carry','horizon','above','extra_lce_t'):
            a,b,c = (grp[k][key] for k in ('low','reported','high'))
            require(0.<=a<=b<=c and np.isfinite([a,b,c]).all(),'Monotone sensitivity')
        for k in ('low','reported','high'):
            d = grp[k]
            require(d['horizon']<=d['carry']+1.e-12 and d['carry']<=d['instant']+1.e-12
                    and (d['extra_lce_t']>0)==(d['carry']>1.) and 0<=d['above']<=len(TIMES)
                    and d['carry_peak'] in TIMES and d['instant_peak'] in TIMES,'Packing inventory')
    require(set(v['local_sha256'])==set(TABLES),'Private ledgers')
    return v


def run(base,night,folder,out):
    private_directory(out)
    pdf,text = sources(folder)
    ore,blocks = smm(text)
    history,versions,revisions = tables(pdf)
    notes = cross_checks(pdf,text,history,ore)
    old = base/'高库存持续降载_20261223/降载核对B'
    refs = read(prior.OUT)['local_sha256']
    previous = rows(old/'imports.csv',refs['imports.csv'])
    quarterly,annual_error = greenbushes(pdf,rows(old/'project.csv',refs['project.csv']))
    raw = monthly(base,night,pdf,history,ore,previous)
    paired,matched = comparison(raw)
    summaries,details = [],[]
    for lag in PLAN['lags']:
        report,records = timing(raw,lag)
        summaries.append(dict(lag=lag,**report))
        details.extend(records)
    counts = dict(months=len(raw),origins=2,individual_lce=sum(r['smm_lce_t']!='' for r in raw.values()),
                  blocks=len(blocks),old_overlap=len(previous),matched=len(paired),resets=len(summaries),
                  quarters=len(quarterly),versions=len(versions),receipts=len(SOURCES))
    ledgers = [list(raw.values()),blocks,versions,quarterly,paired,details,notes,
               [dict(id=k,**r) for k,r in SOURCES.items()]]
    v = dict(plan=PLAN,sha256_lf=fingerprints(FILES),counts=counts,revisions=revisions,matched=matched,
             annual_error=annual_error,screen=summaries)
    validate(dict(v,local_sha256=dict.fromkeys(TABLES)))
    return validate(finish(out,v,dict(zip(TABLES,ledgers,strict=True))))


if __name__=='__main__':
    p = argparse.ArgumentParser()
    for k in ('base','night','source','out'):
        p.add_argument('--'+k,type=Path,required=k=='source')
    p.add_argument('--publish',action='store_true')
    p.add_argument('--fetch',action='store_true')
    a = p.parse_args()
    if a.fetch:
        require(not a.publish and not a.out,'Fetch into a fresh private source folder only')
        fetch(a.source)
    else:
        require(a.base and a.night and a.out,'Pass base, night, source and out')
        v = run(a.base,a.night,a.source,a.out)
        if a.publish:
            write_json(OUT,v)
        print(v['counts'],v['matched']['all'])
        for r in v['screen']:
            print(r['lag'],r['reported'])
