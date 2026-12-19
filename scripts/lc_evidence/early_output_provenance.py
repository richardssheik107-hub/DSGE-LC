"""Check public release precision and private workbook provenance, without edits."""
from datetime import date,timedelta
import re
from pathlib import Path

import numpy as np

from .record import HERE,close,digest,measurement,months,read,require
from scripts import verify_core_workbooks as core

CATALOG=HERE/'early_output_sources.json'
SOURCES=read(CATALOG)
FILES=[Path(__file__).resolve(),Path(core.__file__).resolve(),CATALOG,
       HERE/'early_output_download.py',HERE/'early_output_scope.json',
       HERE/'early_output_more_scope.json',HERE/'early_output_annual_scope.json']
BLOCKED=[
    dict(url='https://mr.minmetals.com.cn/zycp/wkjjyj/202003/P020200330346438450070.pdf',error='403'),
    dict(url='https://news.smm.cn/news/101038240',error='404'),
    dict(url='https://news.metal.com/ko/newscontent/101038240-important-smm-china-new-energy-production-data-released-in-february',error='404'),
    dict(url='https://www.jyhlgc.com/show.asp?id=1208',error='TLS validation failed')]
HOLS=[('2020-01-24','2020-01-30'),('2021-02-11','2021-02-17'),('2022-01-31','2022-02-06'),
      ('2023-01-21','2023-01-27'),('2024-02-10','2024-02-17'),('2025-01-28','2025-02-04')]
EXTENSION='2020-02-02'
MAIN=months('2020-01','2025-09')


def text(path,key):
    if path.suffix=='.pdf':
        from pypdf import PdfReader
        page=16 if key=='gf_report' else 0
        t=PdfReader(path).pages[page].extract_text()
    else:
        from bs4 import BeautifulSoup
        codec='gb18030' if key=='gf_reply' else 'utf8'
        t=BeautifulSoup(path.read_text(encoding=codec),'html.parser').get_text()
    return re.sub(r'\s+','',t)


def precision(x,unit=1.):
    # Textual resolution only, including amounts that omit trailing zeros.
    digits=len(x.split('.')[1]) if '.' in x else 0
    return (float(x)*unit,unit*10.**(-digits)/2)


def parse_month(t,j):
    sign=lambda x:-1 if x in ['减少','下滑','下降'] else 1
    prefix=f'2020年{j}月中国碳酸锂产量'
    require('登录后查看全文' in t and prefix in t,'Public preview changed')
    part=t.split(prefix)[-1][:125]
    m=re.match(r'为?([0-9.]+)万吨，环比(?:大幅)?(减少|增加|下滑|下降)([0-9.]+)(%+)，'
               r'同比(减少|增加|下滑|下降)([0-9.]+)%',part)
    require(m is not None,'Monthly preview fields')
    value,mom_sign,mom,percent,yoy_sign,yoy=m.groups()
    out=dict(total=precision(value,1e4))
    out['mom']=precision(('-' if sign(mom_sign)<0 else '')+mom)
    out['yoy']=precision(('-' if sign(yoy_sign)<0 else '')+yoy)
    if j>=2:
        z=re.search(fr'1-{j}月累计产量([0-9.]+)万吨，累计同比(减少|增加)([0-9.]+)%',part)
        require(z is not None,'YTD preview')
        out.update(ytd=precision(z[1],1e4),yoy_ytd=precision(('-' if sign(z[2])<0 else '')+z[3]))
    return out,percent=='%%'


def public(raw):
    tables={}
    heads=[]
    details=[]
    for item in SOURCES:
        key=item['key']
        path=raw/item['file']
        acquisition=read(raw/(key+'.json'))
        require(acquisition['url']==item['url'] and acquisition['status']==200
                and digest(path)==acquisition['sha256'],'Private snapshot')
        body=text(path,key)
        details.append(dict(key=key,sha256=digest(path),original=digest(path)==item['sha256'],
                            utc=acquisition['utc']))
        tables[key]=body
        if re.fullmatch('smm[0-9]+',key):
            j=int(key[3:])
            published=item['published']
            label=f'2020年{j}月碳酸锂产量'
            require('发布时间：'+published in body and label+published in tables['listing']
                    and published[:7]>item['observed'],'Date mismatch')
            values,typo=parse_month(body,j)
            heads.append(dict(key=key,j=j,values=values,typo=typo))
    checks={'smm_expect':['2020年预计中国碳酸锂产量为16.6万吨'],
            'smm_y':['2020年中国碳酸锂产量为16.6万吨','预计2021年碳酸锂产量19.6万吨',
                     '复工受阻','开工率迅速恢复','青海地区'],
            'gf_public':['告知函','2020年6月12日','回复报告'],
            'gf_reply':['2020-06-12','2月28日，公司复工率已达到100%','碳酸锂、氢氧化锂的产量已恢复到疫情前的80%以上'],
            'gf_report':['部分产品产线于2020年2月因为疫情短暂停工停产'],
            'asia_mar':['2020.05.08','亚洲金属网统计','总产量达到12，355吨','环比大增104%',
                        '电池级碳酸锂产量9835吨','工业级碳酸锂产量2500吨'],
            'extension':['延长2020年春节假期至2月2日']}
    for key,terms in checks.items():
        require(all(w in tables[key] for w in terms),'Public content '+key)
    for i,(start,end) in enumerate(HOLS):
        case='notice'+str(20+i)
        page=re.sub('（.*?）','',tables[case])
        a,b=map(date.fromisoformat,(start,end))
        left=f'{a.month}月{a.day}日'
        right=(f'{b.month}月' if a.month!=b.month else '')+f'{b.day}日'
        require('春节：'+left+'至'+right in page,'Holiday calendar '+case)
    require(len(tables)==len(details)==26 and len(heads)==12,'Public source count')
    return heads,details


def holidays(original):
    indices={k:j for j,k in enumerate(MAIN)}
    d=np.zeros(len(MAIN))
    for i,(left,right) in enumerate(HOLS):
        a=date.fromisoformat(left)
        b=date.fromisoformat(EXTENSION if i==0 and not original else right)
        while a<=b:
            d[indices[a.strftime('%Y-%m')]]+=1.
            a+=timedelta(days=1)
    require(sum(d)==(44 if original else 47),'Holiday exposure')
    return d


def original(path,base):
    from openpyxl import load_workbook
    require(digest(path)==core.EXPECTED_HASHES['smm'],'Unexpected workbook')
    data=load_workbook(path,read_only=True,data_only=False)
    try:
        sheet=data[core.OUTPUT_SHEET]
        require(sheet['D1'].value=='数据来源：SMM','Publisher')
        headers=list(core.OUTPUT_COLUMNS.items())
        require([q[0] for _,q in headers]==list('CDEFGH'),'Fixed workbook columns')
        for _,(k,name) in headers:
            require(sheet[k+'3'].value=='实物吨' and sheet[k+'4'].value==name,'Units')
        allrows={}
        for row in sheet.iter_rows(min_row=8,max_col=8,values_only=True):
            dt=core.observation_date(row[1])
            if dt:
                key=dt.strftime('%Y-%m')
                require(key not in allrows,'Duplicate month')
                allrows[key]=np.array(row[2:8],float)
    finally:
        data.close()
    require(sorted(allrows)==months('2018-08','2025-09'),'Workbook calendar')
    data=measurement(base/'第一阶段_产业依据与方程检验/研究复核','months_local.csv','计算结果')
    require([r['month'] for r in data]==MAIN,'Monthly snapshot')
    for row in data:
        measured=np.array([float(row[label]) for label,_ in headers])
        require(np.array_equal(allrows[row['month']],measured),'Source and six series differ')
    return allrows


def versions(x,heads):
    q=lambda y,m:x[f'{y}-{m:02d}'][-1]
    ytd=lambda y,j:sum(q(y,m) for m in range(1,j+1))
    growth=lambda z,y:100*(z/y-1)
    test=[]
    for r in heads:
        j=r['j']
        t=q(2020,j)
        previous=q(2020,j-1) if j>1 else q(2019,12)
        actual=dict(total=t,mom=growth(t,previous),yoy=growth(t,q(2019,j)),
                    ytd=ytd(2020,j),yoy_ytd=growth(ytd(2020,j),ytd(2019,j)))
        for name,(num,delta) in r['values'].items():
            got=actual[name]
            test.append(dict(key=r['key'],month=j,field=name,unit='t' if name in ('total','ytd') else 'pp',
                    printed=num,half=delta,book=got,gap=got-num,
                    fits=bool(abs(got-num)<=delta+1e-10),format_flag=bool(r['typo'] and name=='mom')))
    require([h['j']for h in heads]==list(range(1,13)),'Report month order')
    series=np.array([r['values']['total'] for r in heads])
    a,d=series.sum(axis=0)
    year=ytd(2020,12)
    annual=dict(reported_review_t=166000,review_half_t=500,
        december_ytd_t=heads[-1]['values']['ytd'][0],december_half_t=heads[-1]['values']['ytd'][1],
        sum_printed_t=int(a),sum_half_t=int(d),within_aggregate_rounding=bool(abs(year-a)<=d),
        review_within=bool(abs(year-166000)<=500),review_difference_t=int(year-166000),
        december_within=bool(abs(year-164000)<=500),q1_within=bool(
          abs(ytd(2020,3)-series[:3,0].sum())<=series[:3,1].sum()))
    result={}
    for field in ('total','mom','yoy','ytd','yoy_ytd'):
        arr=[r for r in test if r['field']==field]
        result[field]=dict(n=len(arr),matches=sum(u['fits'] for u in arr),
            outside=[v['month'] for v in arr if not v['fits']],
            typo=[v['month'] for v in arr if v['format_flag']])
    alt=dict(headline_t=12355,reported_mom_pct=104,reported_grade_sum_t=9835+2500,
             sum_gap_t=12355-9835-2500,source='asia_mar',headline_vs_book_pct_rounded=round(100*(12355/q(2020,3)-1)))
    return dict(fields=result,annual=annual,other=alt),series,test


def contributions(x):
    jan,feb,mar=[x[f'2020-{j:02d}']for j in (1,2,3)]
    def comp(change):
        v=change/change[-1]
        ans=dict(industrial=float(v[0]),battery=float(v[1]),grade_gap=float(1-sum(v[:2])),
                 brine=float(v[2]),mica=float(v[3]),spodumene=float(v[4]),
                 route_gap=float(1-sum(v[2:5])))
        close(sum(ans.values()),2.,1e-12)
        return ans
    a=np.stack([x[k]for k in MAIN])
    count=lambda d:int(np.sum(d!=a[:,-1]))
    return dict(decline=comp(feb-jan),rebound=comp(mar-feb),
                grade_gap_months=count(a[:,:2].sum(axis=1)),route_gap_months=count(a[:,2:5].sum(axis=1)))
