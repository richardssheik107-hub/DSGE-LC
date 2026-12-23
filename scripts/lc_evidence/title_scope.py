"""Source-bound test of two factory inventory calendars, without assigning legal title.

No commercial inventory readings, trade rows or downloaded files are published.
The new six records concern independent 2024 weekly surveys, not the 17 monthly
readings. Unknown cutoffs are relaxed, not replaced by publication dates.
"""
import argparse
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
import re

import numpy as np

from . import pickup_bridge as pb
from .record import (VERIFY, check_hashes, digest, fingerprints, finish, private_directory,
                     read, require, write_json)

OUT=VERIFY/'lc_evidence_title_scope_20261223.json'
FILES=[*pb.FILES,pb.OUT,*[VERIFY/('lc_evidence_'+name+'_20261223.json')
        for name in ('stock_switch_count','free_stock_floor','custody_clock')],Path(__file__).resolve()]
URLS={
    "smm24.html": "https://news.smm.cn/news/64WODXH6WGS3RTW656CWIVSP5DAAWQRI6QI7LQQ",
    "mys24.html": "https://xny.mysteel.com/a/24082119/6A19EE87BF1790C4.html",
    "smm25.html": "https://news.smm.cn/news/103625600",
    "smm25e.html": "https://news.metal.com/newscontent/FBG6NUYEE3WW67BR5RYOBJOKNN2B3D3GZPI5BTA-smm-metal-production-data-for-august-2025-released",
    "mj.html": "https://xny.m.mysteel.com/a/24071819/77648E3B7AC17C19_abc.html",
    "ms.html": "https://mri.mysteel.com/a/24092915/AFEC56ECEF65823C.html",
    "firm1.pdf": "https://static.cninfo.com.cn/finalpage/2026-06-11/1225363929.PDF",
    "jl.pdf": "https://dataclouds.cninfo.com.cn/sjother/documents/2025/20250630/023134d7111343baa83713d42cfdc927.pdf",
    "firm2.pdf": "https://static.cninfo.com.cn/finalpage/2025-06-27/1223998689.PDF",
    "firm1a.pdf": "https://static.cninfo.com.cn/finalpage/2026-06-11/1225363930.PDF",
    "gf.pdf": "https://www.gfex.com.cn/gfex/tslpzzl/202307/db1ea6ce118342ba886e5ef5b667ebe1/files/e57713398e094ca8af27b7ba49f82259.pdf",
    "smmmay.html": "https://news.metal.com/id/newscontent/FTBUPGRGLWXFRI37RGBDP7RKTXKYSLHRDKDZLCQ-smm-analysis-of-lithium-carbonate-inventories",
    "smmdec.html": "https://news.smm.cn/news/103128116",
    "mmkt.html": "https://news.smm.cn/news/102617819",
    "gfe.pdf": "https://www.gfex.com.cn/gfex/tslcpjt/202608/8ac6f2a81b754582876d921cafa64e20/files/af7181a46b4f4d91a50abe2c306151e9.pdf",
    "mdepot.html": "https://new-energy.smm.cn/content/14042/102330691",
    "reform.html": "https://news.smm.cn/news/104096214",
    "split.html": "https://news.smm.cn/gonggao/104099265",
    "monthly.html": "https://news.smm.cn/news/103950943",
    "m25.html": "https://xny.m.mysteel.com/a/25090219/B21916C759F2E17E_abc.html"
}
CITED={
    'smm24.html':['2024-03-07','SMM 光储峰会供需分析 · 库存样本与库位范围'],
    'monthly.html':['2026-06-11','SMM 月度指标更名及新增指标通知'],
    'reform.html':['2026-09-03','SMM 周度库存体系修正及优化公告'],
    'split.html':['2026-09-04','SMM 库存估算分类调整说明'],
    'mj.html':['2024-07-18','Mysteel 碳酸锂跌到位了吗 · 表1'],
    'mys24.html':['2024-08-21','Mysteel 碳酸锂行情反转了吗 · 表1'],
    'ms.html':['2024-09-29','Mysteel 国庆节后碳酸锂价格震荡偏弱运行 · 表2'],
    'm25.html':['2025-09-02','Mysteel 价格异动点评 · 三分项勾稽，未并入周度样本'],
    'jl.pdf':['2025-06-30','九岭锂业招股说明书（申报稿） · 147–149、369 页'],
    'firm1.pdf':['2026-06-11','南华生物年报问询回复 2026-033 · 5、22–23、32 页'],
    'firm1a.pdf':['2026-06-11','中审众环同一事项问询回复 · 14–15、35 页']}
SKIP={'mdepot.html':'login_required','smmmay.html':'http_404','smmdec.html':'http_404',
      'mmkt.html':'price_setting','smm25.html':'no_target_table','smm25e.html':'production',
      'firm2.pdf':'non_lithium_shipment','gf.pdf':'tls_failure','gfe.pdf':'tls_failure'}
WEEKS=['mj.html','mys24.html','ms.html']
PLAN=dict(labels=[-1,0,1],clocks=['range','2','1','0'],grid=['raw','output'],half=50.,
          window=pb.PLAN['window'],sources=CITED,excluded=SKIP,tol=1.e-7,
          scope='Necessary conditions only. Same stocks, same plants, no additions other than '
                'production. Range uses heterogeneous Wed opening through Friday close. '
                'Scaling by same-month production is a sensitivity, not verified weekly coverage.')


def fetch(src):
    """Optional fresh copies of cited public sources. Do not retry login or TLS failures."""
    import requests
    private_directory(src)
    for name in CITED:
        url=URLS[name]
        r=requests.get(url,timeout=45,allow_redirects=False)
        require(r.status_code==200 and (r.content.startswith(b'%PDF') if name.endswith('.pdf') else
                '登录后查看全文' not in r.content.decode('utf8','ignore')),'Stop at '+name)
        with (src/name).open('xb') as f:
            f.write(r.content)
        write_json(src/(name+'.json'),dict(url=url,url_end=r.url,sha256=digest(src/name),
                   length=len(r.content),at=datetime.now(timezone.utc).isoformat(),status=r.status_code))


def archive(src):
    result={}
    for name in URLS:
        if name not in CITED and not (src/name).is_file():
            continue
        a=read(src/(name+'.json'))
        require(a['url']==a['url_end']==URLS[name] and a['sha256']==digest(src/name)
                and (src/name).stat().st_size==a['length'] and
                a['status']==(404 if SKIP.get(name)=='http_404' else 200),'Source '+name)
        result[name]={k:a[k] for k in ('url','sha256','at','status','length')}
    return result


def public_week(src):
    from bs4 import BeautifulSoup
    def page(k):
        return BeautifulSoup((src/k).read_text(encoding='utf8'),'html.parser')
    def body(k):
        return re.sub(r'\s+','',page(k).get_text())
    for name,markers in {
            'smm24.html':['覆盖率约为95%','社会仓库库存','不包括保税港库存'],
            'monthly.html':['冶炼厂+下游','2026年5月','历史数据无任何变化'],
            'reform.html':['实际货权','代持货物','2026年4月30日','关内'],
            'split.html':['三个扩展为四个','新增渣提锂','分类不可比性']}.items():
        t=body(name)
        require(CITED[name][0] in t and all(h in t for h in markers),'SMM scope '+name)
    items=[]
    for k in WEEKS:
        text=body(k)
        require(all(s in text for s in (CITED[k][0],'上游冶炼厂库存','每周三至周五','每周五汇总')),
                'Weekly notes')
        n=len(items)
        for row in page(k).find_all('tr'):
            v=[a.get_text(strip=True) for a in row.find_all(['td','th'])]
            if len(v)!=5 or not v[0].startswith('2024/'):
                continue
            day=datetime.strptime(v[0],'%Y/%m/%d').date()
            vals=list(map(int,v[1:]))
            require(day.weekday()==4 and day<date.fromisoformat(CITED[k][0])
                    and sum(vals[:3])==vals[3] and all(a>0 and a%100==0 for a in vals),'Weekly totals')
            items.append(dict(source=k,day=day,up=vals[0],other=vals[1],down=vals[2],total=vals[3]))
        require(len(items)==n+2 and (items[-2]['day']-items[-1]['day']).days==7,'Both rows')
    dates={r['day']:r['up'] for r in sorted(items,key=lambda x:x['day'])}
    require(len(dates)==6,'Unique dates')
    # Different date, source and item labels. Keep the original discrepancy.
    m=body('m25.html')
    v=[int(re.search(k+r'(\d+)吨',m).group(1)) for k in
       ['碳酸锂实物库存为','上游冶炼厂库存','社会库存','下游厂库']]
    return items,dates,sum(v[1:])-v[0]


def pdf(src,name,pages):
    import pypdfium2
    doc=pypdfium2.PdfDocument(str(src/name))
    cells={}
    for j in pages:
        pg=doc[j-1]
        text=pg.get_textpage()
        cells[j]=re.sub(r'\s+','',text.get_text_range())
        text.close()
        pg.close()
    doc.close()
    return cells



def parse_orders(text):
    pattern=(r'2025年(\d+)月2025年(\d+)月客户(\d{1,2}?)(\d{3}\.\d{2})(\d{3}\.\d{2})'
             r'碳酸锂(\d+)吨2025年(\d+)月(\d+)日2025年(\d+)月(\d+)日自提2025/(\d+)/(\d{1,2}?)(?=2025年|合计|第15页)')
    out=[]
    for row in re.findall(pattern,text):
        month,contract,client=int(row[0]),int(row[1]),int(row[2])
        gross,net=(int(s.replace('.','')) for s in row[3:5])
        send,accept,pay=[date(2025,*map(int,row[j:j+2])) for j in (6,8,10)]
        require(10<=contract<=send.month and accept>=send,'Printed sequence')
        out.append(dict(contract=contract,month=month,client=client,gross=gross,net=net,
                        tonnes=int(row[5]),send=send,accept=accept,pay=pay))
    return out


def date_summary(orders):
    dt=[(r['accept']-r['send']).days for r in orders]
    cash=[(r['pay']-r['send']).days for r in orders]
    ratios=[q['tonnes'] for q in orders]
    def mismatch(field):
        return sum(r[field].month!=r['month'] for r in orders)
    return dict(rows=len(dt),tonnes=sum(ratios),same_day_payment=cash.count(0),
                cash_interval=[min(cash),max(cash)],accept_interval=[min(dt),max(dt)],
                median=float(np.median(dt)),weighted=float(np.average(dt,weights=ratios)),
                spans=sum(r['accept'].month!=r['send'].month for r in orders),
                sold_before_dispatch=sum(r['month']<r['send'].month for r in orders),
                contract_earlier=sum(r['contract']<r['send'].month for r in orders),
                mismatch=[mismatch(k) for k in ('send','accept','pay')])



def company(src):
    ji=pdf(src,'jl.pdf',[1,147,148,149,369])
    require('九岭锂业' in ji[1] and '继续用于贸易' in ji[147] and
            '交割仓库或厂库' in ji[148] and '注销仓单' in ji[149],'Warrant flow')
    cost=ji[369].split('相关性分销售模式情况如下')[1].split('3、主营')[0]
    amounts=[int(a.replace(',','').replace('.','')) for a in
             re.findall(r'([0-9,]+\.[0-9]{2})(?=[0-9]+\.[0-9]{2}%)',cost)]
    require(len(amounts)==6 and sum(amounts[:-1])==amounts[-1],'Mode total including hedge profits')
    p=pdf(src,'firm1.pdf',[5,22,23,32])
    other=pdf(src,'firm1a.pdf',[14,15,35])
    a=parse_orders(p[23])
    b=parse_orders(other[14]+other[15])
    require(a==b and len(a)==16 and '工业级碳酸锂' in p[32] and '以销定产' in p[5] and
            '中审众环' in other[35],'Same printed records')
    pattern=r'合计([\d,]+\.\d\d)([\d,]+\.\d\d)'
    amounts2=[int(v.replace(',','').replace('.','')) for v in re.search(pattern,p[23]).groups()]
    gaps=[sum(r[k] for r in a)-tot for k,tot in zip(['gross','net'],amounts2,strict=True)]
    require(max(map(abs,gaps))<=.5*(1+len(a)),'Rounding check')
    # A 0.01 wan CNY display unit is 100 CNY. Compare the monthly customer subtotal.
    pattern=r'客户6([\d,]+\.\d\d)([\d,]+\.\d\d)0\.00'
    values=[re.search(pattern,s).groups() for s in (p[22],other[14])]
    require(values[0]==values[1],'Customer subtotal cross-check')
    billing=float(values[0][0].replace(',',''))
    subset=[r for r in a if r['month']==10 and r['client']==6]
    min_gap=sum((r['net']-.5)*100 for r in subset)-billing-.005
    require(len(subset)==3 and min_gap>0,'Do not overwrite ambiguous printed month')
    return a,dict(orders=date_summary(a),gross_net_rounding=gaps,
                  conflict_lower_wan=round(min_gap/1.e4,6),
                  mode_warrant=(amounts[1]+amounts[3])/sum(amounts[:4]),
                  source_count=2,orders_distinct_tables=1)



def calendar(panel,stocks,volume,visits,offset):
    # Refine section 103 without changing any archived weekly or monthly sums.
    shifted={k+timedelta(days=offset):v for k,v in stocks.items()}
    A,b,_,knots=pb.calendar(panel,shifted,volume,return_nodes=True)
    new=sorted(set(knots).union(d-timedelta(days=j) for d in visits for j in range(4)))
    index=[new.index(t) for t in knots]
    n=len(new)
    I=np.eye(2*n-1)
    out,y=I[:n-1],I[n-1:]
    transform=np.vstack([out[j:k].sum(0) for j,k in zip(index,index[1:])]+list(y[index]))
    return np.vstack([A@transform,y[1:]-y[:-1]-out]),np.r_[b,np.zeros(n-1)],new,out,y


def measure(panel,stocks,volume,visits,offset,clock):
    A,b,days,q,y=calendar(panel,stocks,volume,visits,offset)
    monthly={r['month']:r for r in panel}
    scale=float(np.mean([float(r['book_volume']) for r in panel]))
    checks=[]
    trace=[]
    for d,observed in visits.items():
        end=days.index(d)
        if clock=='range':
            # Earliest observation Wednesday open, latest Friday close.
            # Heterogeneous plant times, no inter-plant inflow beyond new production.
            start=days.index(d-timedelta(days=3))
            extra=q[start:end].sum(0)
            lo,hi=y[end]-extra,y[start]+extra
        else:
            lo=hi=y[days.index(d-timedelta(days=int(clock)))]
        t=monthly[d.isoformat()[:7]]
        for mode in ['raw','output']:
            a,c=observed-PLAN['half'],observed+PLAN['half']
            if mode=='output':
                qq,half,s=(float(t[k]) for k in ['volume','half','book_volume'])
                a*= (s-.5)/(qq+half)
                c*= (s+.5)/(qq-half)
            checks.append((mode,d,lo,hi,a/scale,c/scale))
    result={}
    for mode in ['raw','output']:
        use=[v for v in checks if v[0]==mode]
        # Minimum uniform relaxation around the null. One slack for all dates.
        p=np.zeros(A.shape[1]+1)
        p[-1]=1.
        lhs=np.vstack([np.c_[A,np.zeros(len(A))],*[r for _,_,lo,hi,_,_ in use
                       for r in (np.r_[lo,-1.],np.r_[-hi,-1.])]])
        rhs=np.r_[b,[v for _,_,_,_,a,c in use for v in (c,-a)]]
        opt,g=pb.solve(p,lhs,rhs)
        u=[]
        for _,d,lo,hi,a,c in use:
            z,err=pb.solve(lo,A,b)
            w,err2=pb.solve(-hi,A,b)
            trial=max(0.,lo@z-c,a-hi@w)
            g=max(g,err,err2)
            u.append(trial)
            trace.append(dict(mode=mode,clock=clock,offset=offset,date=d.isoformat(),low=lo@z,
                              high=hi@w,m_low=a,m_high=c,gap=trial))
        require(opt[-1]+1.e-7>=max(u),'Simultaneous relaxation')
        result[mode]=dict(unmatched=int(sum(x>1.e-7 for x in u)),worst=use[int(np.argmax(u))][1].isoformat(),
                          distance=float(opt[-1]),single=float(max(u)),dual_gap=g)
    return result,trace



def validate(v):
    check_hashes(v,FILES)
    require(v['plan']==PLAN and set(CITED)<=set(v['source'])<=set(URLS),'Publication design')
    for k,a in v['source'].items():
        require(a['url']==URLS[k] and re.fullmatch('[0-9a-f]{64}',a['sha256']) and
                a['status']==(404 if SKIP.get(k)=='http_404' else 200) and a['length']>0 and
                datetime.fromisoformat(a['at']).tzinfo is not None,'Source record')
    require(v['weeks']==6 and v['later_conflict_t']==300 and
            set(v['matches'])=={str(j) for j in PLAN['labels']},'Calendars')
    for series in v['matches'].values():
        require(list(series)==PLAN['clocks'],'All windows')
        for clock,vv in series.items():
            require(list(vv)==PLAN['grid'],'All scalings')
            for key,r in vv.items():
                require(r['dual_gap']<=PLAN['tol'] and r['distance']+PLAN['tol']>=r['single']>=0 and
                        0<=r['unmatched']<=6 and
                        series['range'][key]['distance']<=r['distance']+PLAN['tol'] and
                        series['range'][key]['unmatched']<=r['unmatched'],'Joint LP consistency')
    c=v['company']
    a=c['orders']
    require(c['source_count']==2 and c['orders_distinct_tables']==1 and
            a['rows']==16 and a['tonnes']==1050 and 0<=a['same_day_payment']<=a['rows'] and
            0<=a['accept_interval'][0]<=a['weighted']<=a['accept_interval'][1] and
            a['mismatch'][0]>=a['sold_before_dispatch']>0 and c['conflict_lower_wan']>0.
            and max(map(abs,c['gross_net_rounding']))<=8.5 and 0<c['mode_warrant']<1.,'Accounting scope')
    return v


def run(base,src,out):
    private_directory(out)
    sources=archive(src)
    items,visits,gap=public_week(src)
    orders,metrics=company(src)
    v=dict(plan=PLAN,sha256_lf=fingerprints(FILES),source=sources,weeks=len(items),
           later_conflict_t=gap,company=metrics,matches={})
    panel,stocks,volume=pb.load(base)
    trace=[]
    for j in PLAN['labels']:
        block=v['matches'][str(j)]={}
        for clock in PLAN['clocks']:
            block[clock],rows=measure(panel,stocks,volume,visits,j,clock)
            trace.extend(rows)
    return finish(out,validate(v),{'surveys.csv':items,'orders.csv':orders,'windows.csv':trace})


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    for arg in ('base','src','out'):
        cli.add_argument('--'+arg,type=Path)
    cli.add_argument('--publish',action='store_true')
    cli.add_argument('--fetch',action='store_true')
    cfg=cli.parse_args()
    if cfg.fetch:
        require(cfg.src and not cfg.out and not cfg.publish,'Download separately')
        fetch(cfg.src)
    elif cfg.out:
        require(cfg.base and cfg.src,'Archived material required')
        result=run(cfg.base,cfg.src,cfg.out)
        if cfg.publish:
            write_json(OUT,result)
        print('Verified weekly records',result['weeks'],result['company'])
    else:
        require(not cfg.publish,'Need an archive to publish')
        validate(read(OUT))
