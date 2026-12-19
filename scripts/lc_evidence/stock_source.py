"""Check published stocks and contract delivery scenarios against E24/E25, without calibration."""
import argparse
from datetime import date
from itertools import product
from pathlib import Path
import re

from . import march_quote as march
from .record import (HERE, ROOT, VERIFY, check_hashes, close, digest, finish, fingerprints,
                     mapped, private_directory, read, require, rows)

SCOPE=HERE/'stock_source_scope.json'
PLAN=read(SCOPE)
CAT=ROOT/'references/lc_evidence_stock_source_20261219.json'
OUT=VERIFY/'lc_evidence_stock_source_20261219.json'
FILES=[*march.FILES,march.OUT,SCOPE,CAT,Path(__file__).resolve()]


def accounting(opening,production,sales,closing,other=0.,extra=False):
    """Relax all unknown month-end balances except opening to zero for a necessary condition."""
    tol=PLAN['rounding_tonnes']
    require(min(opening,production,sales,closing)>tol and other>=0,'Units or sign')
    loss=PLAN['loss']
    net=opening+production-sales-closing-other
    max_net=net+(4+int(extra))*tol
    # Envelope: loss x (opening + 11 interim stocks) = net + missing inflows.
    # At a fixed loss, the smallest missing inflow uses the LARGEST opening.
    need=max(0.,loss*(opening+tol)-max_net)
    return dict(net_t=net,zero_loss_cap_t=max_net,first_month_loss_t=opening*loss,
                omitted_inflow_floor_t=need,
                loss_upper=max_net/(opening+tol) if max_net>=0 else None,
                robust_incompatible=need>0)


def archive(folder):
    from bs4 import BeautifulSoup
    from pypdf import PdfReader
    entries=read(CAT)['sources']
    for name,info in entries.items():
        if info['used']:
            path=folder/info['file']
            require(path.stat().st_size==info['size'] and digest(path)==info['sha256'],name)

    def pages(key,pos):
        doc=PdfReader(folder/entries[key]['file'])
        return {i:doc.pages[i-1].extract_text().replace(',','') for i in pos}

    def compact(s):
        return ''.join(s.split())

    def check(s,*parts):
        require(all(x in compact(s) for x in parts),'Missing source anchor '+str(parts))

    for k in ('lc_fees_web','cnfin_web'):
        raw=(folder/entries[k]['file']).read_bytes()
        txt=BeautifulSoup(raw,'html.parser').get_text()
        check(txt,'仓储费为5元/吨·天')
        if k=='lc_fees_web':
            check(txt,'广期所发〔2023〕160号','2023年12月1日起')
    rule=pages('lc_rule',[4,7,9,11])
    check(rule[4],'第10个交易日','最后交易日后的第3个交易日')
    check(rule[7],'3月、7月、11月','重新申请注册')
    check(rule[9],'可免于质量检验','每批10吨')
    check(rule[11],'第六十二条','仓库应当及时补足','赔偿提货人')
    check(pages('lc_cost',[5])[5],'仓储费5元/吨·天','8000元/批','9000元/批','配合质检费20元/吨','入库费25元/吨')
    require(PLAN['fees']==dict(storage_daily=5,entry=25,assist=20,batch=10,small=9000,bulk=8000),
            'Cost labels')
    days=[x['d'] for x in read(folder/entries['lc2407']['file'])]
    require(sorted(set(days))==days,'Trading days')
    values={}
    evidence=[]
    for key in ['zang_21','zang_23','zang_25','tian_23','tian_apr','tian_24','tian_25','yong_24','yong_25']:
        pos=entries[key]['locator']
        data=pages(key,pos if isinstance(pos,list) else [pos])
        page=next(t for t in data.values() if '库存量' in compact(t) and '生产量' in compact(t))
        if key.startswith('yong'):
            result=re.search(r'碳酸锂\s*吨\s*([\d.]+)\s+([\d.]+)\s+([\d.]+)',page)
            require(result is not None,'Yongshan production and sales')
            values['yong',2000+int(key[-2:])]=tuple(map(float,result.groups()))
            check(page,'订单较为稳定' if key=='yong_24' else '安全库存量随着增加')
            continue
        found=[]
        for label in ('生产量','销售量','库存量'):
            hits=re.findall(label+r'\s*吨\s*([\d.]+)\s+([\d.]+)',page)
            require(len(hits)==(1 if key.startswith('zang') else (3 if key=='tian_25' else 2)),key+label)
            found.append([float(v) for v in hits[int(key.startswith('tian'))]])
        check(page,'碳酸锂')
        if key=='zang_21':
            check(page,'委托加工等出库吨162','本年销售期初库存')
        if key=='zang_23':
            check(data[30],'本年生产量较上年同期增加')
        if key=='zang_25':
            check(page,'尽产尽销策略')
        if key in ['tian_24','tian_apr']:
            check(page,'部分在手订单已按计划生产但尚未交付','物流配送周期','质量验收流程')
        if key=='tian_25':
            check(data[2],'带强调事项段的无保留意见')
            check(data[20],'客户订单按时完成交付','减少资金占用')
        for lag,row in enumerate(zip(*found)):
            firm,year=key.split('_')
            idx=firm,(2024 if year=='apr' else 2000+int(year))-lag
            if idx in values:
                require(values[idx]==row,'Restatement or changed units')
            values[idx]=row
    check(pages('zang_24_share',[7])[7],'碳酸锂：全年实现产量11566吨','销量13582吨')
    require(values['zang',2024][:2]==(11566.,13582.),'Shareholder comparison')
    for (firm,y),(prod,sales,end) in sorted(values.items()):
        if (firm,y-1) not in values:
            continue
        initial=values[firm,y-1][-1]
        external=(firm,y)==('zang',2021)
        other=162. if external else 0.
        evidence.append(dict(firm=firm,year=y,opening=initial,production=prod,
                        sales=sales,closing=end,listed_other=other if external else None,
                        **accounting(initial,prod,sales,end,other,external)))
    return evidence,days


def charge(route,n):
    require(route in PLAN['routes'] and n>0,'Storage terms')
    p=PLAN['fees']
    added=0. if route=='receipt_like' else p['entry']
    if route.startswith('new_') and route!='new_exempt':
        fee=p['small'] if route=='new_10t' else p['bulk']
        added+=p['assist']+fee/p['batch']
    return added+n*p['storage_daily']


def sensitivity(spot,bid,n,route,r):
    """Nominal delivered-carry comparison. Charges are examples, not observed actual costs."""
    require(spot>0 and bid>0 and r>=0,'Nominal units')
    cost=charge(route,n)
    gap=spot+cost+spot*r*n/365.-bid
    threshold=(bid-spot-cost)*365./(spot*n)
    close(gap,(r-threshold)*spot*n/365.,1e-7)
    return gap,threshold


def expiry(days,contract,last):
    times=[d for d in days if d.startswith('20'+contract[2:4]+'-'+contract[4:]+'-')]
    require(len(times)>=13 and times[9]==last,'Last trading session')
    return times[12]


def compute(base,folder):
    docs=read(CAT)['sources']
    prior=read(march.OUT)
    snapshot=march.validate(prior)
    data=base/'联合检验_20261219/报价/复核表'
    require(read(data/'audit.json')==prior,'Changed measurements')
    def table(name):
        return rows(data/name,prior['local_sha256'][name])
    stock,days=archive(folder)
    quotes=mapped(table('spot.csv'),'day')
    legs=table('intraday.csv')
    expect={(row[1],c) for row in march.PLAN['dates'] for c in row[3:5]}
    require(len(legs)==len(expect)==8 and {(k['day'],k['contract']) for k in legs}==expect,'All quotes')
    calendar={c:expiry(days,c,d) for c,d in snapshot['expiries'].items()}
    result=[]
    for leg in legs:
        c=leg['contract']
        day=leg['day']
        last=calendar[c]
        require(leg['expiry']==snapshot['expiries'][c],'Quote mismatch')
        lag=(date.fromisoformat(last)-date.fromisoformat(day)).days
        for route,rule,px,shift,r in product(*(PLAN[k] for k in
                 ('routes','methods','prices','days_to_add','rates'))):
            p=float(quotes[day][px])
            f=float(leg[rule])
            gap,threshold=sensitivity(p,f,lag+shift,route,r)
            result.append(dict(day=day,contract=c,end=last,days=lag+shift,route=route,rule=rule,
                   price=px,shift=shift,rate=r,gap=gap,break_even_rate=threshold,
                   fee=charge(route,lag+shift),prior_99=p-.99*f,raw_difference=p-f))
    pairs=[]
    for day in sorted(quotes):
        group=[r for r in result if r['day']==day and r['shift']==0 and r['rate']==0]
        for m in PLAN['methods']:
            for px in PLAN['prices']:
                two=[r for r in group if r['price']==px and r['rule']==m]
                prior99=min(r['prior_99'] for r in two)
                old=next(r for r in snapshot['days'] if r['day']==day)['gap_CNY_per_ton']
                close(prior99,old[m+'_'+px],1.e-4)
                best={}
                for route in PLAN['routes']:
                    a=[r for r in two if r['route']==route]
                    require(len(a)==2,'Pair of maturities')
                    best[route]=min(r['gap'] for r in a)
                pairs.append(dict(day=day,rule=m,price=px,base=prior99,**best))
    counts=[]
    for route,rule,px,shift,r in product(*(PLAN[k] for k in
             ('routes','methods','prices','days_to_add','rates'))):
        available={x['day'] for x in result if
                   (x['route'],x['rule'],x['price'],x['shift'],x['rate'])==(route,rule,px,shift,r)
                   and x['gap']<=0}
        counts.append(dict(route=route,rule=rule,price=px,shift=shift,rate=r,admissible=len(available)))
    use=[d for d in docs.values() if d['used']]
    summary=dict(downloaded=len(use),new_url=sum(not d['same_url_prior'] for d in use),failed=len(docs)-len(use),
                 firms=stock,calendar=calendar,legs=len(legs),cases=len(result),groups=len(counts),
                 selected=[{k:round(v,5) if isinstance(v,float) else v for k,v in g.items()}
                           for g in pairs if g['price']=='lower' and g['rule'] in ('scheduled_bid','post_bid')],
                 coverage=[x for x in counts if x['rule']=='post_bid' and x['shift']==0],
                 fees_are_scenarios=True,identified=False,original_model_changed=False)
    return summary,{'balances.csv':stock,'cases.csv':result,'envelopes.csv':pairs,'counts.csv':counts}


def validate(rec):
    check_hashes(rec,FILES)
    march.validate(read(march.OUT))
    v=rec['summary']
    require(v['legs']==8 and v['cases']==2880 and v['groups']==360 and
            len(v['selected'])==8 and len(v['coverage'])==24 and v['fees_are_scenarios']
            and not v['identified'] and not v['original_model_changed'],'Design')
    require(v['downloaded']==15 and v['new_url']==8 and v['failed']==3 and len(v['firms'])==9,
            'Coverage')
    require(v['calendar']=={'LC2404':'2024-04-19','LC2405':'2024-05-22','LC2406':'2024-06-20'},
            'Calendar')
    for x in v['firms']:
        a=accounting(x['opening'],x['production'],x['sales'],x['closing'],
                     x['listed_other'] or 0.,x['listed_other'] is not None)
        require(all(v==x[k] for k,v in a.items()),'Stock identity')
    for row in v['selected']:
        close(row['new_exempt']-row['receipt_like'],25)
        close(row['new_20t']-row['new_exempt'],820)
        close(row['new_10t']-row['new_20t'],100)
    return v


def run(base,out):
    folder=base/'机制诊断_20261219/仓储依据/原件'
    summary,tables=compute(base,folder)
    rec=dict(summary=summary,sha256_lf=fingerprints(FILES))
    validate(rec)
    return finish(private_directory(out),rec,tables)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('out','base'):
        p.add_argument('--'+k,type=Path)
    args=p.parse_args()
    require(bool(args.base)==bool(args.out),'Use both folders')
    z=validate(run(args.base,args.out) if args.base else read(OUT))
    print(z['calendar'],len(z['firms']),z['cases'])
