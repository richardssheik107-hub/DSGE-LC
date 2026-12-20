"""Ore delivery, initial recognition and later quotation are distinct events."""
import argparse
import os
from datetime import date
from itertools import product
from pathlib import Path
import re

import numpy as np
from scipy.optimize import linprog, OptimizeWarning
import warnings

from . import bill_check_sources as prior
from .record import (ROOT, VERIFY, check_hashes, close, digest, finish, fingerprints,
                     private_directory, read, require, write_json)

OUT = VERIFY/'lc_evidence_mineral_clock_20261220.json'
REF = ROOT/'references/lc_evidence_mineral_clock_20261220.json'
FILES = [REF,prior.MANIFEST,Path(prior.__file__).resolve(),Path(__file__).resolve()]
PLAN = dict(asof='2025-12-31',lag='calendar month of fixing minus month of control',
            rounding=.005, masks=['since_control_012','since_control_123','calendar_123'],
            units='Wet ore tonnes or initial ex-tax book value in ten thousand CNY. '
                  'GC amounts and 6 percent normalized dry tonnes are separate.',
            note='Condition on unpriced balance at year end. Timing only. No estimated cost shock.')


def public_files(site,download=False):
    import pypdfium2 as pdf
    docs = read(REF)['sources']
    if download:
        import requests
        private_directory(site)
    table = {}
    for key,spec in docs.items():
        file = site/spec['local_file']
        require(file.resolve().parent==site.resolve(), 'Invalid source path')
        if download:
            res = requests.get(spec['url'],timeout=(10,60))
            res.raise_for_status()
            require(res.content.startswith(b'%PDF-'), 'Non-PDF response')
            with file.open('xb') as f:
                f.write(res.content)
        require(file.stat().st_size==spec['bytes'] and digest(file)==spec['sha256'], key)
        with pdf.PdfDocument(file) as doc:
            for n in spec['pages']:
                page = doc[n-1]
                raw = page.get_textpage()
                table[key,n] = ' '.join(raw.get_text_bounded().split())
                raw.close()
                page.close()
    return table


def source_checks(pages):
    def get(name,n,*checks):
        line = pages[name,n].replace(' ','')
        for term in checks:
            require(term in line, f'{name} p{n} {term}')
        return line
    get('gc0',3,'发出采购订单','交货时间','交货地点','4.8%')
    get('gc0',4,'有效期为5年','据实结算')
    deal = []
    for name,day,notice,term,size,price,total,payments in [
        ('gc4','2026-04-27','2026-033','4-6',20000,16000,3.2,
         ['五个工作日','50%','1.6亿元','投产时间及产能爬坡','8,000元/吨','装车后']),
        ('gc9','2026-09-15','2026-093','9-12',60000,15000,9.,
         ['发货通知书','3个工作日','30%','卸车后','广期所月度均价'])]:
        t = date.fromisoformat(day)
        get(name,1,notice,f'{t.year}年{t.month}月{t.day}日签署','四川国城锂业','马尔康金鑫矿业')
        get(name,2,term+'月',f'{size:,}干吨±20%','折干折6%',f'{price/10000:g}万元/吨',
            f'{total:g}亿元','暂定含税单价','月度为节点','第三方化验','5.0%',*payments)
        close(size*price,total*1.e8)
        deal.append(dict(signed=day,first=t.month,last=int(term.split('-')[1]),
                         reference=size,range=[int(.8*size),int(1.2*size)],
                         price=price,value_cny=size*price))
    get('gc4',3,'其他各类关联交易总金额为0万元')
    get('gc26',42,'20,000干吨±20%','3.2亿元','2026年4月27日')
    get('gc26',190,'金鑫矿业锂精矿373,924,839.94','关联交易')
    get('gc7',1,'6万吨电池级碳酸锂生产线已正式投产','产能爬坡')
    get('gc7',2,'2026年7月13日')
    get('gc9',3,'37,392.48万元','前述担保外')
    get('gc26q3',4,'国城锂业','一期工程转固')
    get('ys6',3,'到港月月均价','提货后1-2个月')
    get('ys6',4,'一季度所产碳酸锂至二季度才实现销售')
    get('ys6',10,'2025年7月开始')
    get('ys6',11,'分批点价')
    get('ys6',12,'提货前','100%','1-2个月')
    get('ys6',13,'作为存货入库成本','初始入库成本','当期损益')
    get('ys6',40,'发货月','价格错配3个月')
    get('ys6a',10,'广期所','公允价值')
    get('ys6a',11,'最终结算不含税金额','初始入库成本')
    get('ys6a',12,'货物交接单')
    get('ys25',97,'月末一次加权平均法')
    get('ys25',126,'498,654,937.73')
    get('ys25',142,'60,499,932.91','71,115,152.91')
    get('ys11',5,'提货前1个工作日','合同签署后2-4个月','多退少补')
    get('ys11',6,'支付全部暂定货款后','第一承运人')
    get('ys11',8,'2025年第四季度起','52,967.62')
    get('ys11',9,'最终采购价格')
    get('ys11',10,'前置点价','延后点价')
    get('ys11',13,'6,561.21','49,865.49')
    get('ys8r',85,'期货价格','公允价值')
    get('ys8r',87,'产成品','分批办理采购业务点价结算')
    get('ys8r',75,'均已到港','2026年6月末','已使用完毕')
    get('ys8r',77,'3个月以上','2026年1月份完成销售')
    get('sz9',5,'2024年度','滞后于锂盐','销售结转成本较高')
    get('sz9',22,'未能按期供货','510.85万元')
    get('zks',1,'中矿资源')
    get('zks',5,'自有锂精矿运输周期约为2个月')
    versions = []
    supply = []
    for name,transit,inventory,turn,start in [('ys8r',75,77,78,86),('ys8a',46,48,49,57)]:
        stream = get(name,transit,'49,865.49','1-4月陆续入库')
        matches = re.findall(r'锂辉石2026年1(-[34])?月(?:陆续)?入库([0-9,]+\.\d{2})',stream)
        batches = [(int(t[1:]) if t else 1,float(x.replace(',',''))) for t,x in matches]
        require([a for a,b in batches]==[1,1,1,3,4], 'Incomplete arrivals')
        supply.append(batches)
        get(name,inventory,'2,701.04','3,860.17','49,865.49')
        get(name,turn,'69,774.53','100.00%','领用或销售')
        get(name,start,'数量（湿吨）','点价')
        get(name,start+1,'35,130.07','15,310.10','50,440.17','40,691.30','4,755.40','13,699.22')
        versions.append(prior.parse_lots(pages[name,start]+' '+pages[name,start+1]))
    require(versions[0]==versions[1] and supply[0]==supply[1], 'Conflicting filings')
    return deal,supply[0],versions[0]


def gc_contracts(deals):
    early,late = deals
    require(early['value_cny']==320_000_000 and late['value_cny']==900_000_000,'Deals')
    # A reference unit price is not a final price. Do not identify realized volume.
    first = 373_924_839.94
    other = 37_392.48*1.e4
    close(first,other,50.)
    return dict(terms=deals,prepaid_cny=early['value_cny']//2,
                nominal_offset=8000*early['reference'],later_prepaid_fraction=.3,
                purchases_cny=first,apparent_difference_cny=other-first,
                relative_to_indication=first/early['value_cny'],
                if_only_deal_same_basis=[first/n for n in reversed(early['range'])],
                days_to_period_end=(date(2026,6,30)-date(2026,4,27)).days,
                days_to_announcement=(date(2026,7,14)-date(2026,4,27)).days)


def routing(lots):
    year_end = date.fromisoformat(PLAN['asof'])
    def month(s):
        t = date.fromisoformat(s)
        return (t.year-year_end.year)*12+t.month-year_end.month
    support = []
    for item in lots:
        origin,first,last = [month(item[k]) for k in ('date','first','last')]
        require(-1<=origin<=0<first<=last<=3,'Observation window')
        support.append(dict(cohort=origin,calendar=list(range(first,last+1)),
                            lag=list(range(first-origin,last-origin+1))))
    return support


def linear(c,**kwargs):
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore','Unrecognized options detected.*',OptimizeWarning)
        # Imported tests may already share an initialized HiGHS scheduler.
        options = {'threads':1} if __name__=='__main__' or os.getenv('LC_ONE_THREAD')=='1' else {}
        r = linprog(c,method='highs-ds',options=options,**kwargs)
    require(r.success,'Linear allocation')
    return r


def timing_gap(support,weight,spec):
    """Smallest fraction requiring a different calendar. Check both cut and flow."""
    w = np.asarray(weight,dtype=float)
    n = len(w)
    axis = 'calendar' if spec=='calendar_123' else 'lag'
    dates = np.arange(1,5)
    observed = np.array([[t in r[axis] for t in dates] for r in support],int)
    # A fixed allocation is conditioned on the amount still open at 31 December.
    # Check aggregate shares only, allowing reallocations within every row.
    if axis=='lag':
        proposed = (0,1,2) if spec.endswith('012') else (1,2,3)
        kernel = np.array([[float(t in proposed and t+r['cohort']>0) for t in dates] for r in support])
    else:
        kernel = np.tile([1.,1.,1.,0.],(n,1))
    kernel /= kernel.sum(1,keepdims=True)
    allowed = [(i,j) for i in range(n) for j in range(4) if observed[i,j]]
    incidence = np.array([np.eye(n+4)[i]+np.eye(n+4)[n+j] for i,j in allowed]).T
    b = np.r_[w,w@kernel]
    primal = linear(-np.ones(len(allowed)),A_ub=incidence,b_ub=b)
    require(np.min(primal.x)>=-1.e-8 and np.max(incidence@primal.x-b)<1.e-7,'Flow infeasible')
    cuts = []
    for z in product((0,1),repeat=4):
        forced = (observed@(1-np.array(z))==0).astype(float)
        c = forced-kernel@z
        cuts.append((float(w@c),list(np.flatnonzero(z).astype(int)+1),c))
    gap,subset,coeff = max(cuts,key=lambda r:r[0])
    close(gap,w.sum()+primal.fun,1.e-7)
    half = PLAN['rounding']
    lower = max(0.,gap-half*abs(coeff).sum())/(w.sum()+n*half)
    return dict(rule=spec,share=(w@kernel/w.sum()).tolist(),deficient_set=list(map(int,subset)),
                moved=gap/w.sum().item(),robust_lower=float(lower))


def by_clock(support,w,axis):
    n = len(w)
    half = PLAN['rounding']
    def bounds(events):
        minimum,maximum = [sum(x+sign*half for x,r in zip(w,support,strict=True)
                               if fn(t in events for t in r[axis]))
                           for sign,fn in ((-1,all),(1,any))]
        return [max(0.,minimum/(sum(w)+n*half)),min(1.,maximum/(sum(w)-n*half))]
    return dict(single=[bounds([t]) for t in range(1,5)],third_or_later=bounds([3,4]))


def wet_split(wet,bill,arrived,budget):
    """Lower cost of arrivals and upper amount retainable under fixed unit values.

    Half-unit bounds are relaxed independently in the favorable direction.
    With month-end average valuations, unit floors for retained tonnes are
    assumptions. Raw debits need not equal the initial value of identified ore.
    """
    d = PLAN['rounding']
    cap = np.array(wet)+d
    need = arrived-d
    unit = (np.array(bill)-d)/cap
    upper = budget+d
    take = linear(unit,A_eq=np.ones((1,len(wet))),b_eq=[need],bounds=list(zip(np.zeros(len(wet)),cap)))
    hold = linear(-np.ones(len(wet)),A_ub=[unit],b_ub=[upper],bounds=list(zip(np.zeros(len(wet)),cap)))
    remain,room,debit,mass = need,upper,0.,0.
    for i in np.argsort(unit):
        x = min(remain,cap[i])
        debit += unit[i]*x
        remain -= x
        y = min(room/unit[i],cap[i])
        mass += y
        room = max(0.,room-y*unit[i])
    close(debit,take.fun)
    close(mass,-hold.fun)
    return dict(budget=budget,initial_lower=float(debit),outside_value=float(max(0.,debit-upper)),
                retained_t_ceiling_if_cost_floor=float(mass),
                outside_t_if_cost_floor=float(max(0.,need-mass)),
                low_unit_cny=float(min(unit)*1.e4),stay_all_max_unit_cny=float(1.e4*upper/need),
                unit_discount_needed=float(max(0.,1-upper/(min(unit)*need))),
                dilution_needed=float(max(0.,1-upper/debit)))


def stock(lots,deliveries):
    arrived,transit = 15310.10,35130.07
    close(arrived+transit,50440.17)
    w = [r['wet_t'] for r in lots]
    b = [r['initial_ex_tax_10k'] for r in lots]
    close(sum(w),arrived+transit,.045)
    close(sum(b),40691.30,.045)
    d = PLAN['rounding']
    feasible = []
    for choose in product((0,1),repeat=len(w)):
        difference = sum(a*t for a,t in zip(choose,w,strict=True))-arrived
        other = sum((1-a)*t for a,t in zip(choose,w,strict=True))-transit
        if abs(difference)<=d*(1+sum(choose)) and abs(other)<=d*(1+len(w)-sum(choose)):
            feasible.append(dict(rows=[j+1 for j,t in enumerate(choose) if t],cost=float(np.dot(choose,b))))
    require(len(feasible)==1,'Conditional whole-row assignment')
    # A date row can aggregate shipments; do not assume it is physically indivisible.
    total = 49865.49
    close(sum(x for end,x in deliveries),total,.03)
    close(total,498654937.73/1.e4,.005)
    close(2701.04+3860.17,6561.21)
    arrival_floor = [sum(x-d for end,x in deliveries if end<=t)/(total+d) for t in (1,3)]
    bounds = [wet_split(w,b,arrived,limit) for limit in (6561.21,2701.04)]
    # A timing-only counterexample to treating the two years' outstandings as physical use.
    close(60499932.91/1.e4,6049.99,.005)
    close(sum(x['loss_2025_10k'] for x in lots),4755.40,.045)
    close(sum(x['subsequent_loss_10k'] for x in lots),13699.22,.045)
    return dict(wet_plant=arrived,wet_transit=transit,whole=feasible[0],
                split_lower=bounds,all_transit_amount=total,arrival_floor=arrival_floor,
                by_march_exclusion_cap=(deliveries[-1][1]+d)/(total-d))


def compute(pages):
    gc,deliveries,lots = source_checks(pages)
    exposure = routing(lots)
    checks = {}
    for basis in ('wet_t','initial_ex_tax_10k'):
        weights = [r[basis] for r in lots]
        checks[basis] = dict(printed_sum=sum(weights),calendar=by_clock(exposure,weights,'calendar'),
                             lag=by_clock(exposure,weights,'lag'),
                             tests=[timing_gap(exposure,weights,s) for s in PLAN['masks']])
    result = dict(plan=PLAN,sha256_lf=fingerprints(FILES),n_pdf=len(read(REF)['sources']),
                  n_pages=len(pages),contracts=gc_contracts(gc),window=checks,stock=stock(lots,deliveries))
    detail = [dict(**r,lags='/'.join(map(str,w['lag'])),months='/'.join(map(str,w['calendar'])))
              for r,w in zip(lots,exposure,strict=True)]
    return result,{'scope.csv':detail,'arrival.csv':[dict(latest_month=m,amount_10k=x) for m,x in deliveries]}


def validate(result):
    check_hashes(result,FILES)
    require(result['plan']==PLAN and result['n_pdf']==14 and result['n_pages']==47,'Evidence scope')
    c = result['contracts']
    close(c['prepaid_cny'],c['nominal_offset'])
    for v in result['window'].values():
        require([r['rule'] for r in v['tests']]==PLAN['masks'],'Missing timing comparison')
        for t in v['tests']:
            close(sum(t['share']),1.)
            require(0<t['robust_lower']<=t['moved']<=1.,'Calendar gap')
        for axis in ('calendar','lag'):
            require(all(0<=l<=h<=1 for l,h in v[axis]['single']),'Invalid time interval')
    details = result['stock']
    require(details['whole']['rows']==[1,2,3,7] and
            0<details['arrival_floor'][0]<=details['arrival_floor'][1]<=1,'Arrival ambiguity')
    for side in details['split_lower']:
        require(side['outside_value']>0 and side['unit_discount_needed']>0,'Conditional account bound')
    return result


def run(site,out,download=False):
    private_directory(out)
    v,tables = compute(public_files(site,download))
    return finish(out,validate(v),tables)


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ('site','out'):
        cli.add_argument('--'+key,required=True,type=Path)
    cli.add_argument('--download',action='store_true')
    cli.add_argument('--publish',action='store_true')
    args = cli.parse_args()
    v = run(args.site,args.out,args.download)
    if args.publish:
        write_json(OUT,v)
    print(v['n_pdf'],v['n_pages'],[r['robust_lower'] for r in v['window']['wet_t']['tests']])
