"""Reconcile a refiner's own output, conversion by another plant and customer acceptance."""
import argparse
from pathlib import Path
import re

from .record import (ROOT, VERIFY, check_hashes, close, digest, fingerprints, finish, private_directory,
                     read, require, write_json)

REF = ROOT/'references/lc_evidence_tolling_20261220.json'
OUT = VERIFY/'lc_evidence_tolling_20261220.json'
FILES = [REF,Path(__file__).resolve()]
SRC = read(REF)['sources']
NUM = r'(\d+\.\d{2})'


def fetch(dest):
    import requests
    target = private_directory(dest)
    for item in SRC.values():
        require(item['url'].startswith('https://static.cninfo.com.cn/finalpage/'),'Official PDF')
        r = requests.get(item['url'],timeout=50,allow_redirects=False)
        require(r.status_code==200 and r.content.startswith(b'%PDF-'),'Official filing unavailable')
        f = target/item['file']
        with f.open('xb') as p:
            p.write(r.content)
        require(digest(f)==item['sha256'],'Version changed')


def pages(folder):
    import pypdfium2 as pdf
    data = {}
    for k,src in SRC.items():
        p = folder/src['file']
        require(digest(p)==src['sha256'] and p.stat().st_size==src['bytes'],'Source fingerprint')
        with pdf.PdfDocument(p) as doc:
            require(len(doc)==src['pdf_pages'],'Source length')
            for block in src['pages']:
                a = list(map(int,block.split('–')))
                for i in range(a[0],a[-1]+1):
                    page = doc[i-1]
                    txt = page.get_textpage()
                    data[k,i] = re.sub(r'[\s,，]','',txt.get_text_bounded()).replace('（','(').replace('）',')')
                    txt.close()
                    page.close()
    return data


def numbers(text,pattern):
    match = re.findall(pattern,text)
    require(len(match)==1,'Unique table row '+pattern)
    return [float(x) for x in match[0]]


def parse(p):
    a = {n:t for (k,n),t in p.items() if k=='sxd'}
    for n,phrase in [(1,'第10225/11528号'),(15,'产能利用率=实际产量(自产)/实际产能'),
                     (16,'委托给非关联第三方'),(18,'耗电数据不包含办公相关用电量'),
                     (20,'以销定产、适量备库'),(20,'工业级碳酸锂现货价格'),
                     (49,'委托加工的产品已全部完成销售'),(50,'仅根据加工数量以吨为单位收取加工费'),
                     (51,'安全责任由山西东拓承担'),(53,'生产进度由山西东拓按照需求安排'),
                     (53,'产成品的所有权与控制权仍由山西东拓享有'),
                     (54,'受托加工方仅收取固定金额加工费'),(54,'现货均价乘以一定折扣率'),
                     (55,'承担主要运输责任、存货风险、定价权及履约义务'),
                     (58,'预留库存以保障其他客户'),(59,'2025年11月6日'),
                     (60,'实际产能为当月可实现的最高理论产能'),
                     (61,'产能利用率已全部核查'),(62,'产能未用满的情况下进行委托加工'),
                     (69,'按暂定价格支付预付款月度结算')]:
        require(phrase in a[n],f'Filing evidence p{n}: {phrase}')
    require('浙江东晶电子股份有限公司' in p['djn',1] and '公司于2025年10月设立山西东拓' in p['djn',19],
            'Annual report and perimeter')
    annual = numbers(p['djn',18],'电池级碳酸锂销售量吨'+NUM+'100.00%生产量吨'+NUM+'100.00%库存量吨'+NUM+'100.00%')
    income,cost,margin = numbers(p['djn',18],'电池级碳酸锂'+NUM*3+'%100.00%100.00%')
    close(100*(1-cost/income),margin,.005)
    power = numbers(a[17],r'用电量\(度\)'+NUM+'/'+NUM*2+'%'+NUM*2+'%'+NUM)
    close(power[0]+power[1]+power[3],power[-1],.02)
    received = numbers(a[52],r'11月运抵原材料(\d+)吨12月运抵原材料(\d+)吨合计运抵原材料(\d+)吨')
    supplied = numbers(a[53],r'11月交付(\d+)吨12月交付(\d+\.\d)吨合计交付(\d+\.\d)吨')
    feed,fee,yld,finished = numbers(a[59],r'加工(\d+)吨工业级碳酸锂加工费(\d+)元/吨加工收率以(\d+)%计即产出电池级碳酸锂(\d+\.\d)吨')
    charge,coverage = numbers(a[61],'宜昌容汇锂电新材料有限公司'+NUM*2+'%')
    close(coverage,100.)
    close(feed*yld/100,finished)
    for v,t in [(received,feed),(supplied,finished)]:
        close(v[0]+v[1],v[2])
        close(v[2],t)
    sales = re.findall(NUM*2+r'2025年(1[012])月2025年\3月收货确认单',a[25]+a[26]+a[27])
    require([x[2] for x in sales]==['11','12','11','12','12','12','10','12'],'Eight customer-month groups')
    for net,tax,mo in sales:
        require(net+tax.rstrip('0').rstrip('.') in a[43]+a[44],'Revenue cross-check')
    close(sum(float(x[0]) for x in sales)*10000,income,len(sales)*50.)
    months = []
    for i,m in enumerate(('10','11','12')):
        end = NUM if i else '-'
        oper = numbers(a[15],'2025年'+m+'月'+NUM*2+end+NUM*3+'%')
        ship = numbers(a[60],m+'月'+NUM*3+'%'+NUM*3+end)
        if not i:
            oper.insert(2,0.)
            ship.append(0.)
        cap,q,t,days,rate,u = oper
        c,y,util,orders,accepted,own,toll = ship
        for x,z in [(c,cap),(y,q),(u,util),(t,toll),(q/days,rate),(100*q/cap,u),
                    (own+toll,accepted),(toll,([0]+supplied)[i])]:
            close(x,z,.005)
        vals = [r for r in sales if r[2]==m]
        amounts = [sum(float(r[j]) for r in vals)*10000 for j in (0,1)]
        months.append(dict(month='2025-'+m,capacity=cap,days=days,produced=q,toll=t,
                           utilization=u,orders=orders,accepted=accepted,own_accepted=own,
                           delivered_input=([0]+received)[i],power_kwh=power[(0,1,3)[i]],
                           net_yuan=amounts[0],tax_incl_yuan=amounts[1],customer_groups=len(vals)))
    return months,annual,dict(accepted_fee_yuan=charge*10000,contract_fee=fee,recovery=yld/100)


def bridge(own0,own1,toll0,toll1,half=.005):
    """Difference decomposition and conditional maximum if the later delivery was completed earlier."""
    require(min(own0,own1,toll0,toll1)>half>=0 and toll0>toll1,'Declining external quantities')
    u,t = own1-own0,toll1-toll0
    base = own0+toll0
    combined = (own1+toll1)/base-1
    close(u/base+t/base,combined)
    # No initial toll supply. For total B and month-one deliveries d, attributed completions
    # can move earlier, z >= d. The combined change is u + B - 2z. Treat BOTH monthly
    # reported amounts separately rounded, B high = B + 2*half.
    upper = u+2*half+(toll0+toll1+2*half)-2*(toll0-half)
    return dict(own_change=own1/own0-1,toll_change=toll1/toll0-1,combined_change=combined,
                own_add=u/base,toll_add=t/base,own_share_start=own0/base,own_share_end=own1/(own1+toll1),
                break_even_weight=u/(-t),combined_level_change=u+t,upper_change_t=upper)


def summarize(months,annual,fees):
    def total(k):
        return sum(r[k] for r in months)
    accepted,produced,ending = annual
    close(total('produced')+total('toll'),produced)
    close(total('accepted'),accepted)
    close(produced-accepted,ending)
    stock = 0.
    for r in months:
        stock += r['produced']-r['own_accepted']
        require(stock>=0,'Self-produced inventory')
        r.update(implied_end_t=stock,net_per_t=r['net_yuan']/r['accepted'],
                 incl_per_t=r['tax_incl_yuan']/r['accepted'],kwh_per_t=r['power_kwh']/r['produced'])
    close(stock,ending)
    first,nov,dec = months
    data = bridge(nov['produced'],dec['produced'],nov['toll'],dec['toll'])
    fee = fees['accepted_fee_yuan']/total('toll')
    price_low = (dec['net_yuan']-dec['customer_groups']*50)/(dec['accepted']+.005)
    price_high = (nov['net_yuan']+nov['customer_groups']*50)/(nov['accepted']-.005)
    needed = nov['accepted']+dec['accepted']-first['implied_end_t']-nov['capacity']-dec['capacity']
    data.update(net_change=dec['net_per_t']/nov['net_per_t']-1,
                price_growth_floor=price_low/price_high-1,incl_change=dec['incl_per_t']/nov['incl_per_t']-1,
                own_delivery_change=dec['own_accepted']/nov['own_accepted']-1,
                accepted_change=dec['accepted']/nov['accepted']-1,
                utilization_pp=dec['utilization']-nov['utilization'],
                own_kwh_change=dec['kwh_per_t']/nov['kwh_per_t']-1,
                toll_share=total('toll')/produced,min_outside_t=max(0.,needed),
                apparent_load=[(m['produced']+m['toll'])/m['capacity'] for m in [nov,dec]],
                contract_yuan=fees['contract_fee'],accounting_per_t=fee,
                implied_fee_factor=fees['contract_fee']/fee,
                equivalent_carry=nov['delivered_input']*fees['recovery']-nov['toll'])
    close(data['equivalent_carry'],dec['toll']-dec['delivered_input']*fees['recovery'])
    return data


def validate(v):
    check_hashes(v,FILES)
    require(v['articles']=={k:r['sha256'] for k,r in SRC.items()} and v['window']==['2025-10','2025-12'],
            'Company documents and time')
    x = v['comparison']
    close(x['own_change']*x['own_share_start'],x['own_add'])
    close(x['toll_change']*(1-x['own_share_start']),x['toll_add'])
    close(x['own_add']+x['toll_add'],x['combined_change'])
    close(x['own_add']+x['break_even_weight']*x['toll_add'],0)
    close(x['own_share_start']*(1+x['own_change'])/(1+x['combined_change']),x['own_share_end'])
    close(x['combined_level_change']+.030,x['upper_change_t'])
    close(x['implied_fee_factor']*x['accounting_per_t'],x['contract_yuan'])
    require(0<x['price_growth_floor']<=x['net_change'] and x['incl_change']>0 and
            x['own_change']>0>x['combined_change'] and x['upper_change_t']<0 and
            x['own_delivery_change']>0>x['accepted_change'] and 0<x['toll_share']<1 and
            x['min_outside_t']>0 and x['equivalent_carry']>0 and x['utilization_pp']>0 and
            x['own_kwh_change']>0 and len(x['apparent_load'])==2 and min(x['apparent_load'])>1,
            'Company reconciliation')
    return x


def run(folder,out):
    sig = fingerprints(FILES)
    months,annual,fees = parse(pages(folder))
    stats = summarize(months,annual,fees)
    v = dict(sha256_lf=sig,articles={k:r['sha256'] for k,r in SRC.items()},
             window=['2025-10','2025-12'],comparison=stats)
    validate(v)
    return finish(private_directory(out),v,{'monthly.csv':months})


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('folder','out','fetch'):
        parser.add_argument('--'+name,type=Path)
    parser.add_argument('--publish',action='store_true')
    args = parser.parse_args()
    if args.fetch:
        require(not args.folder and not args.out and not args.publish,'Fresh retrieval')
        fetch(args.fetch)
        parse(pages(args.fetch))
    else:
        require(bool(args.folder)==bool(args.out) and (not args.publish or args.folder),'Need both inputs')
        v = run(args.folder,args.out) if args.folder else read(OUT)
        if args.publish:
            write_json(OUT,v)
        print(validate(v))
