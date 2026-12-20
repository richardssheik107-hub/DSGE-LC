"""Separate production, toll service, surplus sales and metal inventories at one recycler."""
import argparse
from calendar import monthrange
from datetime import date
from pathlib import Path
import re

from .record import (ROOT, VERIFY, check_hashes, close, digest, fingerprints, finish, private_directory,
                     read, require, write_json)

REF = ROOT/'references/lc_evidence_production_owner_20261220.json'
OUT = VERIFY/'lc_evidence_production_owner_20261220.json'
FILES = [REF,Path(__file__).resolve()]
SRC = read(REF)['sources']
NUM = r'(\d+\.\d{2})'
PERIODS = ['2020','2021','2022','2023H1']


def fetch(dest):
    import requests
    out = private_directory(dest)
    for src in SRC.values():
        require(src['url'].startswith('https://reportdocs.static.szse.cn/UpFiles/rasinfodisc1/'),'Source')
        r = requests.get(src['url'],timeout=50,allow_redirects=False)
        require(r.status_code==200 and r.content.startswith(b'%PDF-'),'Official filing unavailable')
        f = out/src['file']
        with f.open('xb') as handle:
            handle.write(r.content)
        require(digest(f)==src['sha256'],'Changed PDF')


def pages(folder):
    import pypdfium2 as pdf
    out = {}
    for key,src in SRC.items():
        path = folder/src['file']
        require(path.stat().st_size==src['bytes'] and digest(path)==src['sha256'],'Source hash')
        with pdf.PdfDocument(path) as doc:
            require(len(doc)==src['pdf_pages'],'Page count')
            for block in src['pages']:
                r = list(map(int,block.split('–')))
                for n in range(r[0],r[-1]+1):
                    page = doc[n-1]
                    handle = page.get_textpage()
                    out[key,n] = re.sub(r'[\s,，]','',handle.get_text_bounded()).replace('（','(').replace('）',')')
                    handle.close()
                    page.close()
    return out


def row(text,expression):
    match = re.findall(expression,text)
    require(len(match)==1 and isinstance(match[0],tuple),'Unique table line '+expression)
    return [float(x) for x in match[0]]


def quotes(p):
    markers = {
        ('jr1',1):'210Z0161号',('jr1',6):'获取固定加工费收入',('jr1',22):'待交付成品的所有权归客户',
        ('jr2',1):'赣州吉锐新能源科技股份有限公司',('jr2',104):'结合生产能力、原材料备货情况',
        ('jr2',105):'约定回收率的产品作为盈余产品对外销售',
        ('jr3',1):'二〇二三年九月',('jr3',128):'碳酸锂库存、极片废料库存',
        ('jr3',129):'更多考虑签署受托加工订单',('jr3',145):'原材料及待交付成品的所有权归客户',
        ('jr3',146):'发行人不承担该原材料价格变动的风险',('jr3',147):'第二条磷酸铁锂回收生产线',
        ('jr3',148):'收率未能达到客户要求不产生盈余产品',('jr3',150):'单价确认方式均未明确约定',
        ('jr3',151):'盈余产品的所有权由发行人享有',('jr3',315):'以销定产、以产定采、适度库存',
        ('jr3',316):'自产销售发出商品为12月末发出',('jr3',317):'全部产品交付完成时确认加工收入',
        ('jr3',318):'额外耗用自身原材料补足差额部分'}
    for k,phrase in markers.items():
        require(phrase in p[k],f'Check {k} {phrase}')


def annual(p):
    x = {i:t for (k,i),t in p.items() if k=='jr3'}
    def supply(text,n,tag='受托加工'):
        z = row(text,'电池级碳酸锂产能'+NUM*n+'产量'+NUM*n+'其中：自产'+NUM*n+tag+NUM*n+
                '产能利用率'+(NUM+'%')*n)
        return [z[j:j+n] for j in range(0,len(z),n)]
    cap,total,own,toll,rate = supply(x[128],4)
    require([a[1:] for a in (cap,total,own,toll,rate)]==supply(p['jr1',5],3)==
            supply(p['jr2',133],3,'受托'),'Capacity versions')
    require(total==row(x[272],r'电池级碳酸锂产量\(实物吨\)'+NUM*4),'Plant throughput')
    sold = row(p['jr2',133],'销量'+NUM*3+'其中：自产'+NUM*3+'受托'+NUM*3+'产销率'+(NUM+'%')*3)
    self_sales = row(x[134],r'销量\(吨\)'+NUM*4+r'单价\(万元/吨\)'+NUM*4+r'金额\(万元\)'+NUM*4)
    so,price,revenue = self_sales[:4],self_sales[4:8],self_sales[8:]
    amp = r'-?\d+\.\d{2}%'
    def change(text,label):
        return row(text,label+(NUM+amp)*2+NUM)
    fee = change(x[147],r'加工数量\(吨\)')
    extra = change(x[148],r'数量\(吨\)')
    st = change(x[292],r'受托加工数量\(吨\)')
    a = p['jr2',217]
    earlier = row(a,r'服务费2022年2021年2020年销量\(吨\)'+NUM*3)
    require(fee[1:]==earlier[:2] and extra[1:]==row(a,r'盈余产品\(电池级碳酸锂\)2022年2021年销量\(吨\)'+NUM*2)
            and sold[3:6]==so[1:] and so[:3]==change(x[293],r'自产电池级碳酸锂数量\(吨\)') and
            st[1:]==sold[6:8],'Sales across tables')
    fee.append(earlier[-1])
    st.append(sold[8])
    close(st[3],fee[3])
    extra.append(st[3]-fee[3])  # residual only, separate surplus sales not shown in 2020
    def metal(text,n):
        z = row(text,'锂金属量期初库存'+NUM*n+'本期采购'+NUM*n+'本期领用'+NUM*n+'期末库存'+NUM*n)
        return [z[j:j+n] for j in range(0,len(z),n)]
    begin,buy,use,end = metal(x[314],4)
    require([a[1:] for a in (begin,buy,use,end)]==metal(p['jr1',172],3) and
            begin[:-1]==end[1:],'Raw lithium continuity')
    out = []
    for k,j in enumerate(range(3,-1,-1)):
        close(own[j]+toll[j],total[j],.015)
        close(total[j]/cap[j]*100,rate[j],.005)
        close(fee[j]+extra[j],st[j],.015)
        close(so[j]*price[j],revenue[j],.005*(price[j]+so[j]+1)+.000025)
        if j:
            close(so[j]+st[j],sold[j-1],.015)
            close(sold[j-1]/total[j]*100,sold[8+j],.005)
        residual = begin[j]+buy[j]-use[j]-end[j]
        close(residual,0.,.020001)
        out.append(dict(period=PERIODS[k],capacity=cap[j],output=total[j],own=own[j],toll=toll[j],
                        use_pct=rate[j],own_sales=so[j],price_wan=price[j],fee_qty=fee[j],
                        surplus_sales=extra[j],toll_sales=st[j],raw_start_li=begin[j],
                        raw_buy_li=buy[j],raw_use_li=use[j],raw_end_li=end[j],raw_diff_li=residual))
    return out


def gap(r):
    own = r['own']-r['own_sales']
    toll = r['toll']-r['toll_sales']
    total = r['output']-r['own_sales']-r['toll_sales']
    close(total,own+toll,.015)
    require(min(r['own'],r['toll'],r['toll_sales'])>0 and r['output']<=r['capacity'] and
            0<=r['surplus_sales']<=r['toll_sales'],'Breakdown')
    return dict(own=own,toll=toll,total=total,toll_weight=r['toll']/r['output'],
                surplus_in_toll_sales=r['surplus_sales']/r['toll_sales'],
                surplus_threshold=r['surplus_sales']-own,
                opposite=bool(own*total<0 and abs(own)>.010001 and abs(total)>.015001))


def bridge(a,b):
    require(min(a['output'],b['output'])>0 and b['output']>a['output'],'Rising output')
    du = b['own']-a['own']
    dt = b['toll']-a['toll']
    dq = b['output']-a['output']
    close(du+dt,dq,.03)
    return dict(delta=dq,own=du,toll=dt,toll_increment=dt/dq,
                own_growth=b['own']/a['own']-1,total_growth=dq/a['output'],
                price_growth=b['price_wan']/a['price_wan']-1,
                own_pp=100*(b['own']/b['capacity']-a['own']/a['capacity']),
                toll_pp=100*(b['toll']/b['capacity']-a['toll']/a['capacity']))


def surplus(feed,realized,promised,shown):
    """Metal tonnes here only. Rounding at .01 tonne and .01 percentage point."""
    require(feed>.005 and realized>promised+.01 and promised>=0,'Metal rates')
    low = (feed-.005)*(realized-promised-.01)/100
    high = (feed+.005)*(realized-promised+.01)/100
    return dict(rebuilt=feed*(realized-promised)/100,shown=shown,
                gap_min=max(0.,shown-.005-high,low-shown-.005))


def stocks(p,records):
    x = {i:t for (k,i),t in p.items() if k=='jr3'}
    # Jirui supplies a Li-metal amount column in its inventory write-down calculation.
    z = x[322].split('锂金属原材料(减值)')[1].split('钴金属原材料')[0]
    raw = row(z,'^'+NUM*6+'原材料-未减值部分'+NUM*5)
    work = row(z,'在产品-减值部分'+NUM*6+'在产品-未减值部分'+NUM*5)
    goods = row(z,'库存商品-减值部分'+NUM*2+'-'+NUM*3+'库存商品-未减值部分'+NUM*2+'-'+NUM*2)
    rest = row(z,r'在产品-受托加工\(含超额收益\)'+NUM*5+'-小计'+NUM*6)
    r,w,g,t = raw[0]+raw[6],work[0]+work[6],goods[0]+goods[5],rest[0]
    close(r+w+g+t,rest[5],.04)
    raw_end = records[-1]['raw_end_li']
    meta = dict(valuation_raw=r,ordinary_wip=w,goods=g,toll_wip=t,valuation_total=rest[5],
                raw_roll=raw_end,raw_unresolved_min=abs(r-raw_end)-.015,
                goods_fraction=g/rest[5],max_raw_balance_error=max(abs(a['raw_diff_li']) for a in records))
    formula = '受托加工锂金属量①'+NUM*3+'平均约定返还率②'+(NUM+'%')*3+'受托加工投入产出比③'+(NUM+'%')*3
    f = row(x[149],formula+r'测算盈余产品产出数量④=①\*\(③-②\)'+NUM*3)
    check = row(p['jr1',25],'受托加工锂金属量①'+NUM*2+'平均约定返还率②'+(NUM+'%')*2+'投入产出比③'+
                (NUM+'%')*2+r'盈余产品产出数量④=①\*\(③-②\)'+NUM*2)
    require([v for j,v in enumerate(f) if j%3]==check,
            'Surplus table versions')
    meta['yield_recalc'] = {period:surplus(f[j],f[6+j],f[3+j],f[9+j])
                            for j,period in enumerate(PERIODS[:0:-1])}
    require('提高至94.34%' in x[149] and f[6]==94.60,'2023H1 table vs text')
    meta['h1_text_pct'],meta['h1_table_pct'] = 94.34,f[6]
    return meta


def timing(iso,year,month):
    """Month of revenue recognition is known; day is not reported."""
    d = date.fromisoformat(iso)
    hi = monthrange(year,month)[1]
    span = [(date(year,month,i)-d).days for i in (1,hi)]
    require(span[0]>0,'Expected deferred recognition')
    return span


def orders(p):
    x = {i:t for (k,i),t in p.items() if k=='jr3'}
    contract = row(x[317],r'粗制钴料、电池级碳酸锂99.00%/'+NUM+'%2衢州华友资源再生科技有限公司氯化钴溶液、硫酸镍溶液、电池级碳酸锂97.00%97.00%'+NUM+'%')
    actual = row(x[318],'钴金属镍金属锂金属实际回收率'+(NUM+'%')*3)
    line = row(x[317],'2023年2月份'+
               '吉锐科技三元锂电池废料回收利用生产线全面建成投产当月达到设计产能的'+
               r'(\d+)%。2023年上半年处于调试和产能爬坡阶段2023年6月份达到设计产能(\d+)%')
    prefix = ['自产销售江苏贝特瑞纳米科技有限公司','受托加工衢州华友资源再生科技有限公司','受托加工惠州市恒创睿能环保科技有限公司']
    cuts = ['2022-12-242023年1月','2022-12-30/2022-12-312023年1月','2022-9-272023年5月']
    amounts = [row(x[318],label+NUM*3) for label in prefix]
    for (cost,expected,loss),stamp in zip(amounts,cuts,strict=True):
        close(cost-expected,loss,.015001)
        require(f'{cost:.2f}'+stamp in x[316],'Shipment/recognition')
    gross = row(x[318],'合计'+NUM*3+'对于自产销售')
    check = row(x[323],r'发出商品\(减值\)'+NUM*2+'--'+NUM*2)
    for j,v in enumerate(gross):
        close(v,sum(r[j] for r in amounts),.020001)
        close(v,check[j+1])
    service = row(x[318],'发出商品的成本为'+NUM+'万元以预期加工费收入计量的可变现净值为'+NUM+
                  '万元因此对该部分发出商品计提了'+NUM+'万元')
    for j,v in enumerate(service):
        close(v,amounts[1][j]+amounts[2][j],.015001)
    close(service[0]-service[1],service[2],.015001)
    delays = {}
    for key,kind in [('sale','自产销售电池级碳酸锂'),('toll','受托加工电池级碳酸锂、粗制钴料')]:
        found = re.findall(kind+r'\d+\.\d{2}(2022-\d+-\d+)(2023)年(\d+)月',x[316])
        require(len(found)==1,'2022 dated dispatch')
        day,year,month = found[0]
        delays[key] = timing(date(*map(int,day.split('-'))).isoformat(),int(year),int(month))
    require('2021-12-222022年10月' in x[316],'Prior deferred recognition')
    return dict(recognition_days=delays,design_pct=line,li_actual_pct=actual[2],required_pct=contract,
                short_pp=[x-actual[2] for x in contract],toll_cost=service[0],
                fee_expected=service[1],toll_loss=service[2],all_cost=gross[0],all_loss=gross[2],
                toll_cost_share=service[0]/gross[0],toll_loss_share=service[2]/gross[2],
                loss_per_fee=service[2]/service[1])


def finance(p,records,u):
    """The 2022 aggregate fee and surplus revenue lines match the carbonate-specific amounts.
    Reconciliation is to published precision only. H1 2023 is not product-pure.
    """
    a,b = p['jr4',110],p['jr4',111]
    require('赣州吉锐新能源科技股份有限公司财务报表附注' in a,'Financial notes')
    sale = row(a,'销售业务电池级碳酸锂'+NUM*4)+row(b,'销售业务电池级碳酸锂'+NUM*4)
    for r,sales in zip(reversed(records),sale[::2],strict=True):
        close(sales/10000,r['price_wan']*r['own_sales'],.005*(r['price_wan']+r['own_sales']+1)+.000025)
    stated = row(p['jr3',134],r'金额\(万元\)'+NUM*4)
    for x,y in zip(stated,sale[::2],strict=True):
        close(x,y/10000,.005001)
    inventory = row(p['jr4',80],'发出商品'+NUM*3+'合计')
    close(inventory[0]-inventory[1],inventory[2],.01)
    close(inventory[0]/10000,u['all_cost'],.005001)
    close(inventory[1]/10000,u['all_loss'],.005001)
    total = row(p['jr4',79],'库存商品'+NUM*3+'合计'+NUM*3)
    close(total[3]-total[4],total[5],.01)
    close(total[3]/10000,row(p['jr3',322],'合计/'+NUM+'///'+NUM)[0],.005001)
    z = row(a,'加工业务加工费收入'+NUM*4+'盈余产品收入'+NUM*4+'小计'+NUM*4)
    for j in range(4):
        close(z[j]+z[j+4],z[j+8],.01)
    def revenues(i):
        return row(p['jr3',i],r'营业收入\(万元\)'+NUM+r'-?\d+\.\d{2}%'+NUM+r'\d+\.\d{2}%'+NUM)
    svc,spare = revenues(147),revenues(148)
    prior = row(b,'加工业务加工费收入'+NUM*4+'盈余产品收入'+NUM*2)
    for vals,idx in [(svc,0),(spare,4)]:
        close(vals[1],z[idx+2]/10000,.005001)
        close(vals[2],prior[idx]/10000,.005001)
    fg,sg = (z[2]-z[3])/10000,(z[6]-z[7])/10000
    gross = row(p['jr3',293],r'受托加工毛利额\(万元\)'+(NUM+r'-?\d+\.\d{2}%')*2+NUM)
    close(fg+sg,gross[1],.005001)
    return dict(fee_gross_wan=fg,surplus_gross_wan=sg,total_gross_wan=fg+sg,
                surplus_gross_fraction=sg/(fg+sg),fee_other_h1=z[0]/10000-svc[0],
                surplus_other_h1=z[4]/10000-spare[0],shipped_loss_yuan=inventory[1])


def validate(v):
    check_hashes(v,FILES)
    require(v['periods']==PERIODS and v['n_pages']==sum(
        int(z.split('–')[-1])-int(z.split('–')[0])+1 for src in SRC.values() for z in src['pages']),
        'Coverage')
    g = v['gaps']
    for k in PERIODS:
        r = g[k]
        close(r['own']+r['toll'],r['total'],.015)
        require(0<r['toll_weight']<1 and 0<=r['surplus_in_toll_sales']<1 and
                r['opposite']==(r['own']*r['total']<0),'Mode comparison')
    b = v['expansion']
    close(b['own']+b['toll'],b['delta'],.03)
    close(b['toll']/b['delta'],b['toll_increment'])
    require(b['own_pp']<0<b['toll_pp'] and b['own_pp']+b['toll_pp']<0,'Capacity allocation')
    u = v['orders']
    require(u['recognition_days']['sale'][1]<u['recognition_days']['toll'][0],'Distinct recognition windows')
    require(len(u['required_pct'])==2 and all(v>0 for v in u['short_pp']),'Yield comparison')
    close(u['toll_cost']-u['fee_expected'],u['toll_loss'],.015001)
    close(u['toll_cost_share'],u['toll_cost']/u['all_cost'])
    close(u['toll_loss_share'],u['toll_loss']/u['all_loss'])
    close(u['loss_per_fee'],u['toll_loss']/u['fee_expected'])
    for promised,diff in zip(u['required_pct'],u['short_pp'],strict=True):
        close(diff,promised-u['li_actual_pct'])
    m = v['stock_li']
    close(m['valuation_raw']+m['ordinary_wip']+m['goods']+m['toll_wip'],m['valuation_total'],.04)
    require(m['yield_recalc']['2021']['gap_min']==m['yield_recalc']['2023H1']['gap_min']==0,
            'Unmatched additional surplus estimates')
    close(m['goods_fraction'],m['goods']/m['valuation_total'])
    close(m['raw_unresolved_min'],abs(m['valuation_raw']-m['raw_roll'])-.015)
    require(m['raw_unresolved_min']>0 and m['yield_recalc']['2022']['gap_min']>0 and
            m['max_raw_balance_error']<=.020001 and m['h1_table_pct']!=m['h1_text_pct'],'Discrepancies')
    f = v['finance']
    close(f['total_gross_wan'],f['surplus_gross_wan']+f['fee_gross_wan'])
    close(f['surplus_gross_fraction'],f['surplus_gross_wan']/f['total_gross_wan'])
    close(f['shipped_loss_yuan']/10000,u['all_loss'],.005001)
    require(min(f['fee_other_h1'],f['surplus_other_h1'])>.005,'All products differ in 2023H1')
    return v


def compute(folder):
    sig = fingerprints(FILES)
    p = pages(folder)
    quotes(p)
    records = annual(p)
    audit = dict(sha256_lf=sig,n_pages=len(p),periods=PERIODS,
                 gaps={r['period']:gap(r) for r in records},expansion=bridge(*records[1:3]),
                 stock_li=stocks(p,records),orders=orders(p))
    audit['finance'] = finance(p,records,audit['orders'])
    return validate(audit),records


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--fetch',type=Path)
    cli.add_argument('--folder',type=Path)
    cli.add_argument('--out',type=Path)
    cli.add_argument('--publish',action='store_true')
    opt = cli.parse_args()
    if opt.fetch:
        require(not (opt.folder or opt.out or opt.publish),'Download to a fresh folder separately')
        fetch(opt.fetch)
    elif opt.folder or opt.out:
        require(opt.folder and opt.out,'Source and output paths')
        report,table = compute(opt.folder)
        finish(private_directory(opt.out),report,{'periods.csv':table})
        if opt.publish:
            write_json(OUT,report)
        print(report)
    else:
        require(not opt.publish,'Source PDFs required')
        report = validate(read(OUT))
        print(report['n_pages'],report['expansion'],report['orders'])
