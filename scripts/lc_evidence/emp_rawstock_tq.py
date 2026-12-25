"""Section 334 supplement. Compare stated purchases, actual port declarations and stocks."""
import argparse
from decimal import Decimal as D
from pathlib import Path
import re

from . import production_followup as reader
from .record import (ROOT, VERIFY, check_hashes, digest, finish, fingerprints, private_directory,
                     read, require, write_json)

REG = ROOT/'references/lc_evidence_emp_rawstock_tq_20261225.json'
PLAN = REG.with_name('lc_evidence_emp_rawstock_plan_20261225.json')
OUT = VERIFY/REG.name
FILES = [REG, PLAN, Path(reader.__file__).resolve(), Path(__file__).resolve()]
PERIODS = ['2007','2008','2009','2010H1']
H = D('0.005')


def archive(src):
    docs = {}
    for key, info in read(REG)['source'].items():
        f, receipt = src/info['file'], src/(key+'.json')
        require(digest(f)==info['sha256'] and f.stat().st_size==info['size'] and
                digest(receipt)==info['receipt_sha256'] and info['valid'] and
                all(info[k]==v for k,v in read(receipt).items()),'Archive '+key)
        pages = reader.pages(f)
        nums = [int(i) for label in info['pages'] for i in label.split(',')]
        docs[key] = {i:pages[i-1] for i in nums}
    return docs


def values(line, count):
    result = [D(x.replace(',','')) for x in re.findall(r'[\d,]+\.\d{2}(?!\d)',line)]
    require(len(result)==count and min(result)>0,'Quantity row or table changed')
    return result


def implied(amount, price):
    """Only when the reported value and cost per tonne have common coverage."""
    require(price>H and amount>H,'Unknown unit')
    return ((amount-H)*10000/(price+H),(amount+H)*10000/(price-H))


def intersects(y, limits):
    lo,hi = limits
    return lo<=y+H and y-H<=hi


def inspect(docs):
    a = docs['tq10']
    b = {i:''.join(page.split()) for i,page in a.items()}
    newer = ''.join(docs['tq17'][168].split())
    require('采购入库时间的跨期' in newer and '存货金额' in newer and '锂辉石' not in newer,
            'Excluded later report')
    require('采购入库时间的跨期' in b[238] and '安全存货储备量' in b[238] and
            '海关数据未标明其品种规格' in b[54] and '实际入账的采购单价' in b[267],
            'Posting, customs and valuation notes')
    port = values(b[53].split('按照实际到港报关数量统计，本公司2007-2009年采购数量分别为')[1].split('；')[0],3)
    customs = [values(line,3) for line in a[54].splitlines() if re.match(r'^\s*本公司\s+[\d,]+\.',line)]
    require(port==[r[0] for r in customs],'Port quantities')
    for q,usd,unit in customs:
        require((q-H)*(unit-H)<=usd+H and (q+H)*(unit+H)>=usd-H,'Customs USD units')
    resold,net = values(b[54].split('天齐实业和天齐矿业的锂辉石')[1].split('吨。')[0],2)
    require(abs(port[0]-resold-net)<=3*H,'Related-party adjustment')
    require('本公司2007、2008年合计销售锂辉石' in b[151] and '低品位锂辉石' in b[151],
            'Separate multi-year low-grade sales, not subtracted')
    pair = [values(b[i].split('2008年、2009年分别采购锂辉石')[1].split('吨。')[0],2) for i in (5,25)]
    require(pair[0]==pair[1],'Procurement repeated')
    purchases = [None,*pair[0],None]
    amount = values(b[23].split('公司锂辉石采购金额分别为')[1].split('，占原材料')[0],4)
    unit125 = next(line for line in a[125].splitlines() if line.strip().startswith('锂辉石'))
    unit267 = next(line for line in a[267].splitlines() if line.strip().startswith('锂辉石采购单价'))
    unit = values(unit267,7)[:4]
    require(values(unit125,7)[::2]==unit,'Book prices')
    unit.reverse()
    stock = values(next(line for line in a[237].splitlines() if line.strip().startswith('锂辉石')),8)
    require(b[237].count('（吨）（万元）')==4,'Physical and monetary columns')
    stock_t,stock_value = stock[::2][::-1],stock[1::2][::-1]
    table = []
    for i,t in enumerate(PERIODS):
        bounds = implied(amount[i],unit[i])
        if purchases[i] is not None:
            require(intersects(purchases[i],bounds),'Operating procurement vs value and unit cost')
        table.append(dict(period=t,closing_t=stock_t[i],closing_10k_cny=stock_value[i],
                          port_t=port[i] if i<3 else None,
                          port_less_specified_resale_t=net if i==0 else None,
                          operating_procurement_t=purchases[i],purchase_10k_cny=amount[i],
                          book_cny_per_t=unit[i],implied_lo=bounds[0],implied_hi=bounds[1],
                          port_overlap=intersects(port[i],bounds) if i<3 else None,
                          resale_adjusted_overlap=intersects(net,bounds) if i==0 else None))
    def direction(series):
        x,y = series[1:3]
        return 1 if y-x>2*H else -1 if x-y>2*H else 0
    changes = {k:direction(series) for k,series in [('port',port),('procurement',purchases),
                                                    ('closing',stock_t)]}
    return table,dict(sha256_lf=fingerprints(FILES),issuer='Tianqi',ore='spodumene',
                      end_stocks=PERIODS,port_and_stock=PERIODS[:3],three_direct_fields=PERIODS[1:3],
                      customs_cross_checks=len(customs),procurement_cross_checks=len(pair[0]),
                      book_and_port_overlap=sum(r['port_overlap'] for r in table[:3]),
                      first_resale_adjustment_reconciles=table[0]['resale_adjusted_overlap'],
                      change_2009_vs_2008=changes,matched_monthly_plant_receipts=0,
                      scope='Historical issuer; unobserved grade, transfers, timing and factory scope')


def validate(report):
    check_hashes(report,FILES)
    require(report['end_stocks']==PERIODS and report['port_and_stock']==PERIODS[:3] and
            report['three_direct_fields']==PERIODS[1:3] and report['matched_monthly_plant_receipts']==0,
            'Annual/half year scopes')
    require(report['customs_cross_checks']==3 and report['procurement_cross_checks']==2 and
            report['book_and_port_overlap']==1 and not report['first_resale_adjustment_reconciles'],
            'Reporting boundaries')
    require(report['change_2009_vs_2008']==dict(port=-1,procurement=1,closing=-1),'Reported direction')
    require(set(report['local_sha256'])=={'tianqi.csv'},'No additional fields')
    return report


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--src',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--publish',action='store_true')
    args = p.parse_args()
    records, info = inspect(archive(args.src))
    v = validate(finish(private_directory(args.out),info,{'tianqi.csv':records}))
    if args.publish:
        write_json(OUT,v)
    elif OUT.exists():
        require(v==read(OUT),'Private reproduction differs')
    print(v['change_2009_vs_2008'])
