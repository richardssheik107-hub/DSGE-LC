"""Separate contracts, pricing clocks and actual settlement evidence for spodumene.

No synthetic mineral cost series. All page numbers are PDF ordinals. Only
high-level checks and local table hashes are distributed.
"""
import argparse
from datetime import date
from decimal import Decimal
from pathlib import Path
import re

from .record import (ROOT, VERIFY, check_hashes, digest, fingerprints, finish,
                     private_directory, read, require, write_json)

REF = ROOT/'references/lc_evidence_ore_terms_20261222.json'
OUT = VERIFY/'lc_evidence_ore_terms_20261222.json'
OLD = ROOT/'references/lc_evidence_site_panel_20261220.json'
FILES = [REF, OLD, Path(__file__).resolve()]
PLAN = dict(cutoff='2025-09', reference='formula inputs only',
            units='Dry metric tonnes at Liontown. Ten thousand CNY at Yongshan.',
            note='Do not infer vendor weights, firm cost, sales, extraction rates or '
                 'monthly exposure. No unreported reference month is filled.')
INVENTORY = {
    'rh23':{1:['江苏容汇通用锂业','申报稿'],
            120:['2021年下半年以来','前一个月或者前两个月','锂产品市场价格'],
            124:['Pilgangoora','2021年至2024年','12万吨','可同比例减少'],
            125:['价格重审','每年4月1日','巴西AMG','至少每6个月']},
    'th23':{1:['300390','2023-001','2023年4月13日'],
            5:['Q14','主要锂精矿供应商','计算公式','Q15','供货价格挂钩','电池级碳酸锂','电池级氢氧化锂']},
    'pil23':{1:['Pilbara Minerals','Annual Report 2023'],
             35:['PRAs','lithium chemicals','carbonate and lithium hydroxide','up to two months',
                 'including the month of shipment','final pricing adjustment']},
    'tq24':{1:['002466','2024-003','4月24日'],
            5:['格林布什','上一个月','Fastmarkets','亚洲金属网','锂精矿报价','折扣']},
    'lrs24':{1:['15 July 2024','definitive binding','up to 100,000'],
             3:['LRL (Aust)','Beijing Sinomine','Spodumene Concentrate','formula-based',
                'market prices for battery-grade lithium carbonate','31 December 2024']},
    'lrf24':{1:['Liontown Resources','September 2024'],
             8:['10,831 dmt','11,855 wmt','5.33%','27 September 2024','existing offtake customer',
                'Ford','on or after 1 July 2025','lithium carbonate rather than lithium hydroxide']},
    'ys3q':{1:['603399','2025年第三季度报告'],
            5:['6,650,006.25','-100.00','去年同期','期货套期保值'],
            10:['合并利润表','2025年1','9月'],
            11:['公允价值变动收益','6,650,006.25']},
    'sc25':{1:['四川省新能源动力','2025年年度报告','2026-014'],
            200:['外采购的部分锂精矿','碳酸锂期货合约价','广州期货交易所','公允价值']},
    'ys25':{1:['603399','2026-042','问询函'],
            3:['澳洲矿企','到港月月均价','提货后1-2个月','Fastmarkets'],
            10:['2025年7月开始','主要贸易商','部分锂辉石精矿','试点'],
            11:['点价权','自主行使','锁定成交价格'],
            12:['期货价格直接挂钩','合同约定的结算依据'],
            13:['控制权转移日','期货结算价','收盘有效价格','最终结算不含税金额','初始入库成本']},
    'sc26':{1:['000155','2026-060','第三季度报告'],
            5:['42,436,791.77','部分锂精矿','变动收益','上年同期无此事项']},
    'ys2':{1:['锦州永杉','意见落实函','2026年11月'],
           5:['厦门国贸','盘面成交价','加工费','水分','锂回收率','吨耗','氧化锂含量',
              '1个工作日','100%暂定货款','收盘价','合同签署后2-4个月'],
           6:['最晚点价日','收盘价','未点价数量','第一承运人'],
           8:['自2025年第四季度起开展','单位：万元','-17,868.90'],
           9:['点价当天','合约盘面成交价']},
}


def manifest():
    data = read(REF)['sources']
    require(set(data)==set(INVENTORY),'Coverage')
    old = next(x for x in read(OLD)['sources'].values() if x.get('file')=='RH2023.pdf')
    require(old['sha256']==data['rh23']['sha256'] and old['url']==data['rh23']['url'],'RH prior')
    for k,r in data.items():
        require(r['pages']==sorted(INVENTORY[k]) and r['local_file']==k+'.pdf'
                and len(r['sha256'])==64 and r['bytes']>0,'Metadata')
        require(r['url'].startswith(('https://static.cninfo.com.cn/finalpage/',
                                     'https://announcements.asx.com.au/asxpdf/',
                                     'https://reportdocs.static.sse.org.cn/UpFiles/')),'URL')
    return data


def extract(site,download=False):
    import pypdfium2 as pdf
    if download:
        import requests
        private_directory(site)
    pages = {}
    for k,r in manifest().items():
        f = site/r['local_file']
        if download:
            res = requests.get(r['url'],timeout=(15,120))
            res.raise_for_status()
            require(res.content.startswith(b'%PDF-'),'Missing public file '+k)
            with f.open('xb') as stream:
                stream.write(res.content)
        require(digest(f)==r['sha256'] and f.stat().st_size==r['bytes'],k)
        with pdf.PdfDocument(f) as book:
            for n,checks in INVENTORY[k].items():
                page = book[n-1]
                raw = page.get_textpage()
                flat = ''.join(raw.get_text_bounded().split())
                raw.close()
                page.close()
                for term in checks:
                    require(''.join(term.split()).lower() in flat.lower(),(k,n,term))
                pages[k,n] = flat
    return pages


def check_terms(p):
    contract = p['lrs24',3]
    row = re.search(r'SupplyTerm:(\d+)months,commencingbetween(\d+)Julyand(\d+)September(\d+)',contract)
    require(row,'Schedule')
    length,first,last,year = map(int,row.groups())
    limit = int(re.search(r'Quantity:([\d,]+)drymetrictonnes',contract).group(1).replace(',',''))
    require(f'upto{limit:,}' in p['lrs24',1] and 'Sinomine' not in p['lrf24',8],'Counterparty')
    signed = dict(start=[date(year,7,first).isoformat(),date(year,9,last).isoformat()],
                  duration_months=length,limit_dmt=limit,actual_by_customer=None)
    detail = p['ys2',8]
    headings = ['2026年三季度','2026年二季度','2026年一季度','2025年四季度']
    require(''.join(headings)+'采购货物规模' in detail,'Column order')

    def line(key):
        text = detail.split(key,1)[1]
        values = []
        for _ in headings:
            m = re.match(r'-?\d{1,3}(?:,\d{3})*\.\d\d',text)
            require(m,key)
            values.append(Decimal(m.group().replace(',','')))
            text = text[m.end():]
        return values
    size = line('采购货物规模')
    fair = line('公允价值变动收益（①）')
    net = line('（①-②）')
    total = Decimal(re.search(r'公允价值变动损益为(-[\d,]+\.\d\d)',detail).group(1).replace(',',''))
    require(total==sum(fair) and min(size)>0,'Aggregate fair value')
    require(all(abs(f-n-tax)<=Decimal('.01') for f,n,tax in
            zip(fair,net,map(Decimal,['0','36.83','870.67','-907.50']),strict=True)),'Tax rounding')
    require('36.83870.67-907.50' in detail,'Tax row')
    table = [dict(quarter=h,size=str(s),fair=str(f),net=str(n))
             for h,s,f,n in zip(headings,size,fair,net,strict=True)]
    return signed,table,dict(trial='2025-07',first_quarter='2025Q4',
                             reported_within_sample=None,first_amount=table[-1]['size'],
                             first_fair=table[-1]['fair'],four_quarter_fair=str(total))


def clock(p):
    """A range of admissible reference dates, not an assumed split or time series."""
    s = p['pil23',35].lower()
    require('twomonthperiodincludingthemonthofshipment' in s,'Final window')
    require('uptotwomonthspriortoashipment' in s,'Provisional')
    # If a contract uses two whole adjacent months including dispatch,
    # its interval can begin in the preceding or dispatch month.
    windows = [[j,j+1] for j in (-1,0) if j<=0<=j+1]
    return dict(period_months_if_contiguous=windows,identified_weights=None,
                commodity_cost_estimate=None)


def validate(v):
    check_hashes(v,FILES)
    require(v['plan']==PLAN and v['pdfs']==len(manifest())==11 and v['pages']==33,'Scope')
    require(v['contract']==dict(start=['2024-07-01','2024-09-30'],duration_months=10,
                                 limit_dmt=100000,actual_by_customer=None),'Offtake')
    require(v['pricing']==dict(period_months_if_contiguous=[[-1,0],[0,1]],identified_weights=None,
                                commodity_cost_estimate=None),'Reference period')
    y = v['trade']
    require(y==dict(trial='2025-07',first_quarter='2025Q4',reported_within_sample=None,
                    first_amount='52967.62',first_fair='-6049.99',four_quarter_fair='-17868.90'),
            'Pilot vs reported amount')
    require(y['trial']<=PLAN['cutoff']<'2025-10','Cutoff')
    return v


def run(site,out,download=False):
    private_directory(out)
    p = extract(site,download)
    signed,table,y = check_terms(p)
    v = dict(plan=PLAN,sha256_lf=fingerprints(FILES),pdfs=len(manifest()),pages=len(p),
             contract=signed,pricing=clock(p),trade=y)
    return finish(out,validate(v),{'quarter.csv':table,'pages.csv':[
        dict(key=k,page=n,checks=len(INVENTORY[k][n])) for k,n in p]})


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--site',type=Path,required=True)
    cli.add_argument('--out',type=Path,required=True)
    cli.add_argument('--download',action='store_true')
    cli.add_argument('--publish',action='store_true')
    args = cli.parse_args()
    result = run(args.site,args.out,args.download)
    if args.publish:
        write_json(OUT,result)
