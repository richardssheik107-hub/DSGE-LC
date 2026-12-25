"""Build a private convenience workbook. Reference data are the hash-checked CSVs."""
import argparse
from datetime import date
from pathlib import Path

from . import emp216_join as j
from .record import read,require,rows

NAMES = {
    'B':'电池级碳酸锂｜Wind','C':'六氟磷酸锂｜新闻','D':'氢氧化锂 56.5%｜Wind',
    'E':'电池级碳酸锂均价｜安泰科','F':'磷酸铁锂｜新闻','G':'新疆碳酸锂 99%｜Wind',
    'H':'电池级碳酸锂最低｜安泰科','I':'工业级碳酸锂均价｜安泰科','J':'新疆单水氢氧化锂｜Wind',
    'K':'工业级碳酸锂最低｜安泰科','L':'赣锋锂业后复权｜元','M':'金属锂｜中国白银网',
    'N':'钴酸锂均价｜安泰科','O':'氢氧化锂最低｜安泰科','P':'电池级碳酸锂最高｜安泰科',
    'Q':'工业级碳酸锂最高｜安泰科','R':'氢氧化锂均价｜安泰科','S':'锰酸锂电解液｜新闻',
    'T':'钴酸锂最低｜安泰科','W':'微粉级氢氧化锂均价｜安泰科','X':'微粉级氢氧化锂最低｜安泰科'}
PAIRS = ['电池级减工业级｜安泰科','氢氧化锂减电池级碳酸锂｜Wind','新疆氢氧化锂减碳酸锂｜Wind',
         '电池级碳酸锂｜Wind 减安泰科','氢氧化锂微粉级减普通｜安泰科']


def num(v):
    return float(v) if v!='' else None


def build(src,join,file):
    from openpyxl import Workbook,load_workbook
    from openpyxl.styles import Font,Alignment,PatternFill
    from openpyxl.utils import get_column_letter as letter
    require(file.resolve().parent.is_relative_to(join.resolve()) and not file.exists()
            and file.suffix=='.xlsx' and not file.resolve().is_relative_to(j.ROOT),
            'New workbook only in the private join folder')
    data = j.bank.validate(read(j.bank.OUT))
    news = j.validate(read(j.OUT))
    def get(folder,cert,k):
        return rows(folder/k,cert['local_sha256'][k])
    matrix = get(src,data,'matrix.csv')
    combined = get(join,news,'calendar.csv')
    clocks = get(join,news,'clocks.csv')
    book = Workbook()
    sizes = {}
    def sheet(name,headers,records,widths,fmt=None):
        ws = book.active if not sizes else book.create_sheet()
        ws.title = name
        ws.sheet_view.showGridLines = False
        ws.freeze_panes = 'B2'
        ws.sheet_properties.pageSetUpPr.fitToPage = True
        ws.sheet_properties.tabColor = '24645D' if len(sizes)%2==0 else '254963'
        ws.append(headers)
        for r in records:
            require(len(r)==len(headers),'Worksheet shape')
            ws.append(r)
        for col,size in enumerate(widths,1):
            ws.column_dimensions[letter(col)].width = size
        ws.row_dimensions[1].height = 40
        header = PatternFill('solid',fgColor='173F58')
        faint = PatternFill('solid',fgColor='EFF5F4')
        align = Alignment(horizontal='center',vertical='center',wrap_text=True)
        title = Font(name='微软雅黑',size=10,color='FFFFFF',bold=True)
        for cell in ws[1]:
            cell.font,cell.fill,cell.alignment = title,header,align
        for row in ws.iter_rows(min_row=2):
            if row[0].row%2==0:
                for cell in row:
                    cell.fill = faint
            for cell in row:
                if cell.data_type=='n' and cell.value is not None:
                    cell.number_format = (fmt or {}).get(cell.column,'#,##0.00##')
                if cell.is_date:
                    cell.number_format = 'yyyy-mm-dd'
        ws.auto_filter.ref = ws.dimensions
        sizes[name] = (ws.max_row,ws.max_column)
        return ws
    intro = [
        ['来源','桌面 216 两份工作簿与原研究月历。两本共同报价一致，按较宽表的列字母定位。'],
        ['范围','原研究月历 2020-01 至 2026-06。补充价格 2005-01 起，各品种起止期不同。'],
        ['截至','2026-07-06。7 月 Wind 电池级只有 4 条，缺第十个交易日，不纳入完整月比较。'],
        ['单位','商品价格和价差为元/吨。赣锋后复权股价为元，单列在日度表。产量为吨。'],
        ['月均','按非空记录等权平均，日期并集含周末。空白表示没有该日报价，月内观察数另列。'],
        ['第十日','原现货和 Wind 各自与同日次月合约比较。升贴水为自然对数 ln(F/P)，没有乘 100。'],
        ['品级差','安泰科同一日两项价格相减后再按月平均。价格上下限不等于买卖价。'],
        ['使用','保留原表来源与版本。产品报价不能直接替代企业成本、实际订单、产能或可售库存。'],
        ['核对','日度表和列字典已去重。原簿 U、V 分别重复 S、T。其余列定义见指标字典。'],
        ['文件','同目录 calendar.csv 保留完整 235 列。clocks.csv 与 pairs.csv 可追溯到各日期。']]
    s = sheet('说明',['内容','处理方法'],intro,[18,96])
    for row in s.iter_rows(min_row=2):
        s.row_dimensions[row[0].row].height = 31
        row[1].alignment = Alignment(wrap_text=True,vertical='center')
    table = [r for r in combined if r['month']>='2020-01']
    x = ['inputs_lc_spot_cny_t','p216_lc_battery_wind_mean','p216_lc_battery_wind_count',
         'p216_lc_battery_atk_mean_mean','p216_lc_industrial_atk_mean_mean',
         'p216_battery_industrial_atk_difference','routes_sc_t','routes_mica_t','routes_salt_t',
         'routes_primary_t','market_spot','market_close','market_mysteel']
    sheet('联合月表',['月份','原现货月均','Wind 电池级月均','Wind 观测数','安泰科电池级月均',
          '安泰科工业级月均','安泰科同日品级差','锂辉石产量','云母产量','盐湖产量','原生合计',
          '第十日原现货','次月合约收盘','钢联厂库原值','备注'],
          ([r['month']]+[num(r[k]) for k in x]+['7 月不完整' if r['month']=='2026-07' else
           '原产量版本差' if r['vintage_gap']=='1' else ''] for r in table),[14]+[18]*14,{4:'0'})
    q = ['spot','p216_lc_battery_wind','p216_lc_battery_atk_mean','p216_lc_industrial_atk_mean',
         'close','settle','basis','p216_basis_close','basis_settle','p216_basis_settle']
    for name,keep in [('第十交易日',True),('各取价日',False)]:
        sheet(name,['月份','日期','顺位','合约','原现货','Wind 电池级','安泰科电池级','安泰科工业级',
            '收盘','结算','原升贴水｜收盘','Wind 升贴水｜收盘','原升贴水｜结算','Wind 升贴水｜结算'],
            ([r['month'],date.fromisoformat(r['day']),int(r['rank']),r['contract']]+[num(r[k]) for k in q]
             for r in clocks if not keep or r['rank']=='10'),[14,16,9,13]+[17]*10,
            {3:'0',**{i:'0.000000' for i in range(11,15)}})
    for f,name in [('mean','商品月均'),('count','月内观测数')]:
        sheet(name,['月份']+[NAMES[k] for k in j.PRODUCTS],
              ([r['month']]+[num(r['p216_'+key+'_'+f]) for key in j.PRODUCTS.values()] for r in combined),
              [14]+[21]*20,{i:'0' for i in range(2,22)} if f=='count' else {})
    cols = [k for k in j.PLAN['pairs']]
    sheet('同日报价差',['月份']+PAIRS+['配对日数 '+str(i) for i in range(1,6)],
          ([r['month']]+[num(r['p216_'+k+'_'+f]) for f in ('difference','days') for k in cols]
           for r in combined),[14]+[25]*5+[15]*5,{i:'0' for i in range(7,12)})
    sheet('去重日表',['日期']+list(NAMES.values()),
          ([date.fromisoformat(r['day'])]+[num(r[k]) for k in NAMES] for r in matrix),[16]+[21]*21)
    sheet('指标字典',['原列','源名称','来源标签','原单位','统一单位','首日','末日','报价数','月份数',
                     '少于10条的活跃月','字段'],
          ([k,j.bank.SERIES[k]['name'],j.bank.SERIES[k]['source'],j.bank.SERIES[k]['unit'],
            r['unit'],r['first'],r['last'],r['n'],r['months'],r['thin'],r['series']]
            for k,r in zip(NAMES,data['coverage'],strict=True)),[10,58,19,12,12,16,16,12,12,15,34],
          {8:'0',9:'0',10:'0'})
    with file.open('xb') as h:
        book.save(h)
    book.close()
    audit = load_workbook(file,read_only=True,data_only=True)
    try:
        require({w.title:(w.max_row,w.max_column) for w in audit}==sizes,'Workbook shape')
        daily = audit['去重日表'].iter_rows(min_row=2,values_only=True)
        for record,x in zip(matrix,daily,strict=True):
            require(x[0].date().isoformat()==record['day'],'Date')
            for k,y in zip(NAMES,x[1:],strict=True):
                v = num(record[k])
                require((v is None and y is None) or
                        (v is not None and y is not None and abs(v-y)<=1.e-8),'Daily export')
    finally:
        audit.close()
    print(sizes)


if __name__=='__main__':
    p = argparse.ArgumentParser()
    for k in ('src','join','file'):
        p.add_argument('--'+k,type=Path,required=True)
    build(**vars(p.parse_args()))
