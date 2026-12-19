"""Numbered experiment review. Rebuild all pages from the frozen evidence, with PDF bookmarks."""
import argparse
from io import BytesIO
from pathlib import Path
from unittest.mock import patch

import numpy as np
from openpyxl import Workbook,load_workbook
from pypdf import PdfReader,PdfWriter

from . import calendar_quotes as pricing, calendar_review as season, turn_review as turning
from .record import fingerprints, digest, private_directory, read, require, write_json


old,j = season.style,season.j
pair,box = pricing.box.pair,pricing.box
PDF = '碳酸锂实验复核_价量与库存_20261220.pdf'
BOOK = '08_报价范围与新旧决策对照.xlsx'
SOURCES = list(dict.fromkeys([*old.SOURCES.values(),*season.FILES,*turning.SOURCES,pricing.OUT,box.OUT,
                              pair.OUT,Path(__file__).resolve()]))
LABELS = ['实验结论与目录','同月变化','分工艺开工','固定取价规则','同品级报价','生产约束',
          '留货起点','上月报价','集中去库存','原压力测试','修复后的验证','同路径对照']
N = len(LABELS)
QUANTITY = {'national':'全国量','first_rate':'首报环比','releases':'吨数版本'}
METHOD = {'raw':'原口径','within':'同月比较'}


def index(pdf):
    f = j.page(1,'2026.12.20    /    实验目录','碳酸锂的价格和产量为什么会同向变化？',
               '市场中的同向变化集中在开工率上。当前模型中，投入涨价带来的减产更强。修正求解误差后，这个差距仍在。',
               '实验记录 34 至 42c    /    市场样本截至 2025 年 9 月。模拟使用合成参数，库存按基准月产量折算。书签可直接跳转。',N)
    for i,(number,label,detail) in enumerate([
        ('02 – 04','市场价量与开工','固定取价规则，比较不同年份同一个月的变化。'),
        ('05 – 06','品级、时点与生产约束','对照现货、产量和设备条件能否同时成立。'),
        ('07 – 09','库存的来源与去向','从企业的留货决策往前追，核对上月产量与期货报价。'),
        ('10 – 12','求解误差与经济判断','重放已知失败历史，把新旧规则放到同一批路径上。')]):
        y = .631-i*.137
        j.note(f,.062,y,number,13,j.TEAL,True)
        j.note(f,.182,y,label,15,j.NAVY,True)
        j.note(f,.452,y,detail,12,j.INK)
    j.note(f,.062,.135,'当前结论    原容差下的数值验证已推进。真实市场的联合解释和历史参数估计仍待完成。',11.5,j.TEAL,True)
    j.save(pdf,f)


def price(pdf,ql):
    f = j.page(4,'报价规则    /    42c','整段沿用同一取价规则，价量方向仍为正',
               '允许各月产量在留存版本之间变化。两种品级和不同取价日按同一组权重组合，后段同月价量关系仍为正。',
               '42c    /    2022 年 11 月至 2025 年 9 月。图中使用固定分母，仅比较方向。固定算术组合给出保守下界。',N)
    a = old.axis(f,'同月变化的价量分数下界')
    rows = [r for r in ql['results'] if r['mode']=='within']
    for i,(key,color,label) in enumerate([('arithmetic_lower',j.TEAL,'固定权重'),('unrestricted',j.ORANGE,'逐月自由择日')]):
        x = np.arange(3)+(.17 if i else -.17)
        vals = [r[key] for r in rows]
        a.bar(x,vals,color=color,width=.30,label=label)
        for loc,y in zip(x,vals,strict=True):
            old.label(a,loc,y,f'{y:+.3f}',color)
    a.axhline(0,lw=1,color='#ADC0CA')
    a.set_xticks(range(3),[QUANTITY[r['volume']] for r in rows])
    a.set_ylim(-.16,.615)
    a.legend(loc='upper left',ncol=2,frameon=False,fontsize=10)
    old.text(f,[('固定取价','两种品级、不同月内位置共有 300 列。\n各月采用同一组权重，合计为一。'),
                ('每月自由选择','如果每月事后挑选不同日期，\n可以拼出负号。实际合同规则仍待核对。'),
                ('如何读这张图','每组共用固定分母，保留协方差方向。\n柱高不能直接解释为相关系数。')])
    j.save(pdf,f)


def decision(pdf,p,b):
    require(p['accepted'] and not sum(q['inventory'] for q in p['comparison']) and
            not sum(w['changes'] for q in p['comparison'] for w in q['windows'])
            and not sum(z['flips'] for z in b['simulation']),'Revisit matched claims')
    f = j.page(12,'相同冲击    /    42、42c','修正数值误差后，价量方向没有改变',
               '保持每一期冲击相同。7 档起点共 1,792 条路径，两种规则的持货选择在 123,648 个配对时点上完全一致。',
               '42、42c    /    B 和 D 各取相同的 256 组创新序列，每组应用于 7 个起点。图中只画零期初货组。第 2 页使用 B 的完整样本。',N)
    a = old.axis(f,'后段同月相关，模型取零期初货组的中位数')
    q = next(x for x in b['simulation'] if x['arm']==0 and x['cut']==34)
    vals = [q[k] for k in ('target','B','D')]
    cols = [j.TEAL,j.BLUE,j.BLUE]
    a.bar(range(3),vals,color=cols,width=.53)
    a.axhline(0,lw=1,color='#ADC0CA')
    for loc,(y,c) in enumerate(zip(vals,cols,strict=True)):
        old.label(a,loc,y,f'{y:+.3f}',c)
    a.set_xticks(range(3),['真实市场','原规则 B','修正规则 D'])
    a.set_ylim(-.585,.695)
    old.text(f,[('同一批历史的配对结果','6 个原窗口共 10,752 对价量相关，\n没有一对变号。'),
                ('移动分界点再做同月比较','13 个分界点共 23,296 对相关，\n新旧规则仍然没有一对变号。'),
                ('下一项实证工作','核对订单交付、开工与投料，区分\n可供出售的存货和已承诺交付的存货。')])
    j.save(pdf,f)


def workbook(out,ql,p,b):
    w = Workbook()
    w.remove(w.active)
    def add(title,note,header,widths,rows,fmt):
        j.sheet(w,title,note,header.split(),widths,rows,fmt,1)
    add('报价规则','各行的分数使用固定分母。算术组合列为保守下界，几何组合列为最小值。',
        '处理 产量范围 逐月自由择日 固定几何组合 算术修正项 固定算术组合',
        [19,19,20,21,20,21],[(METHOD[q['mode']],QUANTITY[q['volume']],q['unrestricted'],
          q['log_min'],q['correction'],q['arithmetic_lower']) for q in ql['results']],{i:j.DEC for i in range(3,7)})
    add('取值范围','低值和高值给出两个端点。端点不必同属一个实际版本。',
        '处理 价格范围 产量范围 低值 高值 待枚举维数',[18,26,20,15,15,19],
        [(METHOD[q['mode']],'品级月均区间' if q['price']=='monthly' else '月内全部报价',
          QUANTITY[q['volume']],q['low'],q['high'],q['binary']) for q in b['bounds']],{4:j.DEC,5:j.DEC})
    arms = season.cal.split.PLAN['arms']
    add('配对水平','各档 256 条路径，h0 至 h68。比较归一化单位下绝对差最大值和库存状态改变次数。',
        '期初量比 现货 期货 产量 库存 采购承诺 新开工 变更持货次数',[14,19,19,19,19,19,19,19],
        [(arms[q['arm']],*[q['levels'][k] for k in ['P','F','Q','I','C','J_choice']],q['inventory'])
          for q in p['comparison']],{1:'0.00%',**{i:j.TINY for i in range(2,8)}})
    add('原窗口','两端都是水平时点。每行比较 256 对价格和产量对数变化的相关系数。',
        '期初量比 起始 结束 B中位数 D中位数 最大差 变号数',[16,13,13,20,20,18,15],
        [(arms[q['arm']],z['lo'],z['hi'],z['B'],z['D'],z['peak'],z['changes']) for q in p['comparison']
          for z in q['windows']],{1:'0.00%',4:j.DEC,5:j.DEC,6:j.TINY})
    add('同月窗口','每行 256 对后段路径。D 达标数按对应后段的市场同月相关计算。',
        '期初量比 后段首月 市场 B中位数 D中位数 最大差 变号数 D最大 D正号数 D达标数',
        [15,16,15,15,15,17,13,16,13,13],
        [(arms[z['arm']],season.cal.DATES[z['cut']],z['target'],z['B'],z['D'],z['difference'],z['flips'],
          z['peak'],z['positive'],z['reached']) for z in b['simulation']],
        {1:'0.00%',3:j.DEC,4:j.DEC,5:j.DEC,6:j.TINY,8:j.DEC})
    add('来源','使用 LF 换行的版本签名。','文件 SHA256',[65,78],[(p.name,digest(p,True)) for p in SOURCES],{})
    w.save(out)
    test = load_workbook(out,read_only=True,data_only=True)
    try:
        totals = [sheet.max_row-3 for sheet in test]
        require(totals==[6,12,7,42,91,len(SOURCES)] and all(cell.data_type!='e' for sheet in test
                for row in sheet for cell in row),'Spreadsheet verification')
        return totals
    finally:
        test.close()


def run(out):
    root = private_directory(out)
    dt = old.load(old.KEYS)
    s = season.cal.validate(read(season.cal.OUT))
    r = season.routes.validate(read(season.routes.OUT))
    ql = pricing.validate(read(pricing.OUT))
    b = box.validate(read(box.OUT))
    p = pair.validate(read(pair.OUT))
    origin = turning.prior.validate(read(turning.prior.OUT))
    new = turning.trial.validate(read(turning.trial.OUT))
    require(new['passed'] and origin['weights']==new['original'] and new['weights']==p['D'],'Replayed policies')
    doc = PdfWriter()
    page = j.page
    numbers = iter(range(1,N+1))
    def numbered(i,section,title,lead,src,total):
        position = next(numbers)
        if 5<=position<=10:
            section = section.split('/')[-1].strip()+'    /    '+['38a、38c','38d','37、40b','40','39','41'][position-5]
        return page(position,section,title,lead,src,N)
    before,proof,after = BytesIO(),BytesIO(),BytesIO()
    with patch.object(j,'page',numbered):
        with j.PdfPages(before) as pdf:
            index(pdf)
            season.figure(pdf,s,r)
            price(pdf,ql)
            for create in (old.first,old.second,old.third,old.fourth,old.fifth,old.sixth):
                create(pdf,dt)
        turning.figure(origin,new,proof)
        with j.PdfPages(after) as pdf:
            decision(pdf,p,b)
    for group in (before,proof,after):
        group.seek(0)
        doc.append(PdfReader(group),import_outline=False)
    for n,label in enumerate(LABELS):
        doc.add_outline_item(label,n)
    doc.add_metadata({'/Title':'碳酸锂实验复核 · 价量与库存','/Author':'DSGE-LC'})
    doc.page_mode = '/UseOutlines'
    with (root/PDF).open('xb') as f:
        doc.write(f)
    doc.close()
    reader = PdfReader(root/PDF)
    require(len(reader.pages)==N and [k.title for k in reader.outline]==LABELS and
            all(f'{i:02d}/12' in ''.join(page.extract_text().split()) for i,page in enumerate(reader.pages,1)),
            'Bookmarks and page count')
    counts = {old.BOOK:old.book(dt,root/old.BOOK),
              turning.BOOK:turning.workbook(origin,new,root/turning.BOOK),
              season.BOOK:season.workbook(root/season.BOOK,s,r),
              BOOK:workbook(root/BOOK,ql,p,b)}
    write_json(root/'audit.json',dict(sha256_lf=fingerprints(SOURCES),sheets=counts,pages=N,
                                     files={k:digest(root/k) for k in (PDF,*counts)}))
    print(N,counts)


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--out',type=Path,required=True)
    run(**vars(cli.parse_args()))
