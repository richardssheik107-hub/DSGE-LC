"""Figures and machine-readable audit tables for the calendar experiments."""
import argparse
from pathlib import Path

import numpy as np
from openpyxl import Workbook,load_workbook

from . import calendar_routes as routes, supply_review as style
from .record import fingerprints, digest, private_directory, read, require, write_json


cal,j = routes.cal,style.j
PDF = '05_同月价量与分工艺开工.pdf'
BOOK = '06_同月对照与开工分项.xlsx'
FILES = [cal.OUT,routes.OUT,Path(j.__file__).resolve(),Path(style.__file__).resolve(),Path(__file__).resolve()]
KIND = dict(intercept='原始',month='扣月份',month_year='扣月份和年份')
MODE = dict(monthly='月产量',daily='日均产量')
LEG = dict(early='前段',late='后段')


def figure(pdf,s,r):
    x = list(cal.CUTS)
    late = [v for v in s['monthly']['rows'] if v['window']=='late']
    z = [q for q in s['results'] if q['arm']==0]
    require(all(q['reached']==0 for q in s['results']) and
            round(late[6]['residual'],3)==.509 and round(z[6]['second'],3)==-.404,'Calendar figures')
    f = j.page(1,'同月对照    /    42b','同样的月份里，市场价量仍然同向',
               '把每年同一个月的涨跌放在一起比较。后段价格和产量的相关从 +0.412 升至 +0.509，模型中的典型路径仍为负。',
               '42b    /    现货月均价经 CPI 平减，产量为全国月产量。各窗口单独计算月度对数变化，分界点附近的窗口高度重叠。',2)
    a = style.axis(f,'后段从不同月份开始，固定结束于 2025 年 9 月')
    for vals,color,label,mark in [([v['residual'] for v in late],j.TEAL,'市场同月','o'),
                                  ([v['raw'] for v in late],j.BLUE,'市场原值','s'),
                                  ([v['second'] for v in z],j.ORANGE,'模型同月','^')]:
        a.plot(x,vals,color=color,marker=mark,label=label,lw=2.,markersize=4)
    a.set_xticks(x[::3],[cal.DATES[i].replace('-','.') for i in x[::3]])
    a.set_ylim(-.58,.82)
    a.axhline(0,color='#97AFBF',lw=.95)
    a.axvline(34,color='#91AABB',lw=1,ls='--')
    a.tick_params(axis='x',labelsize=9)
    a.legend(loc='upper left',ncol=3,fontsize=9,frameon=False,columnspacing=1.1,handlelength=1.5)
    style.text(f,[('如何比较同月','分别减去历年同月的平均变化，再看\n两者偏离各自均值时是否同向。'),
                  ('原分界点在 2022 年 11 月','市场为 +0.509。模型零期初货组的\n3,072 条路径中位数为 −0.404。'),
                  ('前段的负号不稳','同月比较后，前段由 −0.071 变为\n+0.140。每个月份仅有两三次记录。')])
    j.save(pdf,f)
    t = next(v for v in r['rows'] if v['mode']=='monthly' and v['design']=='month_year' and not v['omit'])
    require(round(t['all'],3)==.573 and round(t['sum_use'],3)==.459,'Opening contributions')
    f = j.page(2,'工艺分项    /    42b','同向变化主要集中在开工率上',
               '工艺数据覆盖 2023 年 1 月至 2025 年 9 月。扣除月份和年份的平均差异，价量相关为 +0.573，三条工艺的开工项合计 +0.459。',
               '42b    /    32 次变化，扣除月份和年份后剩余自由度为 18。各项用相同分母，可加回总相关。开工和产量存在统计联系。',2)
    a = style.axis(f,'对价量相关系数的加总贡献')
    vals = [t[k] for k in ('mica_use','sc_use','salt_use','sum_base','recycle','unallocated')]
    labs = ['锂云母开工','锂辉石开工','盐湖开工','隐含基数','回收','差额']
    cols = [j.TEAL]*3+[j.ORANGE,j.BLUE,j.BLUE]
    a.barh(range(6),vals,color=cols,height=.52)
    a.axvline(0,lw=.85,color='#9CB6C6')
    a.set_yticks(range(6),labs)
    a.set_xlim(-.115,.35)
    a.invert_yaxis()
    a.set_axisbelow(True)
    a.tick_params(axis='y',labelsize=10)
    for i,(v,col) in enumerate(zip(vals,cols,strict=True)):
        a.text(v+(.01 if v>=0 else -.01),i,f'{v:+.3f}',ha='left' if v>=0 else 'right',
               va='center',color=col,fontsize=10.5,weight='bold')
    style.text(f,[('三条工艺的开工项都为正','锂云母和锂辉石合计约 +0.397，\n盐湖约 +0.062。'),
                  ('考虑开工率的取整误差','各月开工率上下浮动半个百分点，\n开工项合计介于 +0.360 和 +0.559。'),
                  ('下一步核对生产决策','用订单、投料、检修与复产记录，\n区分需求拉动和成本变化。')])
    j.save(pdf,f)


def workbook(out,s,r):
    wb = Workbook()
    wb.remove(wb.active)
    def sheet(title,note,head,widths,rows,dec):
        j.sheet(wb,title,note,head.split(),widths,rows,{i:j.DEC for i in dec},1)
    sheet('分段','以第二段首个水平月标记分界点。组内与组间两项可加回原相关，同月相关用残差标准差单独标准化。',
          '数量口径 第二段首月 样本 变化数 原相关 同月相关 组内项 组间项 价格组内方差比 产量组内方差比',
          [17,18,14,13,15,15,16,16,21,21],
          [(MODE[m],cal.DATES[q['cut']],LEG[q['window']],q['n'],q['raw'],q['residual'],q['inside'],
            q['across'],q['p_share'],q['q_share']) for m in MODE for q in s[m]['rows']],range(5,11))
    sheet('逐月留出','原分界点下，每次移走同一月份结束的所有变化，保留其他变化。日期缺口两侧不重接。',
          '数量口径 样本 留出月份 变化数 原相关 同月相关',[18,17,19,16,22,22],
          [(MODE[m],LEG[q['window']],q['omit'],q['n'],q['raw'],q['residual']) for m in MODE
           for q in s[m]['omitted']],[5,6])
    sheet('模拟对照','每行 3,072 条 B 路径。各起点用相同冲击，后段达标按同一分界点的市场同月相关计算。',
          '期初量比 第二段首月 前原中位 后原中位 前同月中位 后同月中位 后同月最大 后段正号数 后段达标数',
          [15,17,17,17,17,17,17,16,16],
          [(cal.split.PLAN['arms'][q['arm']],cal.DATES[q['cut']],q['early'],q['late'],q['first'],q['second'],
            q['largest'],q['positive'],q['reached']) for q in s['results']],[1,3,4,5,6,7])
    sheet('工艺核算','留出月份为 0 表示原窗口。下界和上界只对三条工艺开工合计，取整区间为上下半个百分点。',
          '数量口径 处理 留出月份 变化数 自由度 总相关 锂云母开工 锂辉石开工 盐湖开工 开工合计 下界 上界 隐含基数 回收 差额',
          [16,19,13,12,12,13,15,15,13,14,13,13,13,13,13],
          [(MODE[q['mode']],KIND[q['design']],q['omit'],q['n'],q['df'],q['all'],q['mica_use'],q['sc_use'],
            q['salt_use'],q['sum_use'],q['low'],q['high'],q['sum_base'],q['recycle'],q['unallocated'])
           for q in r['rows']],range(6,16))
    sheet('核验','哈希按 LF 换行计算，供原始实验版本核对。','文件 SHA256',[56,80],
          [(k.name,digest(k,True)) for k in FILES],[])
    wb.save(out)
    copy = load_workbook(out,read_only=True,data_only=True)
    try:
        counts = [sheet.max_row-3 for sheet in copy]
        require(counts==[52,48,91,78,len(FILES)] and all(cell.data_type!='e' for ws in copy
                for row in ws for cell in row),'Workbook readback')
        return counts
    finally:
        copy.close()


def run(out):
    s = cal.validate(read(cal.OUT))
    r = routes.validate(read(routes.OUT))
    root = private_directory(out)
    with j.PdfPages(root/PDF,metadata={'Title':'同月价量与开工','Author':'DSGE-LC'}) as pdf:
        figure(pdf,s,r)
    counts = workbook(root/BOOK,s,r)
    write_json(root/'audit.json',dict(sha256_lf=fingerprints(FILES),sheets=counts,pages=2,
                                     files={k:digest(root/k) for k in (PDF,BOOK)}))


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,required=True)
    run(**vars(p.parse_args()))
