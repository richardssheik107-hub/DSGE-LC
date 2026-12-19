"""One localized error chart and detailed workbook for the frozen D validation."""
import argparse
from pathlib import Path

import numpy as np
from openpyxl import Workbook,load_workbook
from . import supply_review as style, stress_tail_report as prior, turn_replay_report as trial
from .record import fingerprints, digest, private_directory, read, require, write_json

j = style.j
PDF = '03_连续冲击转向后的独立复核.pdf'
BOOK = '04_转向测试与分支覆盖.xlsx'
SOURCES = [prior.OUT,trial.OUT,Path(j.__file__).resolve(),Path(style.__file__).resolve(),Path(__file__).resolve()]
LABELS = {'stress':'同号及反向','known':'已知失效历史','iid':'随机抽取','switch':'同号后恢复随机'}


def figure(old,new,out):
    final = new['tails']
    original = old['trees']
    nr = new['summary']
    title = '新版本通过本轮有限检查' if new['passed'] else '新版本仍有超差，保留失败记录'
    f = j.page(1,'补充实验    /    42','连续冲击转向后，哪些误差得到了修正？',
               '连续 63 期同一方向，第 64 期反转。固定这段历史后，每档枚举最后四期的 4,096 种经济冲击组合。',
               '42    /    对数刻度。比较同一前史和同一容差。新增状态用于数值近似。条件树和重复路径不代表真实市场发生频率。',1)
    a = style.axis(f,'两套政策在同一条件树上的最大原始残差')
    a.set_yscale('log')
    for values,color,marker,tag in [(original,j.BLUE,'o','版本 C'),(final,j.TEAL,'s','版本 D')]:
        a.plot(range(7),[r['peak'] for r in values],color=color,marker=marker,lw=2.1,markersize=5,label=tag)
    a.axhline(1e-8,ls='--',lw=1.4,color=j.ORANGE,label='原容差')
    y = [q['peak'] for q in original+final]+[1e-8]
    a.set_ylim(min(y)/2,max(y)*3.5)
    a.set_xticks(range(7),['0','15.4','15.45','20','25','35','50'])
    a.set_xlabel('期初存量占基准月产量的百分比（分档）',labelpad=9,color=j.INK,fontsize=10)
    a.legend(loc='upper left',ncol=3,fontsize=9.,frameon=False)
    style.text(f,[('重算同一棵条件树',
                   f'原先有 {old["lost"]:,} 条路径超差。新增 7,168 个\n状态再求解后，超差 {new["lost"]:,} 条。'),
                  ('换用新种子，再查转向冲击',
                   f'560 条转向路径中有 {nr["switch"]["rejected"]} 条超差。\n224 条随机路径中有 {nr["iid"]["rejected"]} 条超差。'),
                  (title,'误差检验只判断计算能否满足方程。\n市场价量方向和库存来源仍需检验。')])
    with j.PdfPages(out,metadata={'Title':'转向后的政策复核','Author':'DSGE-LC'}) as pdf:
        j.save(pdf,f)


def workbook(old,new,out):
    w = Workbook()
    w.remove(w.active)
    def sheet(title,note,header,widths,rows,styles):
        j.sheet(w,title,note,header.split(),widths,rows,styles,1)
    grid = new['plan']['opening']
    sheet('起点与末段','每档 4,369 个衔接节点。固定事件 1013 的前 64 期后，每档 4,096 条经济尾路径。节点可由多条路径共享。',
          '期初量比 起点检查 三期和后继峰值 C超差路径 D超差路径 C末段峰值 D末段峰值 D库存差额最小值',
          [16,15,22,18,18,20,20,23],
          [(x,'通过' if t['passed'] else '超差',max(z['peak'] for z in t['layers']),
            a['lost'],b['lost'],a['peak'],b['peak'],b['E24'])
           for x,t,a,b in zip(grid,new['bridges'],old['trees'],new['tails'],strict=True)],
          {1:'0.00%',3:j.TINY,6:j.TINY,7:j.TINY,8:j.DEC})
    sheet('分组复核','h3 至 h68，共 66 次。已知失效包括三个冲击序列在全部起点上的比较。新抽取的样本可能共享前缀。',
          '期初量比 情景 路径数 检查时点 超差路径 超差时点 误差峰值 结算峰值 首次超差期',
          [15,21,14,16,15,15,19,19,17],
          [(grid[z['arm']],LABELS[z['mode']],z['paths'],z['n'],z['rejected'],z['failed'],
            z['peak'],z['settlement'],z['first']) for z in new['groups']],{1:'0.00%',7:j.TINY,8:j.TINY})
    sheet('同号期数','不同长度分别使用首轮随机抽样。对应五组共享各自前缀，不能据此识别实证冲击频率。',
          '固定期数 路径数 超差路径 超差时点 误差峰值 结算峰值 首次超差期',
          [18,17,18,18,23,23,18],
          [(t['length'],t['paths'],t['rejected'],t['failed'],t['peak'],t['settlement'],t['first'])
           for t in new['by_release']],{5:j.TINY,6:j.TINY})
    sheet('记录来源','权重文件只在本机保存，核对引用摘要时以 LF 换行计算哈希。',
          '版本 政策权重SHA256 复核摘要SHA256',[12,78,78],
          [('C',old['weights'],digest(prior.OUT,True)),('D',new['weights'],digest(trial.OUT,True))],{})
    w.save(out)
    copy = load_workbook(out,read_only=True,data_only=True)
    try:
        counts = [ws.max_row-3 for ws in copy]
        require(counts==[7,28,5,2] and all(q.data_type!='e' for ws in copy for row in ws for q in row),
                'Workbook readback')
        return counts
    finally:
        copy.close()


def run(out):
    old = prior.validate(read(prior.OUT))
    new = trial.validate(read(trial.OUT))
    require(new['original']==old['weights'],'Different C')
    root = private_directory(out)
    figure(old,new,root/PDF)
    counts = workbook(old,new,root/BOOK)
    write_json(root/'audit.json',dict(sha256_lf=fingerprints(SOURCES),sheets=counts,pages=1,
                                     files={k:digest(root/k) for k in (PDF,BOOK)}))


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,required=True)
    run(**vars(p.parse_args()))
