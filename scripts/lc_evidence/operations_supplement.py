"""Two-page supplement for the reviewed 44e–g calculations."""
import argparse
from io import BytesIO
from pathlib import Path

from . import operations_review as j
from .record import VERIFY, digest, read, require

PDF = '03_正库存与价量复核.pdf'
BOOK = '04_高阶政策复核.xlsx'
FILES = [VERIFY/f'lc_evidence_{k}_20261220.json' for k in
         ('operations_risk','operations_start','stock_shape','operations_share','operations_omit')]


def sheet(book,title,headers,rows):
    ws=book.create_sheet(title)
    ws.append(headers.split())
    for row in rows:
        ws.append(row)
    ws.freeze_panes='B2'
    ws.auto_filter.ref=ws.dimensions
    ws.sheet_view.showGridLines=False
    for i,col in enumerate(ws.columns,1):
        ws.column_dimensions[j.get_column_letter(i)].width=max(17,len(col[0].value)*2+4,
            max((len(c.value)+4 for c in col if isinstance(c.value,str)),default=0))
        for c in col:
            first=c.row==1
            c.font=j.Font(name='Microsoft YaHei',size=10,bold=first,color='FFFFFF' if first else j.INK[1:])
            c.fill=j.PatternFill('solid',fgColor=j.NAVY[1:] if first else ('FFFFFF' if c.row%2 else j.PALE[1:]))
            if isinstance(c.value,float):
                c.number_format='0.0000E+00' if abs(c.value)<.0001 else '0.000000'
            ws.row_dimensions[c.row].height=22


def run(out):
    r,a,s,v,o=map(read,FILES)
    g=a['groups']
    pos=[z for z in s['cases'] if z['level']>0]
    require(r['paths']['T7']['failed']==3 and r['paths']['R7']['failed']==0 and
            len(g)==5 and g[0]['first_low']>0 and g[0]['ratio']==0 and all(
            x['paths']['n']==414 and x['impact']['n']==16 and not x['impact']['failed']
            and not x['paths']['failed'] and max(x['path_corr'])<0 for x in g),'Risk evidence')
    require(len(pos)==20 and len(s['cases'])==len(v['cases'])==len(o['cases'])==36 and
            min(x['b_level'] for x in pos)>max(x['b_flow'] for x in pos),'Shape')
    pb,xb=BytesIO(),BytesIO()
    with j.PdfPages(pb) as pdf:
        f=j.page(1,'高阶复核    /    库存起点','企业会主动留货，价量变化仍然负相关',
            '10 号候选方案从零库存出发，在首期全部 16 种冲击组合下，企业都把当月产量的 2.43% 至 2.91% 留到下期。',
            '来源    44f  高阶政策与独立起点验证     /     价格和产量均取对数差分，各历史分别去均值后合并。')
        f.texts[-1].set_text('01   /   02')
        j.section(f,.051,.663,'末段 34 次月变化的同期相关系数')
        ax=j.axis(f,[.102,.236,.476,.354])
        ax.grid(axis='y',color=j.LINE)
        ax.axhline(0,color=j.NAVY)
        for i,z in enumerate(g):
            ax.scatter([i]*6,z['path_corr'],s=47,color=j.BLUE,label='单条历史' if not i else None)
        ax.plot(range(5),[z['pooled'] for z in g],color=j.OCHRE,marker='D',lw=2,label='六条合并')
        ax.set(xticks=range(5),xticklabels=[f"{z['ratio']:.0%}" for z in g],ylim=(-.62,.04),xlim=(-.45,4.45))
        ax.legend(loc='upper center',bbox_to_anchor=(.5,.91),ncol=2,frameon=False,fontsize=11)
        j.txt(f,.34,.153,'期初库存占确定性稳态库存的比例',12,j.GRAY,align='center')
        j.note(f,.65,'两种七阶表达，逐点代回原方程','同一批 552 个路径点中，T7 有 3 点超差。\nR7 全部通过，最大残差为 1.24 × $10^{-9}$。')
        j.note(f,.46,'冻结 R7 后再换一批冲击','六条独立历史各配五档起点，每条 69 个月。'+'\n'+'2,070 个路径点和 80 个首期组合全部通过。')
        j.note(f,.27,'更换起点没有扭转方向','五档合并相关均约为 −0.326。即使能留货，'+'\n'+'该方案仍未重现市场中的价量正相关。')
        pdf.savefig(f)
        j.plt.close(f)
        f=j.page(2,'一阶对照    /    库存口径','一个固定比例，无法同时匹配库存水平和月度波动',
            '回到 36 组一阶方案。16 组不持货，其余 20 组按库存水平匹配所需的折算比例，都高于按月度波动匹配所需的比例。',
            '来源    44e  库存水平与变化     /     44g  方差上界     /     调查覆盖 2023 年 8 月至 2025 年 9 月，共 26 个变化月。')
        f.texts[-1].set_text('02   /   02')
        j.section(f,.051,.663,'匹配模型所需计入的冶炼厂调查库存比例')
        ax=j.axis(f,[.132,.236,.463,.36])
        ax.grid(axis='x',color=j.LINE)
        for i,(key,col) in enumerate([('b_flow',j.OCHRE),('b_level',j.TEAL)]):
            y=sorted(100*z[key] for z in pos)
            ax.plot(y,[i]*20,color=col,marker='o',ms=5,lw=2)
            ax.text(y[0],i+.22,f'{min(y):.2f}% 至 {max(y):.2f}%',color=col,weight='bold')
        ax.set(yticks=[0,1],yticklabels=['月度波动','库存水平'],ylim=(-.45,1.65),xlim=(0,22),
               xticks=range(0,21,5),xticklabels=[f'{i}%' for i in range(0,21,5)])
        j.txt(f,.34,.153,'横线标出范围，折算比例相同的方案重叠显示',12,j.GRAY,align='center')
        j.note(f,.65,'两个指标怎样计算','水平取月末库存与当月产量之比的均值。'+'\n'+'波动取库存月变化除以上月产量的标准差。')
        j.note(f,.46,'折算比例不能当成企业可售份额','要判断哪些存货能由企业自主处置，仍需'+'\n'+'把委托加工、订单履约和货权逐批对应。')
        hi=max(x['results']['both_separate']['hi'] for x in v['cases'])
        j.note(f,.27,'价量方差平均占比的上限','两段共用冲击方差，遗漏成分与模型正交。\n'+f'保留一阶滞后时，三项分别调至多占 {hi:.2%}。')
        pdf.savefig(f)
        j.plt.close(f)
    b=j.Workbook()
    b.remove(b.active)
    sheet(b,'七阶与低阶对照','检查 政策 点数 失败数 最大残差 对应方程 最低库存 结算误差',
          [[label,k,z['n'],z['failed'],z['peak'],z['binding'],z['floor'],z['settlement']]
           for label,key in [('首期','impact'),('原历史','paths')] for k,z in r[key].items()])
    sheet(b,'独立历史','起点倍数 首期库存产量比低 首期库存产量比高 首期失败 路径点 路径失败 最大残差 合并相关 历史1 历史2 历史3 历史4 历史5 历史6',
          [[z['ratio'],*z['first_ratio'],z['impact']['failed'],z['paths']['n'],z['paths']['failed'],z['paths']['peak'],z['pooled'],*z['path_corr']] for z in g])
    sheet(b,'库存折算','一阶编号 库存水平 月度波动 价量相关 水平折算比例 波动折算比例',
          [[z.get('id','调查'),z['level'],z['flow'],z['pq'],z.get('b_level'),z.get('b_flow')] for z in [s['observed'],*s['cases']]])
    sheet(b,'方差上界','一阶编号 前段同比例 前段分别 后段同比例 后段分别 双窗同比例 双窗分别 双窗仅同期 单月剔除上界',
          [[z['id'],*[z['results'][stage+'_'+mode]['hi'] for stage in ('early','late','both') for mode in ('equal','separate')],
            u['same_month'],u['upper']] for z in v['cases'] for u in o['cases'] if z['id']==u['id']])
    sheet(b,'验收来源','文件 SHA256',[[p.name,digest(p)] for p in FILES])
    b.save(xb)
    require(len(j.PdfReader(pb).pages)==2 and j.load_workbook(xb)['方差上界'].max_row==37,'Read back')
    for name,stream in [(PDF,pb),(BOOK,xb)]:
        with (out/name).open('xb') as fd:
            fd.write(stream.getvalue())
        print(name,digest(out/name))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,required=True)
    run(p.parse_args().out)
