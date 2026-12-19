"""Private tables and mechanism diagrams from the frozen, verified factorial sample."""
import argparse
from pathlib import Path

import numpy as np
from openpyxl import Workbook,load_workbook

from . import region_comparison as verify, joint_summary as panel
from .dispatch_figures import plt,PdfPages,note,NAVY,TEAL,ORANGE,INK,BLUE
from .record import (digest,require,private_directory,read,rows,write_json,fingerprints)

e=verify.e
FILES=[e.OUT,e.HOUT,verify.OUT,Path(panel.__file__),Path(__file__)]
PDF='03_冲击传导与起点差异.pdf'
BOOK='04_配对响应与模拟误差.xlsx'
NAMES=dict(zip(e.LABELS,['需求权重','经营投入','建设投入','抵押要求']))
VAR=dict(zip(e.FIELDS,['现货价','期货价','产量','库存','新承诺','有效产能','需求权重','单位经营投入',
     '灵活耗用','上期承诺','下期现货均值','下期现货方差','基差','风险溢价','溢价协方差形式',
     '库存方期货头寸','下游期货头寸','金融方期货头寸','库存方消费相对锚的偏离','金融方消费相对锚的偏离',
     '新开工','建设投入系数','抵押要求','债券价格','库存方预期贴现','金融方预期贴现',
     '最终产出','库存方债券','金融方债券'],strict=True))
ORIGIN={'anchor':'锚点','state0':'低需求、低成本','state1':'低需求、高成本',
        'state2':'高需求、低成本','state3':'高需求、高成本'}
HISTORY={'prior_demand':'先前需求不同','prior_cost':'先前成本不同','prior_interaction':'历史交互'}


def setup(i,title,desc,source):
    return panel.page(i,'合成机制实验    /    冻结政策 B',title,desc,source,total=4)


def curve(ax,series,label,color,scale=1.e4,style='-',bands=True):
    x=np.arange(len(series))
    y=np.array([float(t['response']) for t in series])*scale
    se=np.array([float(t['se']) for t in series])*scale
    ax.axhline(0,color='#A9B9C5',lw=.7)
    ax.plot(x,y,label=label,color=color,lw=2.1,ls=style)
    if bands:
        ax.fill_between(x,y-1.96*se,y+1.96*se,color=color,alpha=.17,lw=0)
    ax.set_xlim(0,x[-1])
    ax.set_xticks([t for t in [0,3,6,12,18,24,36,48,60,68] if t<=x[-1]])
    ax.margins(y=.18)


def series(data,s,k,length=25,origin='anchor'):
    return [data[origin,s,k,t] for t in range(length)]


def legend(a):
    a.legend(loc='best',frameon=False,fontsize=10)


def save_report(data,path):
    x=verify.keyed(data['a']['response'])
    d,m,j,k=e.LABELS
    info=data['summary']
    def joint(name):
        return next(r for r in info['examples'] if r['variable']==name and r['h']==0)
    def show(v):
        return f'{1.e4*v:+.2f}'
    with PdfPages(path,metadata={'Title':'四种创新如何影响碳酸锂期现价格','Author':'DSGE-LC'}) as pdf:
        f=setup(1,'为什么同样是涨价，产量却向两个方向变化？',
            '给定相同的冲击前状态，分别观察需求权重和单位经营投入发生正向创新后的决策。第 0 月为首次决策。',
            '全部为模型水平差，图中乘 10,000，横轴为月。曲线周围为正负 1.96 倍模拟标准误，部分窄于线宽。')
        for i,var in enumerate(['P','Q']):
            a=panel.frame(f,[.095+.454*i,.384,.376,.285],VAR[var]+'响应')
            curve(a,series(x,d,var),'需求权重上升',TEAL)
            curve(a,series(x,m,var),'单位经营投入增加',ORANGE,1.e4)
            legend(a)
        for i,var in enumerate(['P','Q']):
            v=joint(var)
            xx=.096+.454*i
            note(f,xx,.266,'冲击当月    '+VAR[var],13,NAVY,True)
            note(f,xx,.204,'需求   '+show(v['demand'])+'      经营成本   '+show(v['cost']),12,INK)
            note(f,xx,.146,'两者同时发生   '+show(v['both']),12,TEAL,True)
        panel.save(pdf,f)
        f=setup(2,'开工当月就调整，有效产能到第 3 月才改变',
            '建设投入变贵后，企业先改变新开工。已有项目仍按原计划投用，到新增项目进入爬坡队列时，有效产能才随之改变。',
            '纵轴为模型水平差乘 1,000。合成建设期为 3 个月，投用后前两期的产能权重为 0.45 和 0.80，每月折耗 3%。')
        for i,var in enumerate(['J_choice','K_e','P','Q']):
            a=panel.frame(f,[.104+.445*(i%2),.47-.324*(i//2),.367,.2],VAR[var])
            curve(a,series(x,j,var),VAR[var],TEAL if i<2 else ORANGE,1.e3)
            a.axvline(3,color=INK,ls=':',lw=1)
        panel.save(pdf,f)
        f=setup(3,'期货报价如何跟随现货调整',
            '本图用期货价减现货价表示基差。下期现货的条件均值减期货价是风险溢价，两个量需要分开核对。',
            '锚点下 2,048 组共同未来。风险溢价变化量很小，仅作数值复核。两组曲线各自使用同一政策及全部 16 个下一期分支。')
        for i,s in enumerate([d,m]):
            a=panel.frame(f,[.10+.45*i,.409,.37,.25],NAMES[s]+'创新    /    水平差 × 10,000')
            for v,col,ls in [('P',TEAL,'-'),('F',BLUE,'--')]:
                curve(a,series(x,s,v,19),VAR[v],col,1.e4,ls)
            legend(a)
            r=next(t for t in info['premium'] if t['shock']==s)
            spread=float(x['anchor',s,'basis',0]['response'])
            left=.098+.45*i
            note(f,left,.293,f'第 0 月基差响应    {spread:+.3e}',12,NAVY,True)
            note(f,left,.226,f"第 0 月风险溢价响应    {r['initial']:+.3e}",11,INK)
            note(f,left,.161,f"两种溢价公式的全期最大差    {r['max_gap']:.2e}",11,INK)
        panel.save(pdf,f)
        f=setup(4,'同一个冲击放到四种历史背景下',
            '先让需求与成本连续六个月分别取高或低的创新，再用 160 组相同的后续创新比较响应。建设与抵押的前期方向固定。',
            '比较同一批未来下的模型量，纵轴为第 0 月响应乘 10,000。起点为给定冲击历史，不能当成实际市场的四个阶段。')
        y=verify.keyed(data['b']['response'])
        for i,s in enumerate([d,m]):
            a=panel.frame(f,[.107+.45*i,.378,.365,.267],NAMES[s]+'创新    /    产量响应')
            pts=[float(y[name,s,'Q',0]['response'])*1.e4 for name in ORIGIN]
            a.scatter(range(5),pts,s=49,c=[INK,TEAL,TEAL,ORANGE,ORANGE],zorder=4)
            a.set_xticks(range(5),['锚点','低 / 低','低 / 高','高 / 低','高 / 高'])
            a.set_xlim(-.55,4.55)
            a.ticklabel_format(axis='y',style='plain',useOffset=False)
            a.margins(y=.25)
            span=max(pts[1:])-min(pts[1:])
            note(f,.098+.45*i,.276,f'四类历史的产量响应极差    {span:.4f}',12,NAVY,True)
        note(f,.098,.197,'横轴顺序为需求 / 成本。低表示前六个月创新均为负，高表示前六个月创新均为正。',11,INK)
        note(f,.098,.145,'库存全程为零，抵押约束始终留有余量。此处没有验证库存积极调节或抵押约束绑定时的情形。',11,INK)
        panel.save(pdf,f)


def book(data,out):
    result=Workbook()
    result.remove(result.active)
    fmt={k:panel.TINY for k in range(6,13)}
    for label,rows in [('锚点响应',data['a']['response']),('历史起点',data['b']['response'])]:
        def values():
            for r in rows:
                yield [ORIGIN[r['origin']],NAMES[r['shock']],VAR[r['variable']],int(r['h']),int(r['n'])]+[
                    float(r[k]) for k in ('base','plus','minus','response','se','lo_mc','hi_mc')]
        panel.sheet(result,label,'以模型原始单位计。响应等于创新为正时的条件均值减给定起点的未条件化均值。上下界只反映共同未来的数值积分误差。',['起点','正向创新','变量','月','组数','基准','取正','取负','响应','模拟标准误','误差带下限','误差带上限'],[24,16,27,10,10]+[19]*7,values(),fmt,3)
    panel.sheet(result,'对照差异','前六期状态不同，同一冲击响应相减。需求或成本差异对另一种历史等权平均。对照使用同一组 160 套未来。',['历史条件','本期创新','变量','月','组数','响应差','模拟标准误'],[25,17,27,11,12,25,25],
        [[HISTORY[r['comparison']],NAMES[r['shock']],VAR[r['variable']],int(r['h']),int(r['n']),float(r['value']),float(r['se'])]
         for r in data['b']['differences'] if r['comparison'] in HISTORY],{6:panel.TINY,7:panel.TINY},3)
    panel.sheet(result,'共同变动','均值相对基准的水平差。交互项为需求和经营成本创新乘积的系数。其他两个当期创新等权平均。',['月份','变量','需求','经营成本','同为正','需求正成本负','交互项'],[12,26,18,22,20,24,22],[[int(r['h']),VAR[r['variable']]]+[float(r[k]) for k in ['demand','cost','both','opposite','interaction']] for r in data['common']],{i:panel.TINY for i in range(3,8)},2)
    v=data['primary']['changes']
    panel.sheet(result,'收敛检查','每批与最终样本的最大曲线偏差再除以最终峰值。峰值为零时比例留空。',['冲击','变量','峰值月','峰值响应','末月响应','最大标准误','共同未来数','相对偏差'],[19,25,13,23,22,22,17,19],[[NAMES[r['shock']],VAR[r['variable']],r['peak_h'],float(r['peak']),float(r['end']),float(r['max_se']),g['n'],g['relative']] for r in v for g in r['progress']],{4:panel.TINY,5:panel.TINY,6:panel.TINY,8:'0.000%'},2)
    stats=[['独立验收',e.au.validate(read(e.au.OUT))['totals']],['锚点对照',data['primary']['totals']],['历史起点',data['history']['totals']]]
    panel.sheet(result,'数值验收','允许的最大绝对残差为 1e−8，结算误差为 1e−12。通过范围限于所查合成参数和路径。',['检查组','状态访问','失败','原始残差最大值','结算最大值','最小条件方差','最大库存','额外核验'],[22,17,12,22,22,22,17,18],
          [[k,s['n'],s['failed'],s['peak'],s['settlement'],s['variance'],s['inventory'],s['checks']] for k,s in stats],{i:panel.TINY for i in range(4,8)})
    result.save(out)
    result.close()
    wb=load_workbook(out,read_only=True)
    n={x.title:x.max_row-3 for x in wb}
    require(n['锚点响应']==4*69*len(VAR) and n['历史起点']==5*4*42*len(VAR) and
            n['对照差异']==3*4*42*len(VAR),'Display coverage')
    wb.close()
    return n


def run(root,check,out):
    out.mkdir(parents=True,exist_ok=True)
    for k in (PDF,BOOK,'mechanism.json'):
        require(not (out/k).exists(),'Existing display target')
    primary,history,a,b=verify.load(root)
    facts=verify.validate(read(verify.OUT))
    require(facts['passed'],'Do not display failed experiments as accepted')
    common=verify.grab(check,verify.OUT,'joint.csv')
    data=dict(a=a,b=b,primary=primary,history=history,summary=facts,common=common)
    save_report(data,out/PDF)
    tabs=book(data,out/BOOK)
    write_json(out/'mechanism.json',dict(files={k:digest(out/k) for k in [PDF,BOOK]},
                 workbook=tabs,sha256_lf=fingerprints(FILES)))
    return tabs


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['root','check','out']:
        p.add_argument('--'+name,type=Path,required=True)
    x=p.parse_args()
    print(run(x.root,x.check,x.out))
