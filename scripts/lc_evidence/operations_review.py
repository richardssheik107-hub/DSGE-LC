"""Rebuild five local review pages and their data workbook from the sealed first-order runs."""
import argparse
from io import BytesIO
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
import numpy as np
from openpyxl import Workbook, load_workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.hyperlink import Hyperlink
from openpyxl.worksheet.page import PageMargins
from pypdf import PdfReader

from . import delivery_rights as rights, operations_grid as grid, schedule_clock as clock, tolling
from .record import (ROOT, VERIFY, close, digest, fingerprints, private_directory,
                     read, require, rows, write_json)


PDF = '01_碳酸锂排产与履约机制初筛.pdf'
BOOK = '02_排产时点与36组一阶方案核对表.xlsx'
MODULES = (tolling,rights,clock,grid)
PATHS = ('代工/联合核查','存货权利/核算','排产时钟','方案比较')
REFS = [ROOT/'references'/m.OUT.name for m in MODULES[:2]]
STUDIES = dict(smm_lc='SMM → 碳酸锂初报',steel_local='钢联 → 钢联实绩',
    steel_original='钢联 → 原样本对照',steel_lc='钢联 → SMM 碳酸锂',
    smm_lfp='SMM → 磷酸铁锂',steel_lfp='钢联 → 磷酸铁锂',
    smm_lfp_control='SMM → 磷酸铁锂（控制下游预告）',smm_lc_control='SMM → 碳酸锂（控制下游预告）')
WAYS = dict(expanding='逐期扩窗',rolling='近八条',locked='末六期锁定',delayed='报价滞后五笔')
EVENTS = dict(all='全部情形',demand_up='需求冲击为正',input_up='投入成本冲击为正',both_up='两项冲击都为正')
NAVY,TEAL,OCHRE,INK,GRAY,LINE,PALE = '#102D43','#007D71','#BC531D','#214059','#526C7D','#CCD9DF','#ECF4F5'
BLUE = '#2C6790'
plt.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Microsoft YaHei','Noto Sans CJK SC'],
    'axes.unicode_minus':False,'pdf.fonttype':42,'font.size':12.5,'axes.edgecolor':LINE,
    'axes.labelcolor':INK,'xtick.color':INK,'ytick.color':INK,'axes.spines.top':False,'axes.spines.right':False})


def collect(base):
    lab = base/'机制复核_20261220'
    summaries = []
    for mod,sub in zip(MODULES,PATHS,strict=True):
        v = read(mod.OUT)
        mod.validate(v)
        for k,h in v['local_sha256'].items():
            require(digest(lab/sub/k)==h,'Changed local table '+k)
        summaries.append(v)
    t,r,c,g = summaries
    firm = rows(lab/PATHS[0]/'monthly.csv')
    for z in firm:
        z.update({k:float(v) for k,v in z.items() if k!='month'})
    require([q['month'] for q in firm]==[t['window'][0],'2025-11',t['window'][1]],'Tolling window')
    close(sum(firm[2][k]-firm[1][k] for k in ('produced','toll')),t['comparison']['combined_level_change'])
    plans = rows(lab/PATHS[2]/'predictions.csv')
    sources = rows(lab/PATHS[2]/'visibility.csv')
    timing = [q for q in sources if q['clock']=='main' and q['case'] in ('smm_lc','steel_local')]
    require(len(timing)==46 and sum(q['origin'][:7]==q['month'] for q in timing)==44,'Nowcast count')
    for q in timing:
        require(q['quote_end']<q['origin'][:10] and q['origin']<q['release'],'Time order')
    predictions = []
    for k,a in c['experiments'].items():
        table = {}
        for q in plans:
            if q['case']==k and q['mode']=='expanding':
                table.setdefault(q['month'],{})[q['model']] = q
        require(list(table)==a['expanding']['months'],'Predictions')
        for name in ('baseline','augmented'):
            close(float(np.mean([abs(float(q[name]['error'])) for q in table.values()])),
                  a['expanding']['errors'][name]['mae'])
        for m,x in table.items():
            b = x['baseline']
            predictions.append([STUDIES[k],m,b['origin'],b['last_label'],int(b['trained']),b['release'],
                float(b['y']),*[float(x[key]['prediction']) if key in x else None
                                for key in ('baseline','augmented','direct','own')],
                abs(float(b['error']))-abs(float(x['augmented']['error']))])
    cases = sorted(g['cases'],key=lambda a:a['id'])
    require(len(cases)==36 and not g['failures'] and g['plan']['paths']==512,'All designs')
    path = rows(lab/PATHS[3]/'paths.csv')
    byid = {i:[] for i in range(36)}
    for a in path:
        byid[int(a['case'])].append(a)
    for a in cases:
        v = byid[a['id']]
        require([int(u['path']) for u in v]==list(range(512)),'Complete simulations')
        rr = np.array([float(z['r']) for z in v])
        close(float(np.median(rr)),a['simulation']['median'][0])
        require(sum(rr>0)==a['simulation']['positive'],'Positive path count')
    pos = [a for a in cases if a['moments']['corr']>0]
    carry = [a for a in cases if a['anchor']['inventory']>0]
    require([a['id'] for a in pos]==[24,25,28,29] and len(carry)==20 and
            all(a['moments']['p_leads']<0 for a in pos) and all(a['moments']['corr']<0 for a in carry)
            and sum(a['raw'][0]['failed'] for a in cases)==576,'First-order boundary')
    fees = {z['event']:z for z in r['ordinary'] if z['days']==30 and z['arm']==0}
    require(set(fees)==set(EVENTS) and r['joint_firm_months_observed']==0,'Contract scope')
    return dict(t=t['comparison'],r=r,c=c,g=g,firm=firm,timing=timing,pred=predictions,
                cases=cases,fees=fees,target=g['empirical']['standardized'])


def txt(f,x,y,s,n=13,color=INK,bold=False,align='left',**kwargs):
    return f.text(x,y,s,ha=align,va='center',color=color,fontsize=n,
                  weight='bold' if bold else 'normal',linespacing=1.50,**kwargs)


def line(f,x0,y,x1,col=LINE,width=.85):
    f.add_artist(Line2D([x0,x1],[y,y],transform=f.transFigure,lw=width,color=col))


def page(n,part,title,deck,source):
    f = plt.figure(figsize=(15,8.4375),facecolor='white')
    txt(f,.051,.94,'碳酸锂期现价格形成机制研究',12,NAVY,True)
    txt(f,.949,.94,'组会复核    /    '+part,12,TEAL,True,'right')
    line(f,.05,.899,.95)
    line(f,.05,.899,.135,TEAL,3)
    txt(f,.049,.827,title,25.5,NAVY,True)
    txt(f,.051,.751,deck,14.5)
    line(f,.05,.096,.95)
    txt(f,.051,.052,source,10.5,GRAY)
    txt(f,.949,.052,f'{n:02d}   /   05',11,NAVY,True,'right')
    return f


def note(f,y,title,detail,x=.665):
    txt(f,x,y,title,15,TEAL,True)
    txt(f,x,y-.084,detail,13,INK)


def section(f,x,y,title):
    txt(f,x,y,title,14,NAVY,True)


def axis(f,box):
    ax = f.add_axes(box)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.tick_params(length=0,pad=7,labelsize=11.5)
    ax.set_axisbelow(True)
    return ax


def first(d):
    f = page(1,'排产时点','排产预告能改善当月产量判断，对下游的帮助较弱',
        '把前期产量、日历、现货和锂矿报价纳入基准，再看加入碳酸锂排产预告后，预测误差减少多少。',
        '44c    /    SMM 与 Mysteel 存档月报。训练只用发布日前已公布的实绩。单位为环比百分点，各行评价期不同。')
    section(f,.051,.663,'逐期扩窗检验')
    txt(f,.59,.663,'改善为正，表示误差缩小',11.5,GRAY,False,'right')
    cols = [.051,.273,.36,.449,.553]
    for i,label in enumerate(['预告来源与预测对象','期数','基准误差','加入预告','误差改善']):
        txt(f,cols[i],.593,label,11.8,GRAY,True,'left' if not i else 'center')
    line(f,.051,.557,.60)
    labels = ['SMM → 碳酸锂','钢联 → SMM 碳酸锂','SMM → 磷酸铁锂','钢联 → 磷酸铁锂','另控制下游预告¹']
    for i,k in enumerate(('smm_lc','steel_lc','smm_lfp','steel_lfp','smm_lfp_control')):
        z = d['c']['experiments'][k]['expanding']['checks']['all']
        y = .522-.073*i
        color = TEAL if i<2 else INK
        f.add_artist(Rectangle((.503,y-.021),.093*z['gain']/2.35,.042,
                     transform=f.transFigure,fc='#C8EBE3' if i<2 else '#E0EBF0',ec='none',zorder=-1))
        for j,name in enumerate([labels[i],str(z['n']),f"{z['reference']:.2f}",f"{z['with_signal']:.2f}",f"{z['gain']:+.3f}"]):
            txt(f,cols[j],y,name,13,color,j==4,'left' if not j else 'center')
        line(f,.051,y-.036,.60)
    txt(f,.051,.143,'¹ 预测 SMM 磷酸铁锂产量时，两个模型都纳入同刊的磷酸铁锂预告。',11,GRAY)
    txt(f,.664,.638,'46 次中有 44 次',23,TEAL,True)
    txt(f,.665,.555,'发布时已进入目标月。只有两次在月前\n发布，无法确认企业月初锁单量。',13)
    note(f,.433,'信息更接近生产情况','直接采用 SMM 预告，20 期平均绝对\n误差为 2.75，低于再拟合后的 7.90。')
    note(f,.266,'能否代表下游需求？','剔除一至三月后，两家对磷酸铁锂产量\n预测的改善均变为约 −0.15 个百分点。')
    return f


def second(d):
    z = d['t']
    f = page(2,'企业排产','本厂增产，为什么企业合计产量反而下降？',
        '山西东拓在新线爬坡时将部分订单委外。2025 年 12 月，本厂多产 187.5 吨，委外加工却少了 215.1 吨。',
        '44a    /    东晶电子 2025 年报第 18–19 页、众华核查第 15–20、50–61 页。该提纯案例晚于市场样本期。')
    section(f,.051,.66,'山西东拓月度产量（吨）')
    a = axis(f,[.097,.195,.474,.404])
    data = d['firm'][1:]
    a.grid(axis='y',lw=.6,color=LINE)
    bottom = np.zeros(2)
    for label,k,col in [('自产','produced',TEAL),('委外','toll',BLUE)]:
        h = np.array([r[k] for r in data])
        a.bar([0,1],h,.63,bottom=bottom,color=col,edgecolor='white',lw=1.2)
        for j in range(2):
            a.text(j,bottom[j]+h[j]/2,f'{label}  {h[j]:g}',color='white',ha='center',va='center',
                   fontsize=14,weight='bold')
        bottom += h
    for j,t in enumerate(bottom):
        a.text(j,t+23,f'合计  {t:g}',ha='center',fontsize=14,color=NAVY,weight='bold')
    a.set(ylim=(0,734),xlim=(-.57,1.57),yticks=[0,200,400,600],xticks=[0,1])
    a.set_xticklabels(['2025 年 11 月','2025 年 12 月'],fontsize=13)
    note(f,.645,'同一企业，两种数量口径',
         f"自产增加 {z['own_change']:.2%}，合计减少 {abs(z['combined_change']):.2%}。\n同期每吨不含税验收收入上升 {z['net_change']:.2%}。",.626)
    note(f,.452,'计算产能利用率时只看本厂',
         '本厂利用率从 67.05% 升至 86.02%。\n若把委外量也计入，两个月都超过 100%。',.626)
    note(f,.255,'委外之后，货权仍在委托方',
         '东拓采购原料、持有货权并负责交货。\n受托厂按吨收费，合同约定每吨 2,000 元。',.626)
    return f


def third(d):
    f = page(3,'交付成本与货权','普通迟交费用能解释企业为什么留货吗？',
        '四川国城锂业的两份关联交易合同按未交部分货款每日万分之一计费。假设延迟 30 天，费用为货值的 0.30%。',
        '44b    /    国城锂业两份公告及容汇问询回复。采用冻结政策 D 的零期初库存组，假定计罚货值等于下期存续货值。')
    section(f,.051,.662,'不同情形下，留货需要避免的损失（中位数）')
    txt(f,.051,.6,'相对下期存续货值，单位为 %',11.5,GRAY)
    a = axis(f,[.21,.21,.385,.335])
    for i,(k,label) in enumerate(EVENTS.items()):
        v = d['fees'][k]
        g,q = 100*v['fee_share'],100*v['other_median']
        a.barh(-i,g,.52,color=OCHRE)
        a.barh(-i,q,.52,left=g,color=TEAL)
        a.text(g+q+.52,-i,f'{g+q:.2f}%',color=INK,ha='left',va='center',fontsize=12.5,weight='bold')
    a.set(xlim=(0,29),xticks=[0,5,10,15,20,25],ylim=(-3.55,.55),yticks=[0,-1,-2,-3])
    a.set_yticklabels(EVENTS.values(),fontsize=12.5)
    a.grid(axis='x',color=LINE,lw=.65)
    txt(f,.051,.142,'■  普通迟交费用',11.5,OCHRE,True)
    txt(f,.243,.142,'■  还需避免的其他损失',11.5,TEAL,True)
    note(f,.648,'即使每个情形都用得上库存',
        '留货临界值中位数为 5.70%。扣除\n0.30% 后，最低仍差 4.70 个百分点。')
    note(f,.453,'不能把差额直接填成违约金',
        '补购差价和其他损失另有条款。尚未在\n同一批货上核实实际补购和赔付金额。')
    note(f,.258,'订单也无法确定可售量',
        '容汇 2019 年末有 556.32 吨碳酸锂。\n至少 324.81 吨未被订单覆盖，能否转售待核。')
    return f


def fourth(d):
    f = page(4,'36 个一阶方案','提前知道需求，只有 4 组方案的同期价量相关转正',
        '固定提前交付比例为 25%，改变调整排产和赶工的成本。格内为现货价格与产量对数变化的相关系数。',
        '各组重新求解。两项成本分别对应偏离上期排产、库存不足时赶工。系数为情景假设，主表 32 组，底行另列 4 组。')
    cmap = LinearSegmentedColormap.from_list('div',['#99360F','#EECBB3','#F7F6F1','#9EDACD','#006255'])
    norm = TwoSlopeNorm(vmin=-.69,vcenter=0,vmax=.075)
    for i,head in enumerate(['当月才知道需求','提前一个月知道需求']):
        left = .052+.469*i
        section(f,left,.655,head)
        txt(f,left+.41,.655,'赶工成本系数',11,GRAY,False,'right')
        block = [r for r in d['cases'] if r['design']['notice']==i and r['design']['share']==.25]
        a = axis(f,[left+.075,.277,.338,.284])
        z = np.array([r['moments']['corr'] for r in block]).reshape(4,4)
        a.imshow(z,cmap=cmap,norm=norm,aspect='auto')
        for (row,col),u in np.ndenumerate(z):
            a.text(col,row,f'{u:+.3f}',ha='center',va='center',fontsize=13.5,
                   color='white' if u<-.45 or u>.05 else NAVY,weight='bold' if u>0 else 'normal')
        a.set_xticks(range(4),['0','0.04','0.08','0.16'])
        a.set_yticks(range(4),['0','0.25','1','4'])
        a.xaxis.tick_top()
        for j in [.5,1.5,2.5]:
            a.axhline(j,color='white',lw=2.7)
            a.axvline(j,color='white',lw=2.7)
        a.set_ylabel('调整排产成本系数',fontsize=11.5,labelpad=9)
        extra = [r for r in d['cases'] if r['design']['notice']==i and r['design']['share']!=.25]
        line(f,left,.246,left+.413)
        txt(f,left,.204,'改提前交付比例',11.5,GRAY)
        for j,v in enumerate(extra):
            txt(f,left+.22+.14*j,.204,f"{v['design']['share']:.1%}    {v['moments']['corr']:+.3f}",12,NAVY,True,'center')
    txt(f,.052,.139,'底行固定调整排产系数为 1、赶工系数为 0.08。橙色表示负相关，绿色表示正相关；正负分别按幅度着色。',11.3,GRAY)
    return f


def fifth(d):
    f = page(5,'市场与模型对照','同期相关转正，仍未复现价格领先产量的方向',
        '市场上本月价格变化与下月产量变化的标准化协方差为 +0.391。同期相关转正的四组方案，这一跨月关系仍为负。',
        '市场与一阶模型    /    2022 年 12 月至 2025 年 9 月共 34 次变化。实际现货经 CPI 平减，产量用 SMM 后期底表。')
    section(f,.051,.66,'36 组一阶方案与实测值')
    ax = axis(f,[.135,.235,.429,.343])
    ax.set(xlim=(-.74,.565),ylim=(-.38,.52),xticks=[-.6,-.4,-.2,0,.2,.4],yticks=[-.3,-.15,0,.15,.3,.45])
    ax.set_xlabel('价格和产量的同期相关',fontsize=12,labelpad=7)
    ax.set_ylabel('价格领先一个月的标准化协方差',fontsize=11.5,labelpad=6)
    ax.grid(color=LINE,lw=.5,alpha=.78)
    ax.axhline(0,color='#8095A0',lw=1)
    ax.axvline(0,color='#8095A0',lw=1)
    for row in d['cases']:
        v = row['moments']
        ax.scatter([v['corr']],[v['p_leads']],s=76,marker='o' if row['anchor']['inventory'] else 's',
                   color=TEAL if row['anchor']['inventory'] else BLUE,edgecolor='white',linewidth=.8,zorder=3)
    x,y = d['target'][2],d['target'][5]
    ax.scatter([x],[y],s=138,marker='D',edgecolor='white',color=OCHRE,zorder=4)
    ax.text(x-.048,y,'市场',ha='right',va='center',weight='bold',fontsize=13,color=OCHRE)
    ax.annotate('同期转正的四组',(.054,-.23),xytext=(.15,-.108),color=NAVY,fontsize=11.5,
                arrowprops=dict(arrowstyle='->',color=NAVY,lw=1.15))
    txt(f,.302,.663,'●  正库存稳态',11.5,TEAL,True)
    txt(f,.444,.663,'■  零库存稳态',11.5,BLUE,True)
    note(f,.65,'方向和幅度都存在差距',
        f'实测同期相关为 {x:+.3f}，模型最高 +0.057。\n四组的价格领先项为 −0.285 至 −0.222。')
    note(f,.452,'正库存和正相关没有同时出现',
        '20 组出现正库存稳态，同期相关全为负。\n其余 16 组里有 4 组同期转正。')
    note(f,.253,'仍处在局部机制初筛阶段',
        '36 组均完成一阶求解。原冲击幅度下，\n576 个测试点的原始条件均超出容差。')
    return f


def figures(stream,d):
    with PdfPages(stream,metadata={'Title':'碳酸锂排产与履约机制初筛','Author':'DSGE-LC'}) as pdf:
        for make in (first,second,third,fourth,fifth):
            fig = make(d)
            pdf.savefig(fig)
            plt.close(fig)


NUM = '#,##0.000;[Red]-#,##0.000;0'
PCT = '0.00%;[Red]-0.00%;0%'
SCI = '0.00E+00'
VOL = '#,##0.00'


def workbook(stream,d,base):
    book = Workbook()
    book.remove(book.active)
    counts = {}
    def add(name,desc,headers,widths,records,num=(),pct=(),sci=(),vol=(),freeze=1):
        labels = headers.split()
        require(len(labels)==len(widths),'Widths '+name)
        ws = book.create_sheet(name)
        ws.sheet_view.showGridLines = False
        ws.sheet_view.zoomScale = 90
        ws.sheet_properties.pageSetUpPr.fitToPage = True
        ws.sheet_properties.tabColor = TEAL[1:] if len(counts)<8 else BLUE[1:]
        ws.page_setup.orientation = 'landscape'
        ws.page_setup.paperSize = ws.PAPERSIZE_A3 if sum(widths)>165 else ws.PAPERSIZE_A4
        ws.page_setup.fitToWidth,ws.page_setup.fitToHeight = 1,0
        ws.page_margins = PageMargins(left=.3,right=.3,top=.5,bottom=.5,header=.25,footer=.25)
        ws.print_title_rows = '1:3'
        ws.oddFooter.center.text = '&A     /     &P'
        for j,width in enumerate(widths,1):
            ws.column_dimensions[get_column_letter(j)].width = width
        def paint(cell,fg,bg,size=11,bold=False,align='left',wrap=False):
            cell.font = Font(name='微软雅黑',size=size,bold=bold,color=fg[1:])
            cell.fill = PatternFill('solid',fgColor=bg[1:])
            cell.alignment = Alignment(horizontal=align,vertical='center',indent=int(align!='center'),wrap_text=wrap)
        for i,text in [(1,'碳酸锂期现价格形成机制研究    /    '+name),(2,desc)]:
            ws.merge_cells(start_row=i,start_column=1,end_row=i,end_column=len(labels))
            paint(ws.cell(i,1,text),'#FFFFFF' if i==1 else INK,NAVY if i==1 else PALE,15 if i==1 else 11,i==1,wrap=True)
            ws.row_dimensions[i].height = 34 if i==1 else 42
        ws.row_dimensions[3].height = 35
        for col,label in enumerate(labels,1):
            paint(ws.cell(3,col,label),'#FFFFFF',TEAL,11,True,'center',True)
        for i,r in enumerate(records,4):
            require(len(r)==len(labels),'Columns '+name)
            ws.row_dimensions[i].height = 48 if name in ('阅读顺序','来源与页码','文件核验') else 25
            for j,v in enumerate(r,1):
                cell = ws.cell(i,j,v)
                link = isinstance(v,str) and v.startswith('https://')
                color = BLUE if link else INK
                bg = '#F1F6F7' if i%2 else '#FFFFFF'
                if name=='一阶方案' and r[7]>0:
                    bg = '#D6F0E9'
                if name=='一阶方案' and i==4:
                    bg = '#FCEBDD'
                if link:
                    cell.hyperlink = v
                    cell.value = '打开原文'
                if name=='阅读顺序' and j==2:
                    cell.hyperlink = Hyperlink(ref=cell.coordinate,location="'"+v+"'!A1",display=v)
                    color = BLUE
                paint(cell,color,bg,10 if name in ('来源与页码','文件核验') else 11,j==1,
                      'right' if isinstance(v,(int,float)) and j!=1 else 'left',name in ('阅读顺序','来源与页码','文件核验'))
                if any(j in q for q in (num,pct,sci,vol)):
                    cell.number_format = PCT if j in pct else SCI if j in sci else VOL if j in vol else NUM
        ws.freeze_panes = get_column_letter(freeze+1)+'4'
        ws.auto_filter.ref = 'A3:'+get_column_letter(len(labels))+str(ws.max_row)
        counts[name] = ws.max_row-3
        require(counts[name]>0,'Empty table')

    add('阅读顺序','点击第二列进入工作表。企业数据用于核对生产和交付口径，方案系数为假设，所有结果仅供内部组会复核。',
        '简报页 进入工作表 可以回答的问题 阅读条件',[13,24,52,64],[
        [1,'排产预告','46 次展望各在何时发布？','每次只使用发布日之前的六笔共同报价。环比增速以百分数显示。'],
        [1,'预测对照','加入排产后误差能缩小多少？','逐期扩窗、滚动八期、末六期锁定和报价滞后按相同口径分别复核。'],
        [1,'逐期预测','每次预测用了多少已发布结果？','训练集截至发布日前一日。倒数第二、三列为行业直接预估，不经过再拟合。'],
        [1,'共同截止','两家报告到齐后，能否判断 SMM 产量？','取两家较晚披露的时间，目标为 SMM 初报，不跨报告拼接产量。'],
        [2,'自产委外','本厂利用率和两厂合计产量为何方向不同？','东拓 2025 年第四季度提纯案例，不直接计入全国新增供给。'],
        [3,'订单覆盖','多少碳酸锂无法被已披露的在手订单覆盖？','两种锂盐合并披露订单。未覆盖部分不一定可自由转售。'],
        [3,'迟交成本','普通费用与留货门槛还有多远？','冻结 D 的情景核查。天数、发生条件和计价比为假设。'],
        [4,'一阶方案','提前获取需求信息是否改变价量方向？','橙行为实测。绿色为同期转正组。0 至 35 为程序原编号。'],
        [5,'同期分解','哪些冲击对应正负共变？','三个分项共用同一分母。下方数值为模型内的共变分解。'],
        [5,'路径复核','单条路径可能与总体方向不同吗？','每组共用 512 条创新序列，路径相关的中位数与总体矩不同。'],
        [5,'原式检验','局部解在实际冲击幅度下是否满足原式？','逐组逐尺度检查。即使经济条件可行，数值残差仍可能超差。'],
        ['来源','来源与页码','在哪里复核合同和企业披露？','保留原文链接、对应页码与下载原件指纹。'],
        ['来源','文件核验','如何确认本次运算使用的归档版本？','汇总按 LF 换行计算哈希，本地 CSV 按原始字节计算。']])
    ids = read(clock.smm.OUT)['summary']['sources']
    urls = {q['sha256']:q['url'] for q in ids}
    urls.update({q['actual_sha256']:q['actual_url'] for q in ids})
    urls.update({q['sha256']:q['source_url'] for q in read(clock.cross.REF)['sources']})
    add('排产预告','SMM 预告为刊载区间或点值。钢联预告相对于同篇上月吨数，初报取相邻吨数。价格区间两端均在展望发布前。',
        '来源 目标月 预告时间 上月环比 预告下限 预告上限 初报时间 实绩环比 取价起点 取价终点 展望链接 初报链接',
        [13,14,23,14,14,14,23,14,16,16,15,15],
        [['SMM' if r['case']=='smm_lc' else '钢联',r['month'],r['origin'],*[float(r[k])/100 for k in ('previous','low','high')],
          r['release'],float(r['y'])/100,r['quote_start'],r['quote_end'],urls[r['sha']],urls[r['outcome_sha']]] for r in d['timing']],
        pct=[4,5,6,8],freeze=2)
    add('预测对照','各列为环比百分点，误差用平均绝对值。改善等于基准减加入排产后的结果。去第一季度及去极端值仅改变评分样本。',
        '预告和目标 方法 起始月 终止月 期数 零增长 最近增速 无报价基准 基准 加入排产 改善 胜出期数 去第一季度 去极端值 直接预告',
        [42,19,14,14,10,13,14,16,13,13,13,13,15,14,14],
        [[STUDIES[k],WAYS[m],z['months'][0],z['months'][-1],a['n'],*[z['errors'][i]['mae'] for i in clock.MODELS],
          a['gain'],a['wins'],*[z['checks'][i]['gain'] for i in ('without_q1','below_extreme')],
          z['errors'].get('direct',{}).get('mae')] for k,v in d['c']['experiments'].items() for m in WAYS
          for z in [v[m]] for a in [z['checks']['all']]],num=[6,7,8,9,10,11,13,14,15])
    add('逐期预测','逐期扩窗。增速列显示百分数，误差改善列为百分点。磷酸铁锂的直接预告只在具备同时点资料的控制组中列示。',
        '预告和目标 月份 预告时间 最后训练实绩 训练期数 初报时间 初报 基准预测 加入排产 直接用排产 下游预告 误差改善',
        [42,13,23,23,12,23,14,14,14,14,14,14],
        [[*r[:6],*[None if z is None else z/100 for z in r[6:11]],r[-1]] for r in d['pred']],pct=range(7,12),num=[12],freeze=2)
    tab = rows(base/'机制复核_20261220/排产时钟/joint.csv',read(clock.OUT)['local_sha256']['joint.csv'])
    add('共同截止','均在两次展望公布后、初报之前。基于此前的 SMM 训练样本，比较两家直接预估与 SMM 初报。',
        '月份 SMM时间 钢联时间 共同截止 价格终点 初报公布 SMM实绩 基准 SMM预估 钢联预估',[14,23,23,23,18,23,14,14,14,14],
        [[*[r[k] for k in ('month','first_smm','first_steel','origin','quote_end','release')],
           *[float(r[k])/100 for k in ('y','baseline','smm','mysteel')]]for r in tab],pct=range(7,11))
    add('自产委外','山西东拓。月产能、数量及推算存量为吨，单位收入为不含税验收收入除以结算吨数。用电单耗为千瓦时每吨。',
        '月份 生产天数 本厂产能 自产 委外 合计 利用率 签单量 验收量 推算月末量 单位收入元 用电单耗',[14,13,14,13,13,14,14,13,13,15,17,15],
        [[q['month'],q['days'],q['capacity'],q['produced'],q['toll'],q['produced']+q['toll'],q['utilization']/100,
          *[q[k] for k in ('orders','accepted','implied_end_t','net_per_t','kwh_per_t')]]for q in d['firm']],pct=[7],vol=range(3,13))
    add('订单覆盖','单位为实物吨。覆盖率为两盐合计订单除以两盐合计库存。考虑末位精度的未覆盖下限另列。',
        '企业 期末 碳酸锂 氢氧化锂 合计库存 两盐订单 覆盖率 未覆盖下限 放宽取整后 可售量下限 可售量上限',
        [13,14,15,15,15,15,15,17,17,17,17],
        [['容汇' if r['firm']=='RH' else '永杉',r['period'],*[r[k] for k in ('carbonate_t','hydroxide_t','stock_t','orders_t')],
          r['coverage_pct']/100,*[r[k]for k in ('unmatched_min_t','unmatched_min_rounded_t','free_low_t','free_high_t')]]
          for r in d['r']['orders']],vol=range(3,12),pct=[7])
    add('迟交成本','计罚货值与下期存续货值比例取 1。临界中位数为普通费用加上尚缺损失中位数。起点编号 0 为零期初库存组。',
        '起点编号 受益情形 分支数 计费天数 普通费用 临界中位数 尚缺最小 尚缺中位 尚缺最大 基数倍数中位',
        [13,25,12,13,15,16,15,15,15,19],
        [[r['arm'],EVENTS[r['event']],r['branches'],r['days'],r['fee_share'],r['other_median']+r['fee_share'],
          r['other_low'],r['other_median'],r['other_high'],r['basis_median']] for r in d['r']['ordinary']],pct=range(5,10),num=[10])

    g = d['g']
    cases = d['cases']
    all_des = []
    for q in cases:
        a,z,h = q['design'],q['moments'],q['anchor']
        all_des.append([q['id'],'提前一月' if a['notice'] else '当月',a['plan'],a['rush'],a['share'],z['p'],z['q'],
                        *[z[k] for k in ('corr','p_leads','q_leads','price_ar','quantity_ar')],h['ratio']])
    y = g['empirical']
    a = y['standardized']
    market = ['实测',None,None,None,None,y['p'],y['q'],a[2],a[5],a[6],a[3],a[4],None]
    add('一阶方案','各方案重新求解。价格与产量均用对数变化，波动为标准差，领先项及自相关项按同一窗口的方差规范化。库存比取稳态库存除以当期产量。',
        '方案编号 需求获知 排产系数 赶工系数 提前交付比 价格波动 产量波动 同期相关 价格领先 产量领先 价格一阶项 产量一阶项 库存比',
        [13,15,13,13,15,13,13,14,14,14,15,15,13],[market,*all_des],num=range(8,13),pct=[5,6,7,13])
    add('同期分解','同一方案的需求、投入和建设分项之和等于同期相关。分项由有限窗口模型脉冲计算，不表示现实因果贡献。最右列为数值加总误差。',
        '方案编号 需求分项 投入分项 建设分项 分项和 同期相关 加总误差',[15,21,21,21,20,20,21],
        [[q['id'],*v['contribution'],sum(v['contribution']),v['corr'],sum(v['contribution'])-v['corr']]
         for q in cases for v in [q['moments']]],num=range(2,7),sci=[7])
    add('路径复核','每组 512 条路径，每条 69 个月。前两项波动及相关基于末 34 次变化，库存以模型单位计。分组共用创新序列。',
        '方案编号 路径数 相关中位数 正相关路径 占比 价格波动中位 产量波动中位 最低库存 最高库存 负库存点',
        [13,12,17,15,13,18,18,15,15,15],
        [[q['id'],512,z['median'][0],z['positive'],z['positive']/512,z['median'][1],z['median'][2],
          z['stock_min'],z['stock_max'],z['negative']] for q in cases for z in [q['simulation']]],
        num=[3,8,9],pct=[5,6,7])
    add('原式检验','每组各尺度检验 16 个当期点，每点含 16 个后继。残差门槛为 1E−8。线性检查与原式残差分别登记。',
        '方案编号 冲击倍率 检查点 超差点 经济可行 原式峰值 实物平衡 资源残差 库存残差 期货残差 线性误差 持仓误差',
        [13,13,12,12,13,15,15,15,15,15,15,15],
        [[q['id'],r['size'],16,r['failed'],'是' if r['feasible'] else '否',
          *[r[k] for k in ('peak','physical','resource','inventory','futures')],q['diagnostics']['linear'],q['diagnostics']['hedge']]
          for q in cases for r in q['raw']],sci=range(6,13))
    links = []
    for file in REFS:
        for k,b in read(file)['sources'].items():
            pages = b.get('locators',b['pages'])
            links.append([k,b['title'],'、'.join(str(i) for i in pages),b['url'],b['sha256']])
    add('来源与页码','页码采用 PDF 物理页序；月度调查链接在排产预告表。企业原件只用于解释可观察的合同与产量范围。',
        '编号 公告或核查材料 相关页码 链接 原件SHA256',[18,63,34,17,50],links)
    checks = []
    for module in MODULES:
        checks.append([module.OUT.name,'公开汇总',digest(module.OUT,True)])
        for name,h in read(module.OUT)['local_sha256'].items():
            checks.append([module.OUT.stem.split('evidence_')[-1],name,h])
    add('文件核验','代码及登记可在 scripts/lc_evidence 与 docs/validation 目录核实。数据仅保存在本地，文件摘要为 SHA256。',
        '文件或分组 类别或文件名 SHA256',[61,30,76],checks)
    require(counts['一阶方案']==37 and counts['原式检验']==144 and counts['排产预告']==46,'Book alignment')
    book.save(stream)
    book.close()
    return counts


def run(base,out):
    d = collect(base)
    book,pdf = BytesIO(),BytesIO()
    figures(pdf,d)
    counts = workbook(book,d,base)
    pdf.seek(0)
    reader = PdfReader(pdf)
    require(len(reader.pages)==5 and all('碳酸锂' in z.extract_text() for z in reader.pages),'Page content')
    book.seek(0)
    checked = load_workbook(book,data_only=True)
    require({s.title:s.max_row-3 for s in checked}==counts,'Sheet content')
    require(all(s.freeze_panes and s.auto_filter.ref for s in checked),'Filter missing')
    for row in list(checked['阅读顺序'].rows)[3:]:
        ref = row[1]
        require(ref.value in counts and ref.hyperlink.location=="'"+ref.value+"'!A1",'Internal sheet link')
    for name,cols in [('排产预告',(11,12)),('来源与页码',(4,))]:
        for row in list(checked[name].rows)[3:]:
            require(all(row[col-1].hyperlink.target.startswith('https://') for col in cols),'Original article')
    close(checked['一阶方案']['H4'].value,d['target'][2])
    close(checked['一阶方案']['H34'].value,d['cases'][29]['moments']['corr'])
    close(checked['自产委外']['F6'].value,609.4)
    checked.close()
    dest = private_directory(out)
    for name,obj in ((PDF,pdf),(BOOK,book)):
        with (dest/name).open('xb') as f:
            f.write(obj.getvalue())
    receipt = dict(sha256_lf=fingerprints([Path(__file__).resolve(),*REFS,*[m.OUT for m in MODULES]]),
                   pages=5,counts=counts,files={f:digest(dest/f) for f in [PDF,BOOK]})
    write_json(dest/'audit.json',receipt)
    print(dest,counts)


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--base',type=Path,required=True)
    cli.add_argument('--out',type=Path,required=True)
    run(**vars(cli.parse_args()))
