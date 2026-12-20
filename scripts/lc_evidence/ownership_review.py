"""Local six-page meeting review of dated procurement, title, and conditional accounting."""
import argparse
from importlib import import_module
from io import BytesIO
from pathlib import Path
import warnings

import numpy as np

from . import operations_review as j
from .record import VERIFY, close, digest, private_directory, read, require

PDF='01_排产订单与库存货权复核.pdf'
BOOK='02_订单与货权实验核对表.xlsx'
KEYS=('production_owner','inventory_title','order_timing','order_language','owner_mix','stock_partition')
FILES=[VERIFY/f'lc_evidence_{k}_20261220.json' for k in KEYS]
ROUTES={'all':'不限制来源','only_recycling':'仅回收','only_mineral_and_recycling':'矿石与回收'}
TARGETS={'zero_contemporaneous':'消除同期正向关系','R7_contemporaneous':'对齐 R7 同期比值',
         'R7_three':'对齐 R7 三个比值'}
LANG={'lc_now':'当期产量','real_now':'当期实际价格','lc_next':'对应次月产量','lc_full':'发布后首个完整月产量',
      'plan':'同刊预期','next_error':'初报减预期','paired_realized':'配对初报','before5':'发布前5次',
      'after5':'发布后5次','before10':'发布前10次','after10':'发布后10次'}
CASES={'XXD':'新迅达粗料','YH':'雅化购销','TQ_DF':'天齐框架','WK':'五矿发单月','TL':'天力购销'}
LIFE=[1,2,3,6,0]
GREEN,BLUE,ORANGE=j.TEAL,j.BLUE,j.OCHRE


def data():
    values=[read(p) for p in FILES]
    for key,v in zip(KEYS,values,strict=True):
        import_module('.'+key,__package__).validate(v)
    a,b,c,d,e,f=values
    close(sum(a['expansion'][k] for k in ['own','toll']),a['expansion']['delta'])
    z=b['statistics']
    close(z['nov_b1_remaining_min_t']-z['dec_new_ceiling_t']-z['nov_own_unaccepted_t'],
          z['nov_b1_priority']['still_short_t'])
    require(sum(x['tonnes'] for x in c['procurement']['contracts'])==9500,'Fixed price volume')
    w=d['results']['narrow_all']
    close(w['plan']['gap']+w['next_error']['gap'],w['paired_realized']['gap'])
    require([w['plan'][k] for k in ('high','low')]==[6,2],'Comparison sample')
    close(e['studies'][0]['tests'][0]['zero_contemporaneous']['peak'],e['studies'][0]['sign'])
    require(len(grid(f))==15 and sum(t['ok'] for t in f['checks'])==328,'Conditional grid')
    return values


def grid(f):
    return {(r['reserved'],r['life']):r['value'] for r in f['checks']
            if r['date']=='prior' and r['a']==.99 and r['sign'] and r['multiple']==1}


def page(n,part,title,deck,src,section,notes):
    fig=j.page(n,part,title,deck,src)
    fig.texts[-1].set_text(f'{n:02d}   /   06')
    j.section(fig,.051,.656,section)
    for y,(head,body) in zip([.65,.46,.27],notes,strict=True):
        j.note(fig,y,head,body,x=.658)
    return fig


def foot(f,s):
    j.txt(f,.337,.147,s,11.8,j.GRAY,align='center')


def horizontal(f,labels,values,colors,lim,ticks,fmt,left=.19):
    ax=j.axis(f,[left,.224,.58-left,.37])
    ax.set(xlim=lim,xticks=ticks,yticks=range(len(labels)),yticklabels=labels,ylim=(len(labels)-.5,-.5))
    ax.grid(axis='x',color=j.LINE,lw=.8)
    ax.axvline(0,color=j.NAVY,lw=.9)
    ax.barh(range(len(labels)),values,color=colors,height=.47)
    for y,v in enumerate(values):
        ax.text(v+np.sign(v)*(lim[1]-lim[0])*.018,y,format(v,fmt),va='center',
                ha='left' if v>0 else 'right',color=colors[y],weight='bold',fontsize=12.5)
    return ax


def production(a):
    z=a['expansion']
    f=page(1,'企业证据    /    接单方','吉锐增产的 94.70% 来自受托加工',
        f"2022 年电池级碳酸锂比上年增产 {z['delta']:,.2f} 吨。自产增加 {z['own']:.2f} 吨，受托加工增加 {z['toll']:,.2f} 吨。",
        '来源    45a  吉锐新能源申报稿、会计师说明及问询回复    /    同一企业合并口径，2023 年上半年未年化。',
        '产量减去同口径披露销量，吨',[
        ('产量和售价需对应同一业务','2022 年自产产品均价大幅上涨。自产量增幅\n为 5.19%，合并受托加工后增幅达 89.98%。'),
        ('客户来料也占用工厂产能','受托部分应返还的成品归客户。超出约定\n返还量的盈余品另计，合同未明订归属。'),
        ('产销差额有时会变号','2022 年自产差额为负，合计为正。次年上\n半年方向反过来。差额还受验收时点影响。')])
    ax=j.axis(f,[.102,.241,.491,.32])
    m=list(a['gaps'].values())
    x=np.arange(4)
    for k,label,c,t in [('own','自产',BLUE,-1),('toll','受托',GREEN,0),('total','合计',ORANGE,1)]:
        ax.bar(x+t*.241,[z[k] for z in m],.211,color=c,label=label)
    ax.axhline(0,color=j.NAVY,lw=.9)
    ax.grid(axis='y',color=j.LINE)
    ax.set(xticks=x,xticklabels=['2020 年','2021 年','2022 年','2023 上半年'],ylim=(-160,320))
    ax.legend(ncol=3,loc='lower center',bbox_to_anchor=(.5,1),frameon=False,fontsize=11)
    foot(f,'个案能说明两类业务方向不同，不能给出全国代工占比。')
    return f


def title(b):
    z=b['statistics']
    r=z['nov_b1_priority']
    need=z['nov_b1_remaining_min_t']
    new=z['dec_new_ceiling_t']
    carry=z['nov_own_unaccepted_t']
    f=page(2,'企业证据    /    委托方','账面有结余，按原交期仍可能没有货可另售',
        f'山西东拓 2025 年 11 月末推算有 {carry:.1f} 吨自产结余。若优先给客户 B1 交货，即使动用这批货，仍至少差 {r["still_short_t"]:.1f} 吨。',
        '来源    45b  东拓及会计师回复    /    2025 年第四季度在全国实证样本之外。验收代替可见交付，实际装运可能在先。',
        '只考虑 B1 的原定年内交期，吨',[
        ('先把客户需求压到下限','B1 原定 11、12 月共交 1,200 吨。11 月至多\n验收 450 吨，年内至少还需 750 吨。'),
        ('再把能动用的货尽量算足','12 月自产按理论产能 540 吨计，外加委外\n余量 144.9 吨。全部给 B1 也只能新增 684.9 吨。'),
        ('能另售多少取决于交付约束','若无新增来源、交期不变且优先履约，\n另售上限为零。未据此认定违约或法律锁定。')])
    horizontal(f,['至少还需','最多新增','加上期初结余','仍缺'],[need,new,new+carry,r['still_short_t']],
               [j.NAVY,BLUE,GREEN,ORANGE],(0,930),[0,200,400,600,800],',.1f',left=.178)
    foot(f,'同一批货只算一次。第三行已经包括第二行的数量。')
    return f


def contracts(c):
    z=c['procurement']
    f=page(3,'合同证据    /    锁价与发货','签约时锁价，发货可以跨过年末',
        '四川裕能 2020 年 7 月与成都天齐签下 2,000 吨采购合同。集团披露，8 月至次年 2 月陆续完成发货。',
        '来源    45c  湖南裕能问询回复、天健说明及两版招股书    /    右下角为天力锂能另一笔采购的对照。',
        '湖南裕能六笔固定价长单与同类入库量，吨',[
        ('同一集团有六笔量价可核的长单','六笔共 35,310 万元。截至 2021 年末，五笔\n列为已完成，另一笔仍列为履行中。'),
        ('入库时点不能由签约量均摊','2021 年占两年同类入库的 23.98%。两年\n合计与约定量相差 989 吨，缺逐单签收记录。'),
        ('签约日和事后披露日相差很远','天力采购签约日前后各五笔现货均价上涨\n3.23%，问询披露日前后却下跌 4.88%。')])
    ax=j.axis(f,[.18,.246,.411,.31])
    rows=[(0,9500,BLUE,'9,500 吨'),(1,z['annual'][0]['fixed_t'],GREEN,'2020 年    6,470.3'),
          (1,z['annual'][1]['fixed_t'],ORANGE,'2,040.7')]
    for i,(y,v,col,label) in enumerate(rows):
        left=0 if i<2 else rows[1][1]
        ax.barh(y,v,height=.49,left=left,color=col)
        ax.text(left+v/2,y,label,color='white',ha='center',va='center',weight='bold',fontsize=11.5)
    ax.set(yticks=[0,1],yticklabels=['2020 年约定','两年同类入库'],xlim=(0,10000),ylim=(1.6,-.55))
    ax.grid(axis='x',color=j.LINE)
    ax.text(7491,1.45,'2021 年',ha='center',color=ORANGE,fontsize=11)
    foot(f,'两行分别来自合同表和年度采购表，未分配到各批次。')
    return f


def signals(d):
    z=d['results']['narrow_all']
    f=page(4,'下游信息    /    行业月报','订单描述与产量预期同向，额外信息仍难确认',
        '在 35 期月报中，磷酸铁锂板块有 7 期明确提及订单增加、2 期提及减少。其中 8 期可同时核对碳酸锂预期和初报。',
        '来源    45d  月报文本复核    /    2022 年 11 月至 2025 年 9 月。按原文事后分类，涉及部分客户的描述也保留。',
        '订单增加组减去减少组，产量环比均值差（百分点）',[
        ('只比较同一批月份','六期订单增加、两期减少。比较同刊对下月\n的预期与随后发布的同月实际产量初报。'),
        ('两组预期误差的差异不稳定','两组初报差低于预期差。逐次去掉任一期，\n误差差值在 −6.00 至 +1.48 个百分点之间。'),
        ('还缺少企业级签约数量','剔除一季度后只剩一期订单减少。未提到\n订单的月份不能算作零订单。')])
    v=[z[k]['gap'] for k in ('plan','paired_realized','next_error')]
    horizontal(f,['同刊预期','随后初报','初报减预期'],v,[BLUE,GREEN,ORANGE],(-6,17),[-5,0,5,10,15],'+.2f',left=.164)
    foot(f,'预期差加上误差差值等于初报差。数字保留两位小数。')
    return f


def national(e):
    t=e['studies'][0]
    f=page(5,'全国对照    /    产量归属','要消除价量正相关，至少一个月须扣出 10.99%',
        '按月从全国总产量中扣出客户指令生产的部分。若每月扣除相同比例，其余产量的对数增速完全不变。',
        '来源    45e  产量归属核算    /    2022 年 11 月至 2025 年 9 月，共 34 次变化。未限制生产路线，允许事后选择月份。',
        '达到不同目标所需的最小月度峰值占比',[
        ('门槛对应至少一个月','实测价量同期相关约为 +0.412。把协方差降\n至零，逐次剔除一个月后门槛为 8.71% 至 11.71%。'),
        ('再要求接近 R7 的动态关系','分别取同期、价格领先、产量领先一期的\n价量协方差，各自除以价格变化方差。'),
        ('三个比值都匹配，门槛更高','34.31% 对应三个比值同时匹配。逐月真实\n货权未知，企业个案不能替代全国份额。')])
    v=[100*t['tests'][0][k]['peak'] for k in TARGETS]
    horizontal(f,['消除同期正相关','匹配 R7 同期比值','匹配 R7 三个比值'],v,
               [GREEN,BLUE,j.NAVY],(0,45),[0,10,20,30,40],'.2f',left=.207)
    foot(f,'单位为当月总产量的百分比。三个比值与相关系数口径不同。')
    return f


def partition(f):
    z=grid(f)
    fig=page(6,'全国对照    /    库存期限','客户存货能留多久，决定库存能否分得开',
        '把冶炼厂调查库存分为可另售、已排给客户的卖方存货和客户自有货。下表固定一组条件，改变两类货物的期限。',
        '来源    45f  库存分配检验    /    2023 年 7 月至 2025 年 9 月。未设外部流入或跨厂转移，未观察具体订单的实际期限。',
        '客户指令产量占当月总产量的最低峰值',[
        ('固定本页的比较条件','取月末前最近调查，存续率 99%。可另售量\n上限取 R7 路径峰值的比例，即月产量的 7.84%。'),
        ('期限放宽后，所需比例下降','不另列卖方待交货时，客户最多存两个月，\n峰值至少 59.40%。延至三个月降为 37.45%。'),
        ('仅在这些假设下成立','要求剩余产量调整与价格变化协方差非正。\n这里用产量差除以上月总产量，与上页不同。')])
    cols=['1 个月','2 个月','3 个月','6 个月','不设上限']
    ax=j.axis(fig,[.165,.231,.439,.302])
    for i in range(3):
        for k,l in enumerate(LIFE):
            value=z[i,l]
            col=j.NAVY if value is None else j.plt.cm.GnBu(.13+value*1.24)
            ax.add_patch(j.Rectangle((k-.5,i-.5),1,1,color=col,ec='white',lw=2,fill=True))
            ax.text(k,i,'不可行' if value is None else f'{value:.2%}',ha='center',va='center',weight='bold',
                    fontsize=11.7,color='white' if value is None or value>.42 else j.NAVY)
    ax.set(xlim=(-.5,4.5),ylim=(2.5,-.5),xticks=range(5),xticklabels=cols,
           yticks=range(3),yticklabels=['无另列待交货','卖方限 1 个月','卖方限 2 个月'])
    ax.xaxis.tick_top()
    foot(fig,'列为客户货最长持有期，行为卖方待交货期限。深蓝格无可行分配。')
    return fig


def figures(stream,values):
    with warnings.catch_warnings(),j.PdfPages(stream) as pdf:
        warnings.filterwarnings('error',message='Glyph .*')
        for make,entry in zip((production,title,contracts,signals,national,partition),values,strict=True):
            f=make(entry)
            try:
                f.canvas.draw()
                renderer=f.canvas.get_renderer()
                for tag in f.texts:
                    box=tag.get_window_extent(renderer).transformed(f.transFigure.inverted())
                    require(box.x1<.985 and box.x0>.02,'Figure margin '+tag.get_text())
                pdf.savefig(f)
            finally:
                j.plt.close(f)


def workbook(stream,values):
    a,b,c,d,e,f=values
    book=j.Workbook()
    book.remove(book.active)
    lengths={}
    def add(name,summary,heads,records,pct=(),long=()):
        ws=book.create_sheet(name)
        ws.sheet_view.showGridLines=False
        ws.sheet_view.zoomScale=90
        labels=heads.split()
        ws.append([name+'    /    碳酸锂期现价格形成机制研究'])
        ws.append([summary])
        ws.append(labels)
        for row in records:
            require(len(row)==len(labels),'Row width '+name)
            ws.append(row)
        lengths[name]=ws.max_row
        for i in (1,2):
            ws.merge_cells(start_row=i,start_column=1,end_row=i,end_column=len(labels))
        for i,col in enumerate(labels,1):
            ws.column_dimensions[j.get_column_letter(i)].width=max(17,2*len(col)+4,32 if i in long else 0)
        for i,row in enumerate(ws.iter_rows(),1):
            ws.row_dimensions[i].height=[32,44,31][i-1] if i<=3 else 29
            for k,cell in enumerate(row,1):
                bg={1:j.NAVY,2:j.PALE,3:GREEN}.get(i,'#F1F6F7' if i%2==0 else '#FFFFFF')
                cell.fill=j.PatternFill('solid',fgColor=bg[1:])
                cell.font=j.Font(name='Microsoft YaHei',size=14 if i==1 else 10.5,
                                 color='FFFFFF' if i in (1,3) else j.INK[1:],bold=i in (1,3))
                cell.alignment=j.Alignment(vertical='center',indent=1,wrap_text=True)
                if i>3 and isinstance(cell.value,float):
                    cell.number_format='0.00%' if k in pct else '#,##0.0000'
        ws.auto_filter.ref='A3:'+j.get_column_letter(len(labels))+str(ws.max_row)
        ws.freeze_panes='B4'
        ws.sheet_properties.pageSetUpPr.fitToPage=True
        ws.page_setup.orientation='landscape'
        ws.page_setup.fitToWidth=1
        ws.page_setup.fitToHeight=0
        ws.print_title_rows='1:3'
        return ws
    add('阅读顺序','六页图册对应的数表。企业与全国分别列示，证据文件及校验值见末表。','页码 主题 核对表 关键口径',[
        [1,'吉锐受托加工','吉锐产销、吉锐扩产','产销差额有验收和归属差异'],
        [2,'东拓优先交货','东拓月度、交付约束','样本外案例，采用原交期'],
        [3,'固定价格合同','六笔长单、年度入库、现货窗口','不得按公司汇总推逐单交货'],
        [4,'下游订单变化','描述分组','下游描述没有吨位信息'],
        [5,'全国价量关系','产量门槛、比值核对','占比为月度峰值的下界'],
        [6,'库存分配','库存条件','约束不等同于观察到的货权']],long=(2,3,4))
    add('吉锐产销','各项为产量减同口径披露销量，吨。2023H1 为上半年。','报告期 自产差额 受托差额 合计差额 受托产量占比 自产合计异号',
        [[k,z['own'],z['toll'],z['total'],z['toll_weight'],'是' if z['opposite'] else '否'] for k,z in a['gaps'].items()],(5,))
    z=a['expansion']
    add('吉锐扩产','2022 年相对 2021 年。自产均价只对应自产产品。','增产吨 自产增量吨 受托增量吨 受托增量占比 自产增速 合计增速 自产均价增速',
        [[z[k] for k in ('delta','own','toll','toll_increment','own_growth','total_growth','price_growth')]],(4,5,6,7))
    add('东拓月度','数据在全国样本外，单位为吨。委外验收归东拓，不在两厂重复计算。','月份 本厂产能 本厂产量 委外验收 已签量 总验收 自产验收',
        [[k]+[x[q] for q in ('capacity','produced','toll','orders','accepted','own_accepted')]
         for k,x in zip(b['month_order'],b['data']['months'],strict=True)])
    t=b['statistics']
    add('交付约束','2025 年 11 月末，仅按 B1 原计划 11 至 12 月需交 1,200 吨。验收代替观察到的交付。','自产结余 B1最多已验收 至少还需 十二月最多新增 优先预留 可另售 仍缺',
        [[t['nov_own_unaccepted_t'],t['nov_b1_acceptance_outer_t'][1],t['nov_b1_remaining_min_t'],t['dec_new_ceiling_t'],
          *[t['nov_b1_priority'][k] for k in ['held_t','free_t','still_short_t']]]])
    z=c['procurement']
    add('六笔长单','单价按合同金额除以吨数。履行状态截至 2021 年末，未拆分发货批次。','签约月 供应商 签约主体 约定吨 合同万元 折算元每吨 状态 申报稿序号',
        [[x[k] for k in ('signed','seller','buyer','tonnes','amount_10k','unit_cny','status','row')] for x in z['contracts']],long=(2,3))
    add('年度入库','同类入库按公司汇总，成本变动采用企业按市场报价重算的情景。','年度 采购量吨 固定价长单吨 固定价占比 重算增加万元',
        [[x[k] for k in ('year','actual_t','fixed_t','fixed_share','repricing_wan')] for x in z['annual']],(4,))
    add('现货窗口','跳过当日，各取前后若干次报价的均值算变化。五矿只知发单月，前后跨过整月。天齐与雅化没有月度订单量。','事项 交易前后1笔 交易前后5笔 交易前后10笔 归档前后1笔 归档前后5笔 归档前后10笔',
        [[CASES[k]]+[x[p+s]/100 for p in ('transaction','archive') for s in ('_1','','_10')] for k,x in c['timing']['archive_vs_transaction'].items()],range(2,8))
    desc={'narrow':'仅方向','broad':'含高低水平','conservative':'仅整体市场'}
    add('描述分组','强组减弱组，产量环比差用百分点，价格用对数变动乘百。逐次删除一期的范围不代表置信区间。','分类 样本 指标 强组期数 弱组期数 均值差 单删最低 单删最高',
        [[desc[k.split('_')[0]],'全样本' if k.endswith('all') else '剔除一季度',LANG[m],
          x['high'],x['low'],x['gap'],*(x['leave'] or [None,None])] for k,z in d['results'].items() for m,x in z.items()],long=(3,))
    add('产量门槛','各窗止于 2025 年 9 月。报告至少一个月需达到的峰值下界，空值表示无法匹配。','起始月 变化数 来源约束 目标 可行 峰值占比',
        [[z['start'],z['n'],ROUTES[x['route']],label,'是' if x[k]['feasible'] else '否',x[k]['peak']]
         for z in e['studies'] for x in z['tests'] for k,label in TARGETS.items()],(6,),(4,))
    add('比值核对','实测相关与协方差比值严格分开。三个比值均以价格变化方差为分母。逐次删除一期针对方向门槛。','变化数 实测相关 实测同期 价格领先 产量领先 R7同期 R7价格领先 R7产量领先 单删最低 单删最高 日历调整',
        [[z['n'],z['corr'],*z['beta'],*z['target'],*z['leave'],z['calendar']] for z in e['studies']],(9,10,11))
    add('库存条件','倍数为零时最小化可另售库存占月产量峰值。1 或 2 倍时用 R7 峰值限定可另售量，最小化客户指令产量占比峰值。分母均为月总产量。','编号 调查日期 存续率 卖方交期 客户最长持有 协方差非正 上限倍数 可行 峰值对象 最低峰值 R7参考',
        [[x['case'],'月末前' if x['date']=='prior' else '最接近月末',x['a'],x['reserved'] or '不另列',
          x['life'] or '不设上限','是' if x['sign'] else '否',x['multiple'],'是' if x['ok'] else '否',
          '客户指令产量' if x['multiple'] else '可另售库存',x['value'],f['cap']] for x in f['checks']],(3,10,11))
    ws=add('文件核验','相对仓库 docs/validation，SHA256 按换行符统一为 LF 后计算。','图册页 验收摘要文件 SHA256',
        [[i,p.name,digest(p,True)] for i,p in enumerate(FILES,1)])
    ws.column_dimensions['B'].width=58
    ws.column_dimensions['C'].width=90
    book.save(stream)
    check=j.load_workbook(stream)
    require({t.title:t.max_row for t in check}==lengths and check['库存条件'].max_row==363,'Workbook shape')
    close(check['交付约束']['G4'].value,49.6)
    close(check['产量门槛']['F4'].value,e['studies'][0]['sign'])
    check.close()


def run(out):
    values=data()
    pdf,xlsx=BytesIO(),BytesIO()
    figures(pdf,values)
    workbook(xlsx,values)
    pages=j.PdfReader(pdf).pages
    require(len(pages)==6 and all(len(p.extract_text())>140 for p in pages),'PDF text')
    dest=private_directory(out)
    for name,buffer in [(PDF,pdf),(BOOK,xlsx)]:
        with (dest/name).open('xb') as fp:
            fp.write(buffer.getvalue())
        print(name,digest(dest/name))


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('--out',type=Path,required=True)
    run(cli.parse_args().out)
