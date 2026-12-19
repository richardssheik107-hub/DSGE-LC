"""Build a private Chinese diagnostic review and workbook from checked aggregates and local extracts."""
import argparse
from pathlib import Path
from openpyxl import Workbook,load_workbook
import numpy as np

from . import joint_summary as j,pq_vintages as stock,pq_certificate as cert
from .record import (VERIFY,digest,read,rows,require,write_json,fingerprints,private_directory)

KEYS=['pq_routes','pq_grid','pq_lag','pq_certificate','pq_vintages','carry_gap','open_stock','learnability']
REF={k:VERIFY/f'lc_evidence_{k}_20261219.json' for k in KEYS}
TEAL=j.TEAL
ORANGE=j.ORANGE
NAVY=j.NAVY
INK=j.INK
note=j.note


def page(index,chapter,headline,caption,foot):
    return j.page(index,chapter,headline,caption,foot,6)


def bars(fig,title,labels,v,x=.189,width=.357,fmt='{:+.3f}',pos=TEAL):
    a=j.frame(fig,[x,.202,width,.449],title)
    a.grid(False)
    a.axvline(0,lw=.75,color='#BBC9D6')
    low=min(0.,min(v))
    high=max(v)
    d=max(high-low,.001)
    a.set_xlim(low-.21*d if low<0 else -.01*d,high+.25*d)
    a.set_xticks([])
    for i,y in enumerate(v):
        a.barh(i,y,height=.52,color=pos if y>=0 else ORANGE)
        a.text(y+(.028 if y>=0 else -.028)*d,i,(f'{y:+.4f}' if 0<abs(y)<.0005 else fmt.format(y)),color=INK,
               fontsize=11,va='center',ha='left' if y>=0 else 'right')
    a.set_yticks(range(len(v)),labels)
    a.invert_yaxis()
    for s in a.spines.values():
        s.set_visible(False)


def pictures(m,path):
    rt=m['pq_routes']
    gr=m['pq_grid']
    cr=m['carry_gap']['pooled']
    op=m['open_stock']['grid']
    ids=m['learnability']['panels']
    def route(k):
        return next(r['contribution'] for r in rt['summary'] if r['case']=='book_main' and r['part']==k)
    def narr(f,items):
        j.narrative(f,items,x=.587,y=.658,spacing=.178)
    with j.PdfPages(path,metadata={'Title':'价量关系、可售库存与识别','Author':'DSGE-LC'}) as pdf:
        f=page(1,'01   /   价量差距','相同的月度比较，模型为何更常出现价涨量减？',
            '2022 年 11 月至 2025 年 9 月，真实价量变化相关为 +0.412。冻结政策下，2,048 条路径的相关中位数为 −0.397。',
            '图中为原一阶解后三十五个月的协方差贡献，统一除以产量变化的预期样本方差。与上方的相关系数口径不同。')
        b=gr['base'][1]
        bars(f,'对价量协方差比的贡献',['需求权重','经营投入','建设投入','抵押要求','合计'],
             [b['d_term'],b['m_term'],b['j_term'],0.,b['R']],.155,.39)
        narr(f,[('需求增强，价量同时升高','下游提高当期灵活耗用，\n新采购承诺又影响下个月。'),
                ('两项投入合计拉低价量关系','成本增加使企业减产，建设变贵\n会通过开工减少影响未来供给。'),
                ('同样涨价，方向因来源而异','当前合成设定中，成本和建设的\n负贡献合计超过需求的正贡献。')])
        j.save(pdf,f)
        f=page(2,'02   /   真实工艺','实际同向变化主要出现在开工率上',
            '2023 年 1 月至 2025 年 9 月有完整工艺资料，32 次月度变化的价量相关为 +0.422。各项使用同一个分母。',
            '产量按锂辉石、锂云母、盐湖、回收拆分。用产量除以开工率得到隐含基数，受统计调整和取整影响。')
        bars(f,'对相关系数的加总贡献',['锂辉石开工','锂云母开工','盐湖开工','隐含基数','回收','版本差额'],
             [route(k) for k in ['sc_use','mica_use','salt_use','sum_base','recycle','unallocated']],.173,.365)
        narr(f,[('三条路线的开工合计 +0.402','每个开工率允许上下浮动半个\n百分点，合计仍在 +0.340 以上。'),
                ('主导路线有变化','前 16 次变化中锂云母贡献较多，\n后 16 次中锂辉石贡献更大。'),
                ('不能靠总产量判断某条线','2025 年 8 月，锂辉石增量抵消了\n部分矿山停产造成的云母减量。')])
        j.save(pdf,f)
        f=page(3,'03   /   动态核验','提高调产成本能改变符号，但时序仍有差距',
            '每组重新求局部一阶解。其余设置固定，横轴为合成调产成本系数。虚线标示实际相关系数。',
            '18 组为敏感性检查。三条曲线分别给定生产负荷成本的幂次参数。原模型调产系数 0.15，幂次参数 2。')
        a=j.frame(f,[.102,.218,.417,.422],'价量相关方向与强度')
        for nu,col in [(1,TEAL),(2,NAVY),(3,ORANGE)]:
            values=[r for r in gr['rows'] if r['nu']==nu and r['hi']==35]
            a.plot([r['adj'] for r in values],[r['rho'] for r in values],'-o',ms=4,lw=1.8,color=col,label='幂次 '+str(nu))
        a.axhline(0,color='#7E8C98',lw=.7)
        a.axhline(rt['primary']['corr'],color=TEAL,lw=1.5,ls='--')
        a.legend(loc='lower right',frameon=False,fontsize=10)
        a.set(ylim=(-.55,.51),xticks=[0,.6,1.5,3,4.5,6])
        narr(f,[('调产摩擦改变价量关系','在所查网格中，调产系数提高到 3\n时，三组相关方向均已转正。'),
                ('同时核对前后两个月','放宽冲击之间的相关性可以匹配\n当月统计，却难以重现跨月关系。'),
                ('下一项检验','同一条线的排产日、开工、原料\n领用和成品交货应分月记录。')])
        j.save(pdf,f)
        f=page(4,'04   /   跨期留货','即使免除仓费和损耗，原路径仍不鼓励留货',
            '先固定原政策下的价格，再对每个状态计算多存一单位的净成本。正值表示当期出售更有利。',
            '253,593 次状态检查。各行取自己的最小值，不能跨行相减作贡献分解。静态费用筛查未重解价格。')
        bars(f,'最小持有净成本 / 当期现货价',['原三项成本','只留仓费','只留损耗','只留融资'],
             [cr['frictions'][k]['min_relative'] for k in ['storage+loss+funding','storage','loss','funding']],.171,.363,'{:.3%}')
        narr(f,[('求解器预先选定零库存分支','随后在原始方程中逐点检查企业\n多留一单位货是否划算。'),
                ('原升水仍低于进入门槛','最大期货升水为 0.72%。同状态下\n距离持货门槛最少还差 4.88 个百分点。'),
                ('现实库存有多种用途','待交付订单和保证履约的备货都\n可能有价值，不能全部按套利解释。')])
        j.save(pdf,f)
        f=page(5,'05   /   期初存量','企业若已有一批可卖的货，当月会少生产',
            '把期初存货作为给定禀赋。本期将其卖完，同时重新求解工资、产量、价格与资产选择，后续使用同一套冻结政策。',
            '仅画中心起点通过当期与全部一级后继的网格。横轴为损耗前期初数量占锚点月产量的百分比，纵轴相对于零库存对照。')
        a=j.frame(f,[.104,.222,.416,.409],'中心起点的相对变化（%）')
        sel=[r for r in op if r['draw'] is None and r['passed']]
        for key,color,title in [('Q',ORANGE,'新产量'),('P',TEAL,'现货'),('F',NAVY,'期货')]:
            a.plot([r['ratio']*100 for r in sel],[r['d'+key]/sel[0][key]*100 for r in sel],
                  '-o',lw=1.9,ms=3.3,color=color,label=title)
        a.legend(loc='lower left',frameon=False,fontsize=10)
        narr(f,[('中心起点带入 5% 存量','当期产量下降 3.90%，现货下降\n1.53%，期货小幅上升 0.15%。'),
                ('每 100 单位存续货物','约 79 单位替代新增生产，\n约 21 单位用于额外灵活耗用。'),
                ('状态不同，边界也不同','正库存起点中 31 / 47 通过。更大\n起点有些后继超差，保留全部案例。')])
        j.save(pdf,f)
        f=page(6,'06   /   参数识别','同线成本记录能更好地区分两种成本冲击幅度',
            '在已知合成真值的实验中，两种设定的代理成本变化完全相同。检查新增资料能否帮助选对设定。',
            '第一组二选一，4,096 套配对模拟。正确率只适用于指定的参数点和测量误差。间隔三个月取一次成本水平，不是季度均值。')
        bars(f,'选对成本组合的比例',['现有口径','补齐四个月','增加 35 个月','同线 11 次','同线 35 次'],
             [ids[k]['pairs'][0]['balanced'] for k in ['status','repair','wait35','cost_quarterly','cost_monthly']],.18,.35,'{:.1%}')
        narr(f,[('成本的优先资料','先找同一条线的生产量、实际领料、\n能源支出和计价月。'),
                ('需求还要看订单','分开签约、投料和交货日期。按月\n统计本月新签、下月交付的数量。'),
                ('先保留尚未识别的部分','缺少自由可售存量和持货条件时，\n不从零库存路径估仓储参数。')])
        j.save(pdf,f)


def workbook(m,home,path):
    from openpyxl import load_workbook,Workbook
    book=Workbook()
    book.remove(book.active)
    def tab(k,text,header,widths,data):
        j.sheet(book,k,text,header,widths,data,freeze=1)
    st=m['pq_vintages']['series']
    tab('库存版本','来源分列。非同一调查日期或统计范围，禁止连成一条时间序列。',['版本','首月','末月','总月数','另有资料的缺月','原表重合','重合最大差（吨）','分项最大加总差（吨）'],
        [23,15,15,13,21,15,24,29],[[x[v] for v in ['key','start','end','n','months_without_primary','overlap','max_gap_t','closure_t']] for x in st])
    loc=home/'库存异版'
    for key in ['september','december','late']:
        filename=key+'.csv'
        series=rows(loc/filename,read(REF['pq_vintages'])['local_sha256'][filename])
        sub=key=='september'
        fields=['total','mill','down']+([] if sub else ['other'])+(['battery'] if key=='december' else [])
        tab({'september':'早期两项','december':'四项口径','late':'三项口径'}[key],
            '五矿期货。每行单位为吨。'+('按分项交叉核对推定原表以万吨计，乘一万。' if sub else '排除预测列。'),
            ['月份','总量','冶炼厂','下游' if sub else '正极']+([] if sub else ['其他'])+(['电池'] if key=='december' else []),
            [18]+[20]*len(fields),[[z['month']]+[round(float(z[f])*(10000 if sub else 1)) for f in fields] for z in series])
    tab('工艺贡献','各项均使用全国价格与产量的共同分母。分项与分项内拆解不能重复相加。',['窗口','工艺或分项','相邻变动','相关贡献','取整下界','取整上界'],
        [31,25,15,18,18,18],[[r[k] for k in ('case','part','n','contribution','low','high')] for r in m['pq_routes']['summary']])
    tab('时序检验','固定一阶载荷。双向领先矩用同一个窗口中心化。',['调产系数','负荷幂次','预热月数','同期相关','价格自相关矩','产量自相关矩','价格领先','产量领先'],
        [15]*8,[list(r.values()) for r in m['pq_lag']['ordinary']])
    tab('最小偏差','各组是局部载荷下的误差上下界，不是拟合估计。independent 独立，signs 共尺度两点核，free 同月任意半正定。',['调产系数','负荷幂次','预热月数','目标数','混合方案','下界','上界','迭代'],
        [14]*4+[22,23,23,13],[[r[k] for k in ('adj','nu','lo','n','mode','lower','hi','steps')] for r in m['pq_lag']['distances']])
    tab('期初存货','期初比例相对锚月产量。变化量为模型水平差。通过要求当期和一级后继均通过。空白起点为中心。',['起点编号','期初比例','当期通过','后继失败','通过','现货变化','新产量变化','期货变化','替代比例','库存缺口','最大原始残差'],
        [15]*5+[20]*6,[[r['draw'],r['ratio'],r['current'],r['successors']['failed'],r['passed'],r['dP'],r['dQ'],r['dF'],r['crowdout'],r['E24'],max(r['raw'],r['successors']['peak'])] for r in m['open_stock']['grid']])
    tab('参数辨别','每个方案第一、二组各 4096 套冲击和测量误差。正确率以小数表示。',['方案','月份','第一组','模拟标准误','第二组','模拟标准误'],[30,14,20,20,20,20],
        [[key,p['horizon']]+[a[u] for a in p['pairs'] for u in ('balanced','se')] for key,p in m['learnability']['panels'].items()])
    tab('原件导航','七份工艺和早期库存资料，逐月数值仅留本地。',['代号','机构','报告日','题名','页码','口径','网址','SHA256'],[15,21,18,48,14,62,65,74],
        [[r[k] for k in ('key','institution','issue','title')]+[str(r['pages']),r['measure'],r['url'],r['sha256']] for r in read(stock.REG)['originals']])
    book.save(path)
    book.close()
    wb=load_workbook(path,read_only=True)
    counts={s.title:s.max_row-3 for s in wb}
    wb.close()
    require(list(counts.values())==[4,27,10,12,84,36,216,52,12,7],'Workbook')
    return counts


def run(home,out):
    out=private_directory(out)
    m={k:read(p)['summary'] for k,p in REF.items()}
    for p in REF.values():
        x=read(p)
        require(all(digest(j.ROOT/k,True)==v for k,v in x['sha256_lf'].items()),'Receipt sources')
    p=out/'01_价量库存与识别.pdf'
    w=out/'02_跨期检验与库存版本.xlsx'
    pictures(m,p)
    tabs=workbook(m,home,w)
    write_json(out/'audit.json',dict(sha256_lf=fingerprints([*REF.values(),Path(__file__),Path(j.__file__)]),
                   files={f.name:digest(f) for f in [p,w]},workbook=tabs))
    print(tabs)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    for k in ('home','out'):
        cli.add_argument('--'+k,type=Path,required=True)
    a=cli.parse_args()
    run(a.home,a.out)
