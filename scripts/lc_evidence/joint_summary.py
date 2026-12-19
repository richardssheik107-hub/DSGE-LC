"""Regenerate private inspection workbook and a compact visual review from checked tables."""
import argparse
from pathlib import Path

import numpy as np
from openpyxl import Workbook,load_workbook

from . import price_clock as timing
from .dispatch_book import sheet as format_sheet
from .dispatch_figures import plt,Line2D,PdfPages,note,NAVY,BLUE,TEAL,ORANGE,INK,GRAY
from .record import (ROOT,VERIFY,digest,rows,read,private_directory,require,write_json,fingerprints)

BOOK='01_逐式核验与数据台账.xlsx'
PDF='02_真实数据和模型的距离.pdf'
CODES=['equation_map','price_clock','price_masks','price_window','price_sample','price_output',
       'region','scale_cost','scale_paths','joint_feed','joint_dates','lop','feed_window','bill_check',
       'site_verify','info_test','settle_test','march_quote']
RECEIPTS={k:VERIFY/f'lc_evidence_{k}_20261219.json' for k in CODES}
ORIGINS={'bill_check':'成本与领料','feed_window':'下游工序','march_quote':'报价核验','lop':'装置'}
REGISTRY={k:ROOT/f'references/lc_evidence_{k}_20261219.json' for k in ORIGINS}
FILES=[*RECEIPTS.values(),*REGISTRY.values(),Path(__file__).resolve()]
DEC='0.000000;-0.000000;0.000000'
VOLUME='#,##0.00;-#,##0.00;0'
PERCENT='0.0%;-0.0%;0.0%'
TINY='0.0000E+00;-0.0000E+00;0'
SLATE='#587286'
GOLD='#AD682B'


def sheet(book,title,caption,header,widths,body,numbers=None,freeze=1):
    format_sheet(book,title,caption,header,widths,list(body),TEAL[1:],freeze)
    ws=book.worksheets[-1]
    ws['A1']='碳酸锂期现价格形成机制研究    /    '+title
    for i,fmt in (numbers or {}).items():
        for column in ws.iter_cols(min_col=i,max_col=i,min_row=4):
            for cell in column:
                cell.number_format=fmt
    return ws


def num(x):
    return None if x=='' or x is None else float(x)


def load(base,batch):
    proof={k:read(v) for k,v in RECEIPTS.items()}
    timing.validate(proof['price_clock'])
    data={'meta':proof,'months':timing.po.sp.sc.panel(base)}
    for key,name,file,folder in [
            ('support','equation_map','support','逐月对照_复核版'),
            ('cells','equation_map','observations','逐月对照_复核版'),
            ('by_eq','equation_map','months','逐月对照_复核版'),
            ('rates','price_window','windows','价量_终审/价量历史'),
            ('floor','joint_dates','minimum','库存倒算_兼容复验'),
            ('bars','joint_dates','quotes','库存倒算_兼容复验'),
            ('spot','march_quote','spot','报价/复核表')]:
        tab=file+'.csv'
        data[key]=rows(batch/folder/tab,proof[name]['local_sha256'][tab])
    ref=proof['joint_feed']['scope']['primary']
    data['stock']=[r for r in data['floor'] if all(str(v)==r[k] for k,v in ref.items() if k in r)]
    data['envelope']={r['month']:float(r['ratio']) for r in data['bars']
                      if r['dates']=='survey' and r['method']=='benchmark'}
    require(len(data['stock'])==54 and len(data['envelope'])==21,'Stock/calendar')
    return data


def sources():
    x=[]
    for k,desc in ORIGINS.items():
        for code,v in read(REGISTRY[k])['sources'].items():
            def pick(fields):
                return next((v[z] for z in fields if v.get(z)),'')
            x.append([desc,code,str(pick(['title','item','role'])),str(pick(['dated','date','posted'])),
                      str(pick(['frequency','basis','use','print'])),str(pick(['units','unit'])),
                      str(pick(['utc','received_utc','pulled','access'])),v['sha256'],v['url']])
    return x


def workbook(data,path):
    book=Workbook()
    book.remove(book.active)
    summary=data['meta']
    eq=summary['equation_map']['summary']
    items=[
        [1,'变量和口径','40 条关系，35 个月逐条标记。21 个合约月中 5 个兼有首报绝对量和投入连续变化。','分开当时可见与事后汇总。','逐式对照、逐月线索、信息日期'],
        [2,'物量和价格','在制品和可交易库存分开后，封闭供给在 2024 年春季仍与部分期现报价冲突。','核对到货、融资、交割与实际投料日。','库存要求、四日报价、原件索引'],
        [3,'企业决策','两套施工服务方案都需要各自的稳态价格。直接移用会出现可获利的偏离。','需要分线施工人时，不能用披露进度代替。','报告 32h'],
        [4,'数值求解','冻结 B 政策。253,593 次检查通过，合成环境中库存为零。','只覆盖检查过的参数、起点和路径。','政策检验'],
        [5,'可估范围','投入连续变化 27 次中有 23 次超出合成上限，持续性恢复仍不稳定。','不进入真实结构参数估计。','成本边界、报告 32e'],
        [6,'真实对照','后期实际价量变化相关 +0.412，模拟中位数 −0.397。九次历史预测中期货只赢四次。','分时段、分版本核实，不能声称稳定优势。','价量核验、窗口变化、报告 32d'],
        [7,'机制解释','原始条件、样本指标和机制响应分开。','不据此给出某一年的冲击份额。','另见配对试验']]
    sheet(book,'阅读顺序','本机复核用。空白代表缺记录或不适用。各组资料存在重复原件，按哈希去重。资料来源及 SHA256 在末两表。',['步骤','检查内容','目前能说明什么','未解决的问题','查看位置'],[10,20,60,44,33],items)
    for i in range(4,11):
        book.worksheets[0].row_dimensions[i].height=68
    sheet(book,'逐式对照','E01—E40 逐式列示。线索月数仅统计指定字段是否同时出现，不能理解为通过的方程个数。',['编号','方程','实际要找的量','证据','联合表字段','线索月数','核验动作','待确认'],[10,36,29,11,28,13,37,37],
          [[r[k] for k in ['id','title','variable','kind','fields','n','use','gap']] for r in eq['equations']])
    sheet(book,'逐月线索','按方程编号和月份筛选。没有同口径月度代理时保留“无直接月指标”。',
          ['编号','月份','变量','状态','有记录字段','缺项字段','剩余问题'],[10,14,32,19,40,35,39],
          [[r[k] for k in ['id','month','variable','observation','observed','missing','remaining']] for r in data['by_eq']],freeze=2)
    sheet(book,'信息日期','基差为结算价减同日现货。部分来源最晚日不能证明其他分项也已可见。首报为事后检验目标。',['月份','合约','主报价日','基差 元/吨','产量首报时间','首报 吨','环比 %','后报减首报 吨','工艺版本','来源日','库存调查','CPI发布','成本部分日期','缺少分项','首报链接'],[13,13,17,17,23,16,12,19,18,17,17,17,17,23,52],
          [[r['month'],r['contract'],r['quote_date'],num(r['price_basis']),r['release'],num(r['first_t']),num(r['first_mom_pct']),num(r['revision_t']),r['report'],r['report_date'],r['survey'],r['cpi_release'],r['last_known_cost_source'],r['missing'],r['first_url']] for r in data['support']],{4:VOLUME,6:VOLUME,7:VOLUME,8:VOLUME},2)
    sheet(book,'月度底表','价格均为元/吨。全国及工艺产量、库存和净进口为吨。各版本分开，报价日口径与调查日口径另表。',['月份','月均现货','全国底表','后报产量','锂辉石产量','开工率 %','名义五项投入','平减后投入','同日现货','期货收盘','期货结算','调查库存','净进口','磷酸铁锂产量'],[14]+[18]*13,[[r['month']]+[num(r[k]) for k in ('monthly_spot','book_t','later_t','sc_t','sc_pct','cost','real_cost','spot','close','settle','stock_t','net_t','lfp_t')] for r in data['months']],{k:VOLUME for k in range(2,15)})
    line=[]
    for r in data['stock']:
        v=data['envelope'].get(r['t'])
        force=bool(v and .99*v<1)
        line.append([r['t'],'低端' if r['intensity']=='low' else '高端',num(r['cap']),num(r['minimum']),
                     num(r['work']),v,'无法配对' if not v else ('要求为零' if force else '未排除'),
                     '冲突' if force and num(r['minimum'])>1.e-6 else ('未查价格' if not v else '未发现')])
    sheet(book,'库存要求','封闭供给、均匀完工、允许提前投料、库存存续率 0.99。倒推最低需求可以超过调查上界，表示假设有矛盾。',['月份','单位料耗','调查上限 吨','最低可交易 吨','预投下期 吨','期货上界/现货','价格筛查','两边矛盾'],[15,14,20,20,20,21,17,19],line,{3:VOLUME,4:VOLUME,5:VOLUME,6:DEC})
    sheet(book,'四日报价','电池级报价区间、日评发布时刻和独立报价。日评发布不等于同一时刻成交。',['日期','日评时刻','电池级低端','电池级高端','中点','富宝转述报价','工业级低端'],[17,26,21,21,21,22,21],[[r['day'],r['article']]+[num(r[k]) for k in ['lower','upper','midpoint','fubao','industrial_low']] for r in data['spot']],{i:VOLUME for i in range(3,8)})
    views={'fixed_full':'全期，仅单位换算','fixed_common':'共同日期，仅单位换算','trend':'任意趋势','spot_mix':'当期和滞后现货价','trend_mix':'趋势及价格联动'}
    label={'ore':'矿石','basket':'五项合计','other':'其余四项'}
    sheet(book,'成本边界','每行是使最坏月份对数偏差最小的条件界限。连续下界仅作放宽，原冲击分布只含正负两点。',['范围','计量假设','观察月数','连续下界','两点可行上界','任意少看一月最小下界','对偶核验误差'],[17,32,14,17,20,30,23],
           [[label[r['level']],views[r['lens']],r['n'],r['floor'],r['ceiling'],r['minimum_omitting_one'],r['lp_gap']] for r in summary['scale_cost']['metrics']['summary']],{4:DEC,5:DEC,6:DEC,7:TINY})
    names={'real_price':'实际月均价','nominal_price':'名义月均价','national':'全国产量','alternative':'替代产量','spodumene':'锂辉石产量','release':'首报环比','futures':'结算价对数基差','cost':'五项投入','close_basis':'收盘价对数基差'}
    category={'sd':'标准差','correlation':'相关系数','acf1':'一阶相关','same_sign':'同向比例'}
    sheet(book,'价量核验','模拟分布来自 2,048 条独立合成路径，前窗和后窗均为 35 个月。分位数仅描述模拟路径。',['模拟段','变量','指标','有效数','实测','模拟 2.5%','模拟中位数','模拟 97.5%','高于实测的路径'],[14,32,19,12,17,18,18,18,22],
        [['后窗' if r['start']=='tail' else '前窗',names.get(r['variable'],'实际价格与'+names.get(r['variable'][11:],r['variable'])),category[r['metric']],r['n'],r['observed'],r['p025'],r['median'],r['p975'],r['above']] for r in summary['scale_paths']['summary']['metrics']],{k:DEC for k in range(5,9)})
    sheet(book,'窗口变化','固定 35 个月滚动。相邻窗口有 34 个月重叠。价量斜率指协方差除以产量方差。',['开始','结束','变化次数','相关系数','价量斜率','同向次数','价格变化标准差','产量变化标准差'],[15,15,16,16,16,16,24,24],[[r['first'],r['last'],int(r['n']),float(r['corr']),float(r['slope']),int(r['matches']),float(r['sd_p']),float(r['sd_q'])] for r in data['rates'] if r['price']=='real' and r['volume']=='national'],{4:DEC,5:DEC,7:DEC,8:DEC})
    sheet(book,'政策检验','计数为状态访问次数，含旧状态回放和重复路径前缀。残差针对冻结的 B 政策，存量均为合成单位。',['组别','访问次数','超差','最大原始残差','最大结算误差','额外复核','最小条件价格方差','最大库存','最差条件'],[23,16,12,23,23,14,23,17,34],
        [[k,r['n'],r['failed'],r['peak'],r['settlement'],r['checks'],r['variance'],r['inventory'],r['worst']] for k,r in summary['region']['summary']['groups'].items()],{4:TINY,5:TINY,7:TINY,8:DEC})
    sheet(book,'覆盖与缺月','月度背景含 69 个月，联合观察含 35 个月。二者有重叠。',['面板','字段','含义','单位','有效','总计','首月','末月','缺月清单'],[16,24,32,23,11,11,15,15,60],[[r[k] for k in ('panel','field','label','unit','n','total','first','last','missing')]for r in eq['counts']])
    for i,r in enumerate(eq['counts'],4):
        book.worksheets[-1].row_dimensions[i].height=max(35,18*((len(r['missing'])+48)//49))
    sheet(book,'逐条观测','缺项为空。价格、开工率、环比、投入、月产量及库存按单位列分别解读。日期含义看日期性质列。',['面板','月份','字段','中文名称','值','单位','记录','来源范围','来源键','关联日期','日期性质','面板 SHA256'],[14,14,22,29,19,18,11,35,20,23,31,71],
        [[r['panel'],r['month'],r['field'],r['label'],num(r['observation']),r['unit'],r['status'],r['source'],r['source_key'],r['date'],r['date_kind'],r['panel_sha256']]for r in data['cells']],{5:'#,##0.########'},2)
    origins=sources()
    ws=sheet(book,'原件索引','四组来源逐条登记，存在重复下载及旧原件复核。以 SHA256 去重，不按行数计算新增文件。',['主题','资料编号','资料或用途','日期','频率或用途','单位','采集时间','SHA256','公开地址'],[17,25,47,22,39,27,30,73,58],origins)
    for i,r in enumerate(origins,4):
        ws.row_dimensions[i].height=72
        if r[-1].startswith(('http://','https://')):
            ws.cell(i,9).hyperlink=r[-1]
    sheet(book,'审计索引','每一行对应仓库 docs/validation 下的公开核验记录，哈希采用 LF 换行。',['模块','核验记录','SHA256'],[31,60,78],[[k,p.name,digest(p,True)] for k,p in RECEIPTS.items()])
    book.save(path)
    book.close()
    check=load_workbook(path,read_only=True)
    totals={ws.title:ws.max_row-3 for ws in check}
    require(totals['逐条观测']==2017 and totals['逐式对照']==40 and totals['逐月线索']==1400 and
            totals['月度底表']==35 and totals['库存要求']==54 and totals['窗口变化']==35,'Workbook completeness')
    require(all(c.data_type!='f' for ws in check for line in ws for c in line),'No external formulas')
    check.close()
    return totals

def page(index,section,title,lead,src,total=5):
    f=plt.figure(figsize=(13.4,8.0))
    note(f,.058,.945,'碳酸锂期现价格形成机制研究     /     实验复核',11,TEAL,True)
    note(f,.942,.945,section,11,INK,True,'right')
    note(f,.056,.858,title,23,NAVY,True)
    note(f,.058,.781,lead,13,INK)
    f.add_artist(Line2D([.058,.942],[.082,.082],color=GRAY,lw=.9,transform=f.transFigure))
    note(f,.058,.046,src,9.5,INK)
    note(f,.942,.046,f'{index:02d}    /    {total:02d}',10,TEAL,True,'right')
    return f


def frame(f,rect,title):
    ax=f.add_axes(rect)
    ax.set_title(title,loc='left',color=NAVY,pad=15,fontsize=13,weight='bold')
    ax.tick_params(length=0,labelsize=10,pad=6)
    ax.grid(axis='y',color='#E6EBF0',lw=.8)
    ax.set_axisbelow(True)
    return ax


def narrative(f,rows,x=.63,y=.661,spacing=.177):
    for i,(title,detail) in enumerate(rows):
        u=y-i*spacing
        note(f,x,u,title,14,TEAL,True)
        note(f,x,u-.078,detail,12,INK)


def save(pdf,f):
    pdf.savefig(f,facecolor='white')
    plt.close(f)


def review(data,path):
    m=data['meta']
    main=m['equation_map']['summary']['intersections']
    require(main['quote_first_and_change']==5 and main['quote_and_first_level']==8
             and m['region']['summary']['accepted'],'Current snapshot')
    with PdfPages(path,metadata={'Title':'真实数据和模型的距离','Author':'DSGE-LC'}) as pdf:
        f=page(1,'01   /   判断','方程算得准，为什么还解释不了真实价量？',
            '模型能在限定状态下解出均衡，但过去几年的现货价格和产量常常一起升降，合成模拟很少出现这种相关性。',
            '模型为月度动态随机一般均衡系统。数据与程序见 32、32j、32k。实验口径截至 2025 年 9 月。')
        a=frame(f,[.094,.26,.435,.39],'价格与产量月变化的相关系数')
        x=m['price_window']['summary']['core']
        obs=[next(r['corr'] for r in x if r['volume']=='national' and r['period']==k) for k in ['early','all','late']]
        s=next(r for r in m['scale_paths']['summary']['metrics'] if r['start']=='tail' and
            r['variable']=='real_price_national' and r['metric']=='correlation')
        val=obs+[s['median']]
        a.bar(np.arange(4),val,width=.55,color=[SLATE,BLUE,TEAL,ORANGE])
        a.axhline(0,color=NAVY,lw=.8)
        a.set(ylim=(-.7,.62),xticks=np.arange(4),xticklabels=['较早 34 个月','全部 69 个月','后 35 个月','模拟中位数'])
        a.errorbar([3],[s['median']],yerr=[[s['median']-s['p025']],[s['p975']-s['median']]],fmt='none',ecolor=NAVY,capsize=5)
        for i,v in enumerate(val):
            note_y=v+(.07 if v>=0 else -.07)
            a.text(i if i!=3 else 3.04,note_y if i!=3 else .09,f'{v:+.3f}',color=NAVY,
                   weight='bold',fontsize=12,ha='center',va='center')
        note(f,.093,.16,'误差线标示 2,048 条模拟路径的 2.5% 至 97.5% 分位。',10,INK)
        narrative(f,[('计算是否可靠','在合成参数及已查的零库存区域内，\n253,593 次检查均满足原始容差。'),
             ('数据是否支持当前解释','后 35 个月，现货和产量有 22 次同向。\n合成路径中两个量通常呈反向关系。'),
             ('现在怎样推进','先核对履约、投料和到货，再决定观测\n口径与市场范围。暂缓历史冲击分解。')],x=.606)
        save(pdf,f)
        f=page(2,'02   /   观察与时点','能看到一项数据，不代表当时就知道它',
            '35 个月中有 31 个月能合计投入，核对报价时点和产量版本后，可用于同一项比较的月份会进一步减少。',
            '资料来自第一阶段交付与 32 逐式对照。合约月为 2023 年 12 月至 2025 年 8 月。')
        a=frame(f,[.205,.25,.403,.405],'联合观察的 35 个日历月')
        rows_m=data['months']
        names=['月均价与全国产量','锂辉石工艺','可平减的五项投入','相邻投入变化','库存调查','指定日合约','首报绝对量','合约、首报量及投入变化']
        cols=[['monthly_spot','book_t'],['sc_t','sc_pct'],['real_cost'],['dlog_cost'],['stock_t'],
              ['contract'],['first_t'],['contract','first_t','dlog_cost']]
        z=np.array([[all(v[k] for k in keys) for v in rows_m] for keys in cols])
        a.grid(False)
        for j,row in enumerate(z):
            for i,t in enumerate(row):
                a.add_patch(plt.Rectangle((i-.43,j-.38),.86,.76,fc=(TEAL if j!=7 else ORANGE) if t else '#E9EEF3',ec='none'))
            a.text(35.3,j,str(sum(row)),ha='left',va='center',fontsize=11,color=NAVY,weight='bold')
        a.set(ylim=(7.6,-.65),xlim=(-.5,37.4),xticks=[0,7,14,21,28,34],
              xticklabels=[rows_m[i]['month'][2:].replace('-','.') for i in (0,7,14,21,28,34)],
              yticks=np.arange(8),yticklabels=names)
        note(f,.205,.158,'横轴为年、月。灰色为缺项或不在该口径覆盖期。',10,INK)
        narrative(f,[('21 个配对月','都有后续发布的产量环比，\n仅 8 个月还有首报绝对量。'),
            ('5 个交集月','再要求能计算当月五项投入\n变化，合用的月份只剩 5 个。'),
            ('没有认证的实时成本','目前找不到一个月能证明报价前\n已公开同月全部五项投入。')],x=.655)
        save(pdf,f)
        f=page(3,'03   /   库存与交割','同一批库存，要同时满足物量和价格条件',
            '假设当月没有外部补给，先按五类下游材料倒推需要留下的库存，再核对当时持货能否得到相应的期货收入。',
            '32c、32f、32g。库存为调查日近似，存续率 0.99，贴现上限 1。阴影区按低、高单耗形成。')
        rows_s=[[r for r in data['stock'] if r['intensity']==k] for k in ('low','high')]
        labels=[r['t'] for r in rows_s[0]]
        x=np.arange(len(labels))
        low,high=[np.array([float(v['minimum'])/1.e4 for v in r]) for r in rows_s]
        mask=np.array([t in data['envelope'] and .99*data['envelope'][t]<1. for t in labels])
        a=frame(f,[.107,.285,.45,.357],'最低可交易库存与报价冲突月    /    万吨')
        a.fill_between(x,low,high,color='#D4EDE9')
        a.plot(x,high,color=TEAL,lw=1.8,label='高端单耗')
        a.plot(x,low,color=BLUE,lw=1.8,label='低端单耗')
        bad=mask&(low>1.e-8)
        a.scatter(x[bad],low[bad],s=43,fc=ORANGE,ec='white',zorder=5,label='低端也有冲突')
        a.set(xlim=(-.5,len(x)-.5),ylim=(0,max(high)*1.16),xticks=x[::5],xticklabels=[l[2:].replace('-','.') for l in labels[::5]])
        a.legend(frameon=False,loc='upper left',bbox_to_anchor=(-.04,-.145),ncol=3,fontsize=9)
        narrative(f,[('2024 年 3 月','按两档单耗倒推，至少应留 3.51 万至\n6.77 万吨。但基准报价要求主动库存为零。'),
            ('为什么先看到备货矛盾','期初物料还能支撑一段时间，到 10 月或\n11 月才出现当月物料短缺。'),
            ('怎样缓解','纳入净流入可通过这组必要条件。改用\n更宽报价时段也能消除一部分冲突。')],x=.607)
        save(pdf,f)
        f=page(4,'04   /   生产与成本','矿价、领料成本和模型成本是三个不同的量',
            '从签约到生产，中间可能经过上月计价、货物到厂、存货加权和分批领用。每个环节都可能改变当月成本。',
            '32a、32b、32i。变化为相邻月对数差乘 100。阴影代表合成成本状态的容许范围，缺项不跨月计算。')
        a=frame(f,[.107,.265,.447,.377],'五项平减投入代理的月变化    /    对数点 × 100')
        z=np.array([float(r['dlog_cost'])*100 if r['dlog_cost'] else np.nan for r in rows_m])
        x=np.arange(len(z))
        a.axhspan(-2,2,color='#D4EDE9')
        a.bar(x,z,width=.61,color=np.where(abs(z)>2,ORANGE,TEAL))
        a.axhline(0,lw=.8,color=INK)
        a.scatter(x[np.isnan(z)],np.zeros(np.isnan(z).sum()),marker='x',s=24,color=SLATE)
        a.set(xticks=x[::6],xticklabels=[v['month'][2:].replace('-','.') for v in rows_m[::6]])
        note(f,.107,.169,'橙色为超过模型上界的月份，叉号为无法计算的变化。',10,INK)
        narrative(f,[('27 次变化，23 次超出范围','原合成经营成本状态单月最多变动\n0.02 个对数点，投入代理波动更大。'),
            ('允许滞后计价仍有差距','加入趋势和现货价格联动后，最难解释\n的月份仍至少差约 0.097 个对数点。'),
            ('装置也不能直接套设计规模','罗布泊项目设计为每年 5,000 吨，\n企业披露 2024 年两档合计 5,610.5 吨。')],x=.608)
        save(pdf,f)
        f=page(5,'05   /   研究判断','能解释一个阶段，还要解释前后差异',
            '固定 35 个月窗口，在既有 69 个月历史中逐月移动。每个点都使用窗口内 34 次相邻变化。',
            '32d、32e、32k。相邻窗口高度重叠。早期到后期变化需要结合行业事件另查，不作因果解释。')
        series=[r for r in data['rates'] if r['price']=='real' and r['volume']=='national']
        a=frame(f,[.107,.265,.45,.38],'实际现货与全国产量变化的滚动相关')
        x=np.arange(len(series))
        y=np.array([float(t['corr']) for t in series])
        a.plot(x,y,color=TEAL,lw=2.4)
        a.fill_between(x,0,y,color='#D4EDE9')
        a.axhline(0,lw=.85,color=INK)
        for j in [0,len(series)-1]:
            a.scatter(j,y[j],s=50,color=ORANGE,zorder=4)
            a.text(j,y[j]+(.06 if y[j]>=0 else -.07),f'{y[j]:+.2f}',color=NAVY,ha='center',fontsize=11)
        a.set(ylim=(-.21,.62),xlim=(-1.8,35.6),xticks=[0,7,14,21,28,34],xticklabels=[series[j]['last'][2:].replace('-','.') for j in [0,7,14,21,28,34]])
        note(f,.107,.169,'横轴为窗口结束月份。35 个窗口中有 31 个相关为正。',10,INK)
        narrative(f,[('价格日期不足以解释全部差别','换用月初、月末或连续五日报价，后段\n价量方向仍然为正。'),
            ('期货是否提供额外信息','九次到期日现货比较中，期货收盘价\n平均少错约 223 元／吨，仅赢四次。'),
            ('下一项有区分力的资料','需要同一条线的领料成本、净进口进入\n生产的日期及已经投入的在制品。')],x=.607)
        save(pdf,f)


def run(base,batch,out):
    directory=private_directory(out)
    v=load(base,batch)
    tabs=workbook(v,directory/BOOK)
    review(v,directory/PDF)
    result=dict(workbook=tabs,sources=len(sources()),distinct=len({r[-2] for r in sources()}),
                files={k:digest(directory/k) for k in [BOOK,PDF]},sha256_lf=fingerprints(FILES))
    write_json(directory/'audit.json',result)
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ['base','batch','out']:
        p.add_argument('--'+k,required=True,type=Path)
    args=p.parse_args()
    print(run(args.base,args.batch,args.out)['workbook'])
