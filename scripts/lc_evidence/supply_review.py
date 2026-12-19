"""Private, Chinese experiment review. Read sealed aggregates, never raw commercial observations."""
import argparse
from pathlib import Path

import numpy as np
from openpyxl import Workbook,load_workbook

from . import joint_summary as j
from .record import VERIFY, read, require, fingerprints, digest, private_directory, write_json

KEYS = ('grade_match weekly_link price_bounds price_history influence influence_count origin_stock '
        'pre_state pre_limit carry_choice release suffix_stress prior_quote edge_quote carry_suffix stress_recheck stress_joint stress_tail transition_split').split()
SOURCES = {k:VERIFY/f'lc_evidence_{k}_20261220.json' for k in KEYS}
PDF = '01_价量与库存的六项实验.pdf'
BOOK = '02_价量库存与政策复核.xlsx'
TEAL,NAVY,ORANGE,INK,BLUE = j.TEAL,j.NAVY,j.ORANGE,j.INK,j.BLUE


def load(keys):
    result = {}
    for k in keys:
        x = read(SOURCES[k])
        if 'local_sha256' in x:
            require(len(x['local_sha256'])>0,'No archived tables')
        result[k] = x.get('summary',x)
    return result


def page(n,tag,headline,lead,note):
    return j.page(n,f'0{n}   /   '+tag,headline,lead,note,6)


def text(f,rows):
    j.narrative(f,rows,x=.595,y=.657,spacing=.181)


def axis(f,title,x=.105):
    ax = j.frame(f,[x,.20,.527-x,.445],title)
    for spine in ax.spines.values():
        spine.set_visible(False)
    return ax


def label(ax,loc,val,word,col):
    ax.annotate(word,(loc,val),xytext=(0,5 if val>=0 else -5),textcoords='offset points',
                color=col,ha='center',va='bottom' if val>=0 else 'top',fontsize=10,weight='bold')


def first(pdf,data):
    wk = data['weekly_link']['time_scale']
    now = data['grade_match']['windows']['late']['metrics']
    f = page(1,'市场信号','换成同品级，价格和产量仍然同向',
        '后段月度数据里，电池级价格与对应产量的相关系数为 +0.296，工业级为 +0.449。价格和产量谁先动，随统计频率而变。',
        '38a、38c    /    周度按相邻调查日，月度将共同记录按月取均值。两种频率的配对数和有效日期不同。')
    require(abs(now['battery']['series']['battery']['corr']-.296)<.0005 and
            abs(now['industrial']['series']['industrial']['corr']-.449)<.0005,'Matching grade')
    a = axis(f,'把价格和产量错开一期，相关系数如何变化')
    w = wk['profile'][0]['all']
    u = wk['calendar']['cases']['mean_mean']
    for i,key in enumerate(('price','volume')):
        where = np.arange(2)+(.17 if i else -.17)
        z = [w[key],u[key]]
        col = [TEAL,BLUE][i]
        a.bar(where,z,width=.30,color=col,label=['价格先动','产量先动'][i])
        for xx,y in zip(where,z,strict=True):
            label(a,xx,y,f'{y:+.3f}',col)
    a.set_xticks([0,1],['相隔一周  ·  84 对','相隔一月  ·  24 对'])
    a.set_ylim(-.21,.72)
    a.axhline(0,color='#9FB3C1',lw=.85)
    a.legend(ncol=2,loc='upper left',frameon=False,fontsize=10)
    text(f,[('市场与模型的差距','后段月度价量相关为 +0.412。\n原模型的模拟中位数为 −0.397。'),
            ('成本和需求的作用方向相反','需求增强时，价格和产量一起上升。\n原设定中，投入涨价带来的减产更强。'),
            ('下一步先核对时间','每周和每月的先后关系不同。需要分清\n询价、锁量、投产和公布数据的日期。')])
    j.save(pdf,f)


def second(pdf,data):
    f = page(2,'生产约束','即使自由换算单位，部分月份仍难同时解释',
        '把月产量下降与设备折旧放在一起看，就能判断哪些月份有闲置产能。再用生产和库存条件，检查现货价格的波动范围。',
        '38d、38    /    允许持货。产能、可供量和存货上限各 1.9，生产方平均贴现因子上限 1.05。数值为绝对对数误差。')
    a = axis(f,'允许产量有误差后，价格至少要容许多少误差')
    for name,color,title,marker in [('full',TEAL,'全段 69 个月','o'),('late',BLUE,'后段 35 个月','s')]:
        rows = [x for x in data['price_history']['results'] if x['unit']=='month' and
                x['window']==name and x['scenario']==2]
        xs,ys = [[z[k] for z in rows] for k in ('delta','floor')]
        a.plot(xs,ys,color=color,lw=2.15,marker=marker,markersize=6,label=title)
        for idx in (0,3):
            label(a,xs[idx],ys[idx],f'{ys[idx]:.3f}',color)
    a.set_ylim(-.024,.331)
    a.set_xlim(-.008,.106)
    a.set_xticks([0,.025,.05,.075,.1],['0','0.025','0.050','0.075','0.100'])
    a.set_xlabel('单月产量允许的最大对数误差',color=INK,fontsize=10,labelpad=8)
    a.legend(loc='upper right',frameon=False,fontsize=10)
    text(f,[('不能用满产解释每次高价','产量降幅超过月折旧率 3% 时，\n当月仍有设备闲置。'),
            ('全样本的限制较强','若月产量准确，至少有一个月两种\n价格中较高者是较低者的 1.29 倍。'),
            ('后段样本对误差敏感','放宽产量误差后，下界可能降到零。\n这时仅凭该检验无法判定是否吻合。')])
    j.save(pdf,f)


def third(pdf,data):
    f = page(3,'库存来源','企业会留货，但货从哪里来？',
        '原路径中，今天卖货的收益超过存到下月再卖的折现净收益。把上月产量和到货承诺改作外给条件，在部分情景中企业会留货。',
        '37、38b、40b    /    月初库存为零。前史排除须保留给定的金融、产能和外生状态范围，并满足原模型的长期效用要求。')
    cases = data['origin_stock']['cases']
    excluded = {q['index'] for q in data['pre_limit']['coverage']['excluded']}
    a = axis(f,'上月产量和承诺不同，16 个起点会怎样选择')
    a.grid(False)
    used = set()
    commitments = sorted({z['contract'] for z in cases})
    multiples = sorted({z['q_prev'] for z in cases})
    for row in cases:
        v = row['end']
        why = 0 if v==0 else (1 if row['history_conflict'] else 2)
        require(not v or row['history_conflict'] or row['index'] in excluded,'Exclusion ledger')
        caption = ['卖完','留货 · 采购冲突','留货 · 产量冲突'][why]
        a.scatter(multiples.index(row['q_prev']),commitments.index(row['contract']),s=82 if not why else 160,edgecolor='white',lw=.8,
                  color=['#A3B8C6',TEAL,ORANGE][why],marker=['o','s','D'][why],
                  label=caption if why not in used else None)
        used.add(why)
    a.set_xticks(range(len(multiples)),[f'{v:.2f}' for v in multiples])
    a.set_yticks(range(len(commitments)),[f'{v:.2f}' for v in commitments])
    a.set(xlim=(-.35,len(multiples)-.65),ylim=(-.55,len(commitments)+1.75))
    a.set_xlabel('上月产量分档（相对基准的倍数）',color=INK,fontsize=10,labelpad=7)
    a.set_ylabel('上月承诺分档（相对基准的倍数）',color=INK,fontsize=10,labelpad=8)
    a.grid(True,color='#ECF0F3',linewidth=.7)
    a.legend(loc='upper left',ncol=3,fontsize=8.7,frameon=False,columnspacing=.55,handletextpad=.25)
    text(f,[('16 个起点都能向后求解','8 个起点留下部分当月产量，\n下个月在全部 16 种创新下售清。'),
            ('5 个起点的采购承诺过低','给定报价和资金条件，上月多签一些\n更有利。原先假定的订单量难以成立。'),
            ('另 3 个起点的上月产量过高','此前的生产、合同和预算无法同时成立。\n仍需寻找可由正常经营产生的库存。')])
    j.save(pdf,f)


def fourth(pdf,data):
    items = [data[k] for k in ('edge_quote','prior_quote')]
    groups = [v['families'] for v in items]
    require(all(len(g)==16 and all(z['missing']==0 for z in g) for g in groups),'Incomplete families')
    require(all(z['maximum']<z['quote'] for g in groups for z in g),'Price envelope changed')
    f = page(4,'期货报价','再往前推一个月，旧报价能否成立？',
        '同一份上月合约必须面对本月可能出现的所有价格。两档高产量起点下，所有计算出的现货价格都低于给定的上月报价。',
        '40    /    价格用最终品计。每档有 16 组可能的前期外生状态，每组包含 16 个本期冲击。各组共享部分后继。')
    ax = axis(f,'给定上月报价与各组分支现货价格范围')
    ax.grid(False)
    quote = groups[0][0]['quote']
    ax.axvline(quote,color=ORANGE,lw=1.5,ls='--')
    ax.text(quote,.96,f'旧报价  {quote:.4f}',color=ORANGE,ha='right',va='top',
            transform=ax.get_xaxis_transform(),weight='bold',fontsize=10.5)
    for y,g,color in zip([2,1],groups,[TEAL,BLUE],strict=True):
        low = min(t['minimum'] for t in g)
        high = max(t['maximum'] for t in g)
        ax.plot([low,high],[y,y],lw=8,color=color,solid_capstyle='round')
        vals = [t['I'] for t in g]
        ax.scatter(vals,np.full(len(vals),y),c='white',s=7,linewidths=0,zorder=4)
        ax.text(low,y+.21,f'{low:.4f}   —   {high:.4f}',ha='left',fontsize=10.5,color=color,weight='bold')
    ax.set_yticks([2,1],['2.30 倍','2.50 倍'])
    ax.set_ylim(.34,2.96)
    ax.set_xlim(min(v['minimum'] for g in groups for v in g)-.004,quote+.002)
    ax.set_xlabel('线段为现货范围，白点为生产方贴现加权价',fontsize=10,color=INK,labelpad=10)
    text(f,[('先还原当时的信息','从本月状态倒推上月可能的状态，\n再枚举同一份合约下的其他结果。'),
            ('贴现权重无法填补价差','只要权重为正，加权价就会落在\n现货范围内，够不到橙色虚线。'),
            ('结论针对这两组决策','若改变旧报价，现金结算和当期决策\n也会改变，需要重新求解。')])
    j.save(pdf,f)


def fifth(pdf,data):
    r = data['release']['comparisons'][2]
    s = data['carry_suffix']['main']
    market = data['influence']['full']['r']
    require(r['opening']==.05 and all(a['random'] for a in s),'Missing paired results')
    f = page(5,'库存释放','一次性去库存能使价量转向，维持多久？',
        '企业清库存时会减少新生产，价格也可能下跌。首个窗口包含集中出货的影响，把窗口后移就能看出同向变化能维持多久。',
        '39    /    每窗 34 次对数变化，展示随机路径的相关中位数。零、5% 为同批 1,024 条，后三组各 3,072 条。压力路径另检。')
    split = data['transition_split']['rows']
    random_part = next(w for w in split if w['arm']==6 and w['lo']==0 and w['hi']==34)
    a = axis(f,'期初存量占基准月产量的比例与价量相关')
    arms = [s[k] for k in (3,5,6)]
    series = [r['windows'][k] for k in (0,1)]
    rows = [[v['median0'],v['median1']]+[z['windows'][k]['median'] for z in arms] for k,v in enumerate(series)]
    for k,v in enumerate(rows):
        a.bar(np.arange(5)+(-.173 if not k else .173),v,width=.32,color=[TEAL,BLUE][k],
              label=['含第一次变化','后移一个月'][k])
    a.axhline(market,ls='--',color=ORANGE,lw=1.25)
    a.axhline(0,color='#8CA4B3',lw=.75)
    a.set_ylim(-1.,1.34)
    a.set_yticks([-.8,-.4,0,.4,.8])
    a.set_xticks(range(5),['0%','5%','20%','35%','50%'])
    a.legend(loc='upper left',ncol=2,frameon=False,fontsize=10)
    text(f,[('橙色虚线为真实后段 +0.412','移去任意 8 次月度变化后，\n真实样本的相关仍为正。'),
            ('5% 的期初库存足以转向','第一次比较的中位数为 +0.380，\n窗口后移一期降至 −0.389。'),
            ('扣除共同出货过程后',f'期初量比为 50% 时，首窗随机波动的\n标准化协方差仍为 {random_part["scatter_corr"]:+.3f}。')])
    j.save(pdf,f)


def sixth(pdf,data):
    b = data['suffix_stress']['arms']
    c = data['stress_joint']
    trial = sorted([x for x in c['groups'] if x['mode']=='stress'],key=lambda z:z['arm'])
    tail = data['stress_tail']
    f = page(6,'压力检验','扩展求解后，原先失败的压力路径怎么样了？',
        '原政策在 224 条压力路径中有 24 条超差。保持经济方程和容差不变，增补 6,160 个状态、重解前三期后再独立验证。',
        '41    /    对数刻度。C 训练用过原压力路径。续接是指同一冲击持续 36、48、58 或 63 期后恢复随机抽取。')
    a = axis(f,'原压力路径与续接路径的最大方程误差')
    a.set_yscale('log')
    for items,col,shape,name in [(b,BLUE,'o','原政策 B'),(trial,TEAL,'s','扩展政策 C')]:
        a.plot([v['peak'] for v in items],color=col,marker=shape,lw=2.,markersize=5,label=name)
    a.axhline(1.e-8,ls='--',color=ORANGE,lw=1.5,label='原容差')
    a.plot([v['peak'] for v in tail['groups']],color='#935797',marker='^',lw=1.8,markersize=5,label='C 续接')
    z = [v['peak'] for v in b+trial+tail['groups']]
    a.set_ylim(min(z)*.5,max(z)*9.)
    a.set_xticks(range(7),['0','15.4','15.45','20','25','35','50'])
    a.set_xlabel('期初存量占基准月产量的百分比（分档）',color=INK,labelpad=9,fontsize=10)
    a.legend(loc='upper left',frameon=False,fontsize=8.8,ncol=2,columnspacing=1.)
    rejected = sum(z['rejected'] for z in trial)
    extra = sum(z['rejected'] for z in c['groups'] if z['mode']!='stress')
    nb = sum(not z['passed'] for z in c['bridges'])
    text(f,[('生产方的跨期融资条件超差','原政策有 140 个时点超差，最早在\n第 58 期。库存约束仍支持零库存。'),
            ('重解后复查原路径与新样本',f'起点未通过 {nb} 个，原路径超差 {rejected} 条。\n672 条新路径中有 {extra} 条超差。'),
            ('长期同号后转向仍有风险',f'重放 448 条续接路径，{tail["rejected"]} 条未通过。\n保留失效记录，限制扩展版的使用范围。')])
    j.save(pdf,f)


def book(data,out):
    w = Workbook()
    w.remove(w.active)
    def make(title,caption,header,widths,rows,styles=None,freeze=1):
        j.sheet(w,title,caption,header.split(),widths,rows,styles,freeze)
    make('阅读顺序','2026 年 12 月 20 日    /    对照项目技术记录使用。原始报价、企业材料和政策文件另存。',
         '主题 核心问题 查阅编号', [20,78,25],
         [('品级与时点','价格和产量的先后方向如何受取价和聚合影响？','38a、38c'),
          ('价格范围','两个单位系数跨月固定，仍至少要允许多少价格误差？','38、38d'),
          ('库存来源','没有期初货时留了多少？上月能做出这样的选择吗？','37、38b、40b'),
          ('前期报价','同一份合约下，旧价格是否在未来现货价的范围内？','40'),
          ('库存释放','改变期初存量，首月和后期的方向是否一致？','39、39b'),
          ('压力检验','两个冻结版本在哪里达到或超出原容差？','39a、41'),
          ('使用限制','合成量用原模型单位，历史相关不作因果归因。','原始容差 1E−8')])
    g = data['grade_match']['windows']
    cn = {'battery':'电池级','industrial':'工业级','national':'全国产量'}
    make('品级对照','同期为相关系数。领先项在各自窗口统一去均值，使用全窗分母。',
         '区间 产量 报价 变化数 同期 价先量 量先价',[16,18,18,13,17,17,17],
         [(span,cn[q],cn[p],g[t]['n'],r['corr'],r['price_first'],r['quantity_first'])
          for t,span in [('early','前段'),('late','后段')] for q in cn
          for p,r in g[t]['metrics'][q]['series'].items()],{i:j.DEC for i in (5,6,7)})
    v = data['weekly_link']['time_scale']
    paired = [(f'相隔 {z["lag"]} 周',z['all']) for z in v['profile']]
    paired.append(('共同周样本转月均',v['calendar']['cases']['mean_mean']))
    make('周度与月均','逐组配对，重算 Pearson 相关。配对数量和统计时点会变化。',
         '频率 配对数 价先量 量先价 两项之差',[30,17,20,20,20],
         [(lab,a['n'],a['price'],a['volume'],a['gap']) for lab,a in paired],{i:j.DEC for i in (3,4,5)})
    cases = ['零库存 1','可持货 1','可持货 1.9','零库存加贴现下界','贴现上界 1.5']
    periods = dict(full='全段',early='前段',late='后段')
    make('价格范围','全段 69 个月，前段至 2022.10，后段自 2022.11。单月绝对对数误差下界为零不代表已拟合。',
         '样本 月量口径 条件 产量误差上限 闲置月数 原价格误差下界 加强下界',[13,15,27,18,14,21,18],
         [(periods[a['window']],{'month':'月合计','day':'日平均'}[a['unit']],cases[a['scenario']],
           a['delta'],a['slack'],b['floor'],a['floor']) for a,b in
           zip(data['price_history']['results'],data['price_bounds']['results'],strict=True)],{6:j.DEC,7:j.DEC})
    excluded = {z['index'] for z in data['pre_limit']['coverage']['excluded']}
    make('零期初货','倍数均相对锚值。前史判别限于给定的金融、技术、合同及长期条件。未排除不能保证能到达。',
         '编号 产量倍数 承诺倍数 新产量 本月用量 期末库存 占锚产量 现货价 期货价 原式峰值 前史检验',
         [10,13,13,15,15,15,15,15,15,17,23],
         [(a['index'],a['q_prev'],a['contract'],a['Q'],a['D'],a['stock'],a['end'],a['P'],a['F'],a['peak'],
           '低承诺冲突' if a['history_conflict'] else ('高产量冲突' if a['index'] in excluded else '两项未排除'))
          for a in data['origin_stock']['cases']],{4:j.DEC,5:j.DEC,6:'0.00000000',7:'0.000000%',8:j.DEC,9:j.DEC,10:j.TINY})
    make('前期报价','每组含 16 个分支。前两主体的定价条件要求贴现加权价等于旧报价。交易商项尚未扣除抵押影响。',
         '上月产量倍数 分组 旧报价 最低现货 最高现货 生产方加权 下游加权 交易商加权 生产方原式下界 下游原式下界',
         [18,10,15,16,16,17,17,18,22,20],
         [(v['q_multiple'],a['family'],a['quote'],a['minimum'],a['maximum'],a['I'],a['D'],
           a['F_before_margin'],a['raw_floor_I'],a['raw_floor_D'])
          for v in [data['edge_quote'],data['prior_quote']] for a in v['families']],{i:j.DEC for i in range(3,11)})
    make('小额释放','同一组后续冲击。每列相关在路径内计算。模拟标准误衡量配对平均差的积分误差。',
         '起点 期初存量 起期 末期 路径数 无库存中位数 带货中位数 正相关数 平均差 模拟标准误',
         [14,14,11,11,13,19,19,14,16,18],
         [('锚' if r['draw'] is None else r['draw'],r['opening'],z['lo'],z['hi'],z['n'],
           z['median0'],z['median1'],z['positive1'],z['dcorr'],z['mcse'])
          for r in data['release']['comparisons'] for z in r['windows']],
         {2:j.PERCENT,6:j.DEC,7:j.DEC,9:j.DEC,10:j.DEC})
    make('大额释放','每档 256 组前两期创新，各组 12 条随机后缀。模拟标准误按 12 个独立整组计算。',
         '期初量比 期末量比 起期 末期 路径数 相关中位数 相关均值 正相关数 配对平均差 模拟标准误',
         [15,15,11,11,13,18,18,14,18,18],
         [(row['ratio'],t['end'],z['lo'],z['hi'],z['n'],z['median'],z['mean'],z['pos'],z['change'],z['mcse'])
          for row,t in zip(data['carry_suffix']['main'],data['carry_choice']['tree'],strict=True)
          for z in row['windows']],{1:'0.00%',2:'0.0000%',6:j.DEC,7:j.DEC,9:j.DEC,10:j.DEC})
    c = data['stress_joint']
    bn = data['suffix_stress']['arms']
    cn = sorted((r for r in c['groups'] if r['mode']=='stress'),key=lambda v:v['arm'])
    make('压力路径','每档 16 条恒定符号和 16 条方向翻转。B 和 C 使用各自的政策。C 训练已见过 B 的压力资料。',
         '期初量比 B超差路径 B超差时点 B误差峰值 C超差路径 C超差时点 C误差峰值 C初始三期',
         [15,16,16,19,16,16,19,18],
         [(a['ratio'],a['affected'],a['failed'],a['peak'],z['rejected'],z['failed'],z['peak'],
           '通过' if r['passed'] else '未通过') for a,z,r in zip(bn,cn,c['bridges'],strict=True)],
         {1:'0.00%',4:j.TINY,7:j.TINY})
    make('扩展版复核','第 3 至 68 期。每个时点使用全部 16 个后继，初始三期和后缀分别验收。',
         '期初量比 路径类型 路径数 时点数 超差路径 超差时点 最大误差 结算误差 首次超差',
         [16,19,13,13,16,16,18,18,17],
         [(bn[r['arm']]['ratio'],dict(stress='压力',iid='独立随机',switch='同号转随机')[r['mode']],
           r['paths'],r['n'],r['rejected'],r['failed'],r['peak'],r['settlement'],r['first'])
          for r in c['groups']],{1:'0.00%',7:j.TINY,8:j.TINY})
    mixed = data['stress_recheck']
    make('三期衔接','先保留旧决策接 C，存下失败，再用同一套冻结 C 联立重解。变化量是前三期所有节点的最大绝对水平差。',
         '期初量比 原第2期失败 新第2期失败 原式峰值 原联立误差 重解误差 价格变化 产量变化 库存变化',
         [15,19,19,18,18,18,17,17,17],
         [(v['ratio'],x['layers'][2]['failed'],y['layers'][2]['failed'],
           max(a['peak'] for a in y['layers']),v['initial'],v['scaled'],v['P'],v['Q'],v['I'])
           for v,x,y in zip(c['change'],mixed['bridges'],c['bridges'],strict=True)],
         {1:'0.00%',**{i:j.TINY for i in range(4,10)}})
    tails = data['stress_tail']
    make('同号后续接','左侧重放 448 条续接历史。右侧固定前 64 期，分档枚举末四期，每档 4,096 条经济路径。两项有重叠。',
         '期初量比 重放路径 超差路径 超差时点 重放峰值 末段路径 受影响路径 末段峰值 首个失效期',
         [15,14,14,14,18,14,18,18,18],
         [(bn[t['arm']]['ratio'],g['paths'],g['rejected'],g['failed'],g['peak'],4096,t['lost'],t['peak'],
           next((v['h'] for v in t['layers'] if v['first']),None))
          for g,t in zip(tails['groups'],tails['trees'],strict=True)],{1:'0.00%',5:j.TINY,8:j.TINY})
    split = data['transition_split']
    make('共同过渡','总计等于共同过渡加随机部分。三列除以同一分母。随机相关单独使用随机方差，标准误只反映模拟误差。',
         '期初量比 起期 末期 总计 共同过渡 随机部分 随机相关 模拟标准误 相关中位数',
         [15,10,10,15,17,17,17,18,18],
         [(q['ratio'],q['lo'],q['hi'],q['total'],q['common'],q['scatter'],q['scatter_corr'],
           q['mcse']['scatter_corr'],q['median']) for q in split['rows']],{1:'0.00%',**{i:j.DEC for i in range(4,10)}})
    make('前后两段','每档 3,072 条配对路径。前段 33 次、后段 34 次变化。达到幅度要求两段的价量相关至少与实测同样负、同样正。',
         '期初量比 前段中位数 后段中位数 负转正 正转负 达到幅度 后前量方差比 方差比达标 时序幅度方差均达标',
         [15,17,17,13,13,14,20,18,24],
         [(u['ratio'],u['early'],u['late'],u['counts']['switch'],u['counts']['reverse'],u['counts']['wide'],
           u['variance_ratio'],u['counts']['contraction'],u['counts']['all']) for u in split['joint']],
         {1:'0.00%',2:j.DEC,3:j.DEC,7:j.DEC})
    make('记录索引','源文件在仓库 docs/validation 下。校验值按 LF 换行计算。',
         '项目 汇总文件 SHA256',[23,54,80],
         [(k,p.name,digest(p,True)) for k,p in SOURCES.items()])
    w.save(out)
    ck = load_workbook(out,read_only=True,data_only=True)
    try:
        counts = {s.title:s.max_row-3 for s in ck}
        require(len(counts)==15 and counts['同号后续接']==7 and counts['共同过渡']==42
                and counts['前后两段']==7 and counts['前期报价']==32 and counts['价格范围']==180
                and counts['零期初货']==16 and counts['大额释放']==42 and counts['扩展版复核']==21,'Workbook')
        for sheet in ck:
            for row in sheet.iter_rows(min_row=4):
                require(not any(z.data_type=='e' for z in row),'Spreadsheet error')
        return counts
    finally:
        ck.close()


def run(out):
    root = private_directory(out)
    data = load(KEYS)
    sig = fingerprints([*SOURCES.values(),Path(__file__).resolve(),Path(j.__file__)])
    with j.PdfPages(root/PDF,metadata={'Title':'碳酸锂价量与库存的六项检验','Author':'DSGE-LC'}) as pdf:
        for build in (first,second,third,fourth,fifth,sixth):
            build(pdf,data)
    counts = book(data,root/BOOK)
    write_json(root/'audit.json',dict(sha256_lf=sig,pages=6,sheets=counts,
               files={name:digest(root/name) for name in (PDF,BOOK)}))
    print(counts)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,required=True)
    run(**vars(p.parse_args()))
