"""Chinese diagnostic review, local only. Assemble certified summaries and matched local rows."""
import argparse
from pathlib import Path

import numpy as np
from openpyxl import Workbook, load_workbook

from . import supply_review as style
from .record import (ROOT, VERIFY, close, digest, fingerprints, private_directory,
                     read, require, rows, write_json)

j = style.j
TEAL, BLUE, ORANGE = j.TEAL,j.BLUE,j.ORANGE
PDF = '01_排产和库存怎样影响价量判断.pdf'
BOOK = '02_企业和市场逐月对照.xlsx'
KEYS = ('plant_event brine_line order_cycle outlook outlook_clock outlook_endpoints outlook_d_matched '
        'outlook_levels association_check cross_outlook stock_service delivery_gap survey_rounding').split()
SOURCES = {k:VERIFY/f'lc_evidence_{k}_20261220.json' for k in KEYS}
REGISTRY = {k:ROOT/'references'/SOURCES[k].name for k in KEYS[:3]+['association_check','cross_outlook']}


def group(ax,names,series,lim,digits=3,unit=''):
    step = .74/len(series)
    for i,(label,y,col) in enumerate(series):
        x = np.arange(len(names))+(i-(len(series)-1)*.5)*step
        ax.bar(x,y,width=step*.86,label=label,color=col)
        for u,v in zip(x,y,strict=True):
            style.label(ax,u,v,(f'{v:+.{digits}f}' if not unit else f'{v:.{digits}f}')+unit,col)
    ax.set_xticks(np.arange(len(names)),names)
    ax.set_ylim(*lim)
    ax.axhline(0,color='#A2B4C1',lw=.85)
    if len(series)>1:
        ax.legend(ncol=len(series),loc='upper left',frameon=False,fontsize=10)


def chart(pdf,t):
    m = t['outlook']['stats']
    d = t['outlook_d_matched']
    f = style.page(1,'真实市场与冻结政策','为什么模型里的价量关系仍与市场相反',
        '逐月核对真实产量和价格，再用同样的月份长度检查冻结政策 D。两边的价量方向仍有明显差距。',
        '43    /    真实价为电池级月均现货经 CPI 平减，量为 SMM 首报。模型取零期初库存组 256 条路径各自相关的均值。')
    a = style.axis(f,'价格与产量的对数变化相关系数')
    group(a,['29 个月','时点可分的 25 个月'],
        [('市场',[m[k]['actual'] for k in ('all','split')],TEAL),
         ('模型 D',[b['arms'][0]['mean'] for b in (d,d['split'])],ORANGE)],(-.59,.84))
    style.text(f,[('按月份对齐','29 个月覆盖 2022 年 11 月至 2025 年 3 月。\n25 个月要求月内预告前后都能取价，\n实绩在次月或更晚公布。'),
        ('模拟有多大差距','29 个月的 256 条路径全部为负。\n25 个月仅一条为正，最高约 +0.017。'),
        ('如何理解','模拟使用合成参数。日历位置相同，\n并未反推每个历史月经历的冲击。')])
    j.save(pdf,f)

    f = style.page(2,'产量预告','价量同向的部分，有多少在产量预告中已经体现',
        '29 个月的相关系数为 +0.482。按同一分母拆开，预告增速对应 +0.363，实绩与预告的差对应 +0.119。',
        '43、43d    /    SMM 预告及实绩的环比均转为对数增速。预告可能包含当月已知信息。柱高为可相加的协方差分项。')
    a = style.axis(f,'价格对应的两项分解')
    group(a,['全部月份','时点可分','扣除月份均值'],
        [('产量预告',[m[k]['plan'] for k in ('all','split','calendar')],TEAL),
         ('增速差',[m[k]['news'] for k in ('all','split','calendar')],BLUE)],(0,.64))
    style.text(f,[('预告包含生产信息','25 个月中，预告的平均绝对误差为\n4.68 个百分点，假定零增长为 9.55，\n照搬上一期增速为 10.82。'),
        ('时间先后要分开','29 个月中，预告前的价格变动对应\n约 +0.358。跨越发布日期的变动单列。'),
        ('仍有计量差异','实绩与预告可能使用不同基数。\n不能把增速差直接当成外生供给冲击。')])
    j.save(pdf,f)

    panels = t['cross_outlook']['panels']
    f = style.page(3,'不同统计来源','最后两个月改变了部分统计口径的方向',
        '2024 年 5 月起，三方可用同一组价格对照。2025 年 8 月和 9 月，锂业分会报告减产，另两家报告增产。',
        '43e、43h    /    两段均从 2024 年 5 月的环比开始。Mysteel 对已披露扩样的三个月换用原样本增速，其他月份按相邻吨数。')
    a = style.axis(f,'同样的价格，换用三种产量统计')
    group(a,['SMM 首报','Mysteel','锂业分会'],[(label,[panels[key]['cases'][k]['total'] for k in
        ('first','linked','other')],color) for key,label,color in
        [('before_tail','截至 2025 年 7 月',BLUE),('all','截至 2025 年 9 月',TEAL)]],(-.15,.45))
    style.text(f,[('一条生产线与全国合计','锂云母减产时，锂辉石代工与柔性产线\n仍有增量。各方未公开完整可比厂名。'),
        ('统计范围改变了什么','2025 年 2 月 Mysteel 原样本减产 4.2%，\n扩样后却增产 0.8%。'),
        ('回到原 34 次变化','前 17 次固定，后 17 次逐月取最不利\n口径，协方差得分仍为正。早段缺少\n同等的多来源覆盖。')])
    j.save(pdf,f)

    v = {r['y']:r['corr'] for r in t['plant_event']['market'] if r['window']=='late' and r['n']==7
         and r['x']=='real' and not r['log_y'] and r['sample']=='as_reported'}
    f = style.page(4,'企业原始披露','全国增产时，单厂可能减产，甚至只卖库存',
        '同一组电池级现货报价下，全国产量与价格同向，红星发展提纯业务的产量和销量却与价格反向。',
        '43a 至 43c    /    图为 2023 至 2024 年的七次季度变化。价格取实际报价对数变化，数量取吨数增量。三家案例的时期和流程不同。')
    a = style.axis(f,'价格变化与季度数量增量的相关系数')
    group(a,['全国电池级\n产量','红星发展\n产量','红星发展\n销量'],
        [('',[v[k] for k in ('battery','plant','sales')],BLUE)],(-.96,1.03))
    style.text(f,[('红星发展  ·  提纯','2024 年三季度零生产，销售 80 吨。\n四季度产出 32 吨，销量为零。'),
        ('藏格  ·  盐湖提锂','2025 年三季度停产影响下，产量环比\n降约 72%，销量降约 89%。'),
        ('如鲲  ·  下游原料','2022 年进货减少约 13%，领用增加\n约 14%。库存消耗弥补了差额。')])
    j.save(pdf,f)

    h = t['delivery_gap']['studies'][:3]
    f = style.page(5,'生产与交货','把生产端的存货变化扣掉，价量联系明显减弱',
        '从 2023 年 8 月起，按月度产量减冶炼厂净增库推算出货。20 个月中，生产和推算出货有 8 次变化方向相反。',
        '43g    /    图中数量变化均除以上月产量，价格用实际月均价对数变化。取月末前最后一次调查，按无损、全额映射计算。')
    a = style.axis(f,'价格与两种数量变化的相关系数')
    group(a,['26 个月','有预告的 20 个月','时点可分的 16 个月'],
        [('生产',[r['output'] for r in h],TEAL),('推算出货',[r['dispatch'] for r in h],BLUE)],(0,.66))
    style.text(f,[('为何会弱化','产量高于预期时，生产端存货也常增加。\n20 个月中，两者相关约 +0.376。'),
        ('出货方向尚不稳定','一次移走一个月，价格与推算出货变化的\n相关在 −0.272 到 +0.181 之间。'),
        ('边界条件','未知货权、调拨与调查范围会影响推算。\n还需要逐厂交货、质押与在途记录。')])
    j.save(pdf,f)

    s = t['stock_service']['arms'][0]['thresholds']
    f = style.page(6,'留货决策','为什么模型不愿多留一吨货',
        '在零期初库存组，多留一单位货的当期边际净成本中位数相当于现货价的 5.58%。所有检查点的留货量都为零。',
        '43f    /    256 条路径，7,424 个存货决策，118,784 个后继。柱高以存续货物下期售价为分母。局部临界值不等于实测缺货损失。')
    a = style.axis(f,'若只有部分情形能避免损失，需要多大收益才值得留货')
    group(a,['所有情形','需求创新\n为正','成本创新\n为正','两者同时\n为正'],
        [('',[100*s[k]['median'] for k in ('all','demand_up','input_up','both_up')],TEAL)],(0,27),2,'%')
    style.text(f,[('分清两种库存','企业需要备料和履约。模型中的存货\n允许在今天出售与跨期持有间选择。'),
        ('事件越少，单次收益要求越高','假定下期每种情形都能避免损失，\n中位门槛约 5.70%。若两项创新同时\n为正才受益，门槛升至 22.80%。'),
        ('能支持的结论','当前合成参数下多留货不划算。\n企业账上有货，仍需核对谁能处置。')])
    j.save(pdf,f)


def workbook(t,lab,path):
    w = Workbook()
    w.remove(w.active)
    counts = {}
    def table(name,note,columns,body,fmt=None,widths=None):
        columns = columns.split()
        data = list(body)
        require(len(data)>0 and all(len(q)==len(columns) for q in data),'Column count '+name)
        counts[name] = len(data)
        return j.sheet(w,name,note,columns,widths or [17]*len(columns),data,fmt,1)
    rate = lambda n,m: {k:j.PERCENT for k in range(n,m+1)}
    dec = lambda n,m: {k:j.DEC for k in range(n,m+1)}
    def pct(v):
        return np.expm1(float(v)) if v not in ('',None) else None
    def local(k,folder,name):
        return rows(lab/folder/name,read(SOURCES[k])['local_sha256'][name])
    m = t['outlook']['stats']
    d = t['outlook_d_matched']
    table('价量方向','市场为实际价格与首报产量，模型为路径内相关。七个起点共用同一批冲击。模型使用合成参数。',
        '月数 初始库存比 市场相关 预告分项 其余分项 模拟均值 模拟中位 正相关数 路径数 模拟最大值',
        [(g['changes'],s['opening'],m[k]['actual'],m[k]['plan'],m[k]['news'],g['mean'],g['median'],
          g['positive'],g['n'],g['high']) for k,u in [('all',d),('split',d['split'])]
         for g,s in zip(u['arms'],t['stock_service']['arms'],strict=True)],{**rate(2,2),**dec(3,7),10:j.DEC})
    o = local('outlook','产量预期/核算','clock.csv')
    table('月度预告','本机使用。预告与实绩按首次归档环比录入，区间分别列示。空白为无明确数字。价格及后期底表还原为普通增速。',
        '月份 预告时间 实绩公布 实际价格涨幅 预期下端 预期上端 实绩增速 后期底表 严格窗口 预告原文 实绩原文',
        [(r['month'],r['reported'],r['release'],pct(r['real']),*[float(r[k])/100 if r[k] else None for k in ('low','high','actual_pct')],
          pct(r['book']),'是' if r['split']=='True' else '否',r['url'],r['actual_url']) for r in o],
        rate(4,8),[15,23,23,18,16,16,16,16,13,58,58])
    for k in ['月度预告']:
        for row in list(w[k].rows)[3:]:
            for cell in row[-2:]:
                cell.hyperlink = cell.value
    loc = local('cross_outlook','三方排产对照','matched.csv')
    table('三方增速','Mysteel 以当时已知上月吨数为基准。扩样调整列只在明确扩样的当月换分子。列值均为普通环比。',
        '月份 实际价格 SMM预估 SMM首报 SMM底表 Mysteel预估 相邻吨数 扩样调整 刊载环比 分会环比 明确扩样',
        [(r['month'],*[pct(r[k]) for k in ('real','smm','first','book','plan','tons','linked','printed','other')],
          '是' if r['expanded']=='True' else '未标明') for r in loc],rate(2,10))
    h = t['delivery_gap']['studies']
    table('出货敏感性','均按上月产量缩放。生产相关等于出货分项与净增库变化分项之和。出货相关单独标准化。',
        '调查日 存续率 数量月数 生产相关 出货相关 出货分项 库存分项 预期分项 增速差分项 异号次数',
        [('最近' if r['nearest'] else '月末前',r['alpha'],r['n'],r['output'],r['dispatch'],r['scaled'],
          r['flow'],r.get('plan'),r.get('deviation'),r['reversals']) for r in h],{2:j.PERCENT,**dec(4,9)})
    data = local('delivery_gap','出货代理','location.csv')
    table('月度出货推算','冶炼厂调查量，月末前取数、无损、假定全额映射。出货量是数量账推算。产量变化和出货变化均除以上月产量。',
        '月份 调查日 产量吨 生产端存量吨 推算出货吨 产量变化 出货变化 预估增幅 同向',
        [(r['month'],r['end'],*[float(r[k]) for k in ('book','balance','ship','output','change')],
          float(r['plan']) if r['plan'] else None,'是' if float(r['output'])*float(r['change'])>0 else '否')
         for r in data if r['nearest']=='False' and float(r['alpha'])==1],rate(6,8))
    table('红星提纯产销','电池级产品，单位为吨。季末库存按产销推算，仅各年末可直接对照披露量。最后一列假设无其他来源并容许产销各半吨取整。',
        '季度 产量 销量 产量减销量 推算季末存量 至少需上期货',
        [(r['period'],r['production'],r['sales'],r['production']-r['sales'],r['closed_end'],r['required_prior_t'])
         for r in t['plant_event']['flows']],widths=[17,18,18,20,22,24])
    table('报价时点','价格变化与预告、偏差的交叉分解。每列使用完整月均价与实绩的共同分母，行合计再相加还原样本相关。',
        '样本 时点 预期分项 增速差分项 合计',
        [(v['n'],name,x,y,x+y) for v in [t['outlook_endpoints']['panels'][k] for k in ('all','split')]
         for name,(x,y) in zip(('发布前','跨日或当天','发布后','平减项'),v['cells'],strict=True)],
        dec(3,5),widths=[13,24,21,22,21])
    table('模拟信息','每个窗口只列零期初库存。已知信息指额外揭示的当期创新。对给定上期状态可预测的增速与剩余项分别按路径计算，再取平均。',
        '月份数 已揭示创新 预期分项 其余分项 模拟相关均值 预期分项为正条数 总路径数',
        [(g['arms'][0]['changes'],d['labels'][r['mask']],r['forecast'],r['deviation'],g['arms'][0]['mean'],
          r['pos_forecast'],g['arms'][0]['n']) for g in (d,d['split']) for r in g['table'] if r['arm']==0],
        dec(3,5),widths=[13,40,17,17,18,23,13])
    table('如鲲原料','碳酸锂进货、领用与原料库存，以吨计。全年与半年行有重叠，禁止跨行直接合计。均价为万元每吨。',
        '期间 期初存量 进货量 领用量 期末存量 存量变化 进货均价 领用均价',
        [(r['period'],*[r[k] for k in ('open_t','received_t','issued_t','end_t','change_t','unit_received','unit_issued')])
         for r in t['order_cycle']['results']['raw']],{k:j.VOLUME for k in range(2,9)})
    table('盐湖对照','实物吨数，按累计披露倒算季度。误差栏为取整半宽。生产减销售未扣其他出入库。',
        '季度 藏格产 藏格销 蓝科产 蓝科销 藏格产误差 藏格销误差 蓝科产误差 蓝科销误差',
        [(r['quarter'],*[r[k+e] for e in ('','_radius') for k in ('z_p','z_s','l_p','l_s')]) for r in t['brine_line']['quarters']])
    table('留货门槛','每个起点均为 256 条路径。第一项分母为当期价格，其余项按受益时下期存续货物价格计。数值为各时点中位数。',
        '初始库存比 状态数 后继数 当期成本 全分支 正需求 正成本 两者同时为正',
        [(s['opening'],s['n'],s['successors'],*[s['thresholds'][k]['median'] for k in ('now','all','demand_up','input_up','both_up')])
         for s in t['stock_service']['arms']],{**rate(1,1),**rate(4,8)})
    table('原件入口','原文链接。协会部分记录只有公开页面核读结果，缺失网页指纹处留空。商业调查请遵照原始访问权限。',
        '分组 日期或代码 网址 原件SHA256',
        links(),widths=[20,22,85,76])
    table('复验记录','记录位于 docs/validation 目录。哈希按 LF 换行计算。',
        '实验 文件 SHA256',[(k,p.name,digest(p,True)) for k,p in SOURCES.items()],widths=[28,62,78])
    w.save(path)
    ck = load_workbook(path,read_only=True,data_only=True)
    try:
        require({s.title:s.max_row-3 for s in ck}==counts and counts['三方增速']==17 and
                counts['月度预告']==35 and counts['月度出货推算']==26,'Sheet length')
        for s in ck:
            for r in s.iter_rows(min_row=4):
                require(all(c.data_type!='e' for c in r),'Sheet error')
    finally:
        ck.close()
    return counts


def links():
    for name,k in zip(('红星发展','盐湖','如鲲'),KEYS[:3],strict=True):
        for key,z in read(REGISTRY[k])['sources'].items():
            yield (name,key,z['url'],z.get('sha256',z.get('hash')))
    for r in read(REGISTRY['association_check'])['rows']:
        yield ('锂业分会',r['page'],r['url'],r['html_sha256'])
    for r in read(REGISTRY['cross_outlook'])['sources']:
        yield ('Mysteel',r['reported'],r['source_url'],r['sha256'])


def run(lab,out):
    root = private_directory(out)
    t = {k:read(v) for k,v in SOURCES.items()}
    t = {k:v.get('summary',v) for k,v in t.items()}
    close(t['outlook']['stats']['all']['actual'],.4817,.00005)
    close(t['stock_service']['arms'][0]['thresholds']['now']['median'],.055816,.000001)
    with j.PdfPages(root/PDF,metadata={'Title':'排产、库存与价量关系','Author':'DSGE-LC'}) as pdf:
        chart(pdf,t)
    counts = workbook(t,lab,root/BOOK)
    sig = fingerprints([*SOURCES.values(),*REGISTRY.values(),Path(__file__).resolve(),Path(j.__file__),
                        Path(style.__file__),Path(j.__file__).with_name('dispatch_book.py'),
                        Path(j.__file__).with_name('dispatch_figures.py')])
    write_json(root/'audit.json',dict(sha256_lf=sig,pages=6,sheets=counts,files={k:digest(root/k) for k in [PDF,BOOK]}))
    print(counts)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for k in ('lab','out'):
        p.add_argument('--'+k,type=Path,required=True)
    run(**vars(p.parse_args()))
