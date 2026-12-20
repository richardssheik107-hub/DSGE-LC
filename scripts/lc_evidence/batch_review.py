"""Create the local Ch. 46 group-meeting atlas using only published, source-checked summaries."""
import argparse
from importlib import import_module
from io import BytesIO
from pathlib import Path
import warnings

import numpy as np
from matplotlib.patches import FancyArrowPatch

from . import operations_review as j
from .record import VERIFY, close, digest, private_directory, read, require

PDF = '01_订单传导、生产与库存机制.pdf'
BOOK = '02_订单传导与备货实验核对表.xlsx'
CORE = ['forward_orders', 'toll_identification', 'batch_grid', 'stock_turnover', 'lock_equivalence']
MORE = {'linear': [], 'reserve': ['reserved_grid'], 'verified': ['reserved_grid', 'batch_risk']}
N, B, G, A = j.NAVY, j.BLUE, j.TEAL, j.OCHRE
NAMES = {'now': '当月锂盐初报', 'next': '下月锂盐初报', 'spot5': '随后五个报价区间',
         'spot10': '随后十个报价区间', 'lfp': '当月材料初报'}
SIGNS = {'plan': '本月材料预告', 'surprise': '上月材料预告误差', 'joint': '本月预告（控制上月两项）',
         'published': '上月材料初报'}
LABELS = {'expanding': '逐次扩窗', 'rolling': '近八次训练', 'locked': '末六次冻结',
          'small': '惩罚 0.25', 'large': '惩罚 4', 'delayed': '早五笔行情', 'original': '原连续段',
          'summer': '训练评分都去冬季', 'off_winter': '仅去冬季评分', 'completed': '完整月后首报',
          'shared': '共同月份', 'raw': '初报代替偏差', 'season': '增设源月春节'}
TITLES = {'forward_orders': '下游材料与排产', 'toll_identification': '代工份额识别',
          'batch_grid': '分批与代工', 'stock_turnover': '货龄和交货', 'lock_equivalence': '期货与锁价',
          'batch_risk': '分批冻结验证', 'reserved_grid': '提前备货'}


def path(name):
    return VERIFY / f'lc_evidence_{name}_20261220.json'


def chosen(v):
    key = v['batch_grid']['plan']['chosen']
    result = [r for r in v['batch_grid']['cases'] if r['design'] == key]
    require(len(result) == 1 and result[0]['id'] == 9 and key == dict(
        second=.25, processing=.5, notice=0, routing=1), 'Preselected design')
    return result[0]


def collect(scope):
    data = {}
    for name in CORE + MORE[scope]:
        item = read(path(name))
        import_module('.'+name, __package__).validate(item)
        data[name] = item
    g = data['batch_grid']
    require(len(g['cases']) == 42 and not g['failures'] and
            all(r['local'][1]['shape'][2] < 0 for r in g['cases']), 'Batch solutions')
    require(g['benchmark'][1]['shape'][2] > 0 and sum(t['raw_failed'] for t in g['cases']) == 672,
            'First-order boundary')
    require(len(data['toll_identification']['duplicates']) == 18, 'Identification')
    require([r['testing'] for r in data['stock_turnover']['holdout']] == [9, 15], 'Stock splits')
    require(all(r['failed'] == 0 for r in data['lock_equivalence']['results']), 'Price hedge')
    if 'batch_risk' in data:
        require(data['batch_risk']['case'] == chosen(data)['design'], 'Frozen case')
    if 'reserved_grid' in data:
        reserved_rows(data)
    return data


def page(n, total, part, title, deck, source, caption, notes):
    fig = j.page(n, part, title, deck, source)
    fig.texts[-1].set_text(f'{n:02d}   /   {total:02d}')
    j.section(fig, .051, .654, caption)
    for y, (head, body) in zip([.65, .46, .27], notes, strict=True):
        j.note(fig, y, head, body, x=.653)
    return fig


def foot(fig, text):
    j.txt(fig, .337, .146, text, 11.7, j.GRAY, align='center')


def timing(v, n, total):
    signals = v['forward_orders']['results']
    published = signals['published']['targets']['next']['scores']
    early = v['forward_orders']['supplemental']['horizon']['results']['2']['scores']
    require(published['expanding']['n'] == 18 and early['expanding']['n'] == 13, 'Timing windows')
    f = page(n, total, '下游信息    /    时间顺序', '上月材料产量能帮助跟踪下一月的碳酸锂产量',
             '在 18 次历史回放中，加入上月磷酸铁锂产量初报，下一月锂盐增速的平均绝对误差从 10.55 降至 10.28 个百分点。',
             '来源    46c  SMM 初报与排产预告，预测日以前的矿价和现货报价。月份按业务月计，报告常在预告月内发布。',
             '加入上月材料初报后，锂盐增速预测误差下降多少', [
                 ('先看公开信息的时间', '报告披露上月材料实绩和本月锂盐排产。\n下一业务月在发报时尚未开始。'),
                 ('更早的排产预告帮助有限', '只用材料预告刚发布时能看到的信息，\n两个月后误差仅减少 0.073 个百分点。'),
                 ('价格仍缺少提前信号', '之后五个、十个报价区间均未稳定改善。\n还需要客户确认订单和变更交期的记录。')])
    tags = ['expanding', 'rolling', 'delayed', 'locked', 'off_winter']
    names = ['全部 18 次', '最近八次训练', '行情提前五笔', '末六次冻结', '剔除冬季评分']
    y = np.arange(len(tags))
    a = j.axis(f, [.18, .233, .405, .367])
    a.set(yticks=y, yticklabels=names, xticks=np.arange(5)/10, xlim=(0, .46), ylim=(4.5, -.5))
    a.grid(axis='x', color=j.LINE)
    for i, tag in enumerate(tags):
        z = published[tag]
        color = G if i == 0 else B
        a.barh(i, z['gain'], .48, color=color)
        a.text(z['gain']+.01, i, f"{z['gain']:.3f}", color=color, va='center', weight='bold', fontsize=12)
    foot(f, '单位为百分点。剔除冬季只余七次，直接预测零增长的误差更低。')
    return f


def flow(v, n, total):
    split = chosen(v)['design']
    eq = next(q for q in v['toll_identification']['pairs'] if q['pair'] == 'extra0')
    require(eq['left'] == split and eq['right']['processing'] == .8, 'Equivalent case')
    f = page(n, total, '合同结构    /    生产分工', '一笔采购分两次交付，工厂同时承担自产和受托加工',
             '用 100 单位新增采购说明第 9 号方案。第一批在下月交付，第二批再过一个月交付。每一批中有一半委托加工。',
             '来源    分批交货候选模型与代工识别检验。图中仅追踪一笔假设订单，实际生产还包括其他订单和灵活采购。',
             '从新增订单到工厂交付，单位为标准化数量', [
                 ('谁下单，谁生产', '买方可以购买成品，也可以委托加工。\n受托业务同样占用工厂设备和工时。'),
                 ('加工份额与调配成本相互影响', '把加工比例从 50% 提至 80%，同时降低\n产线调配成本系数，价量响应可以相同。'),
                 ('还需要哪些记录', '核对同一批到期数量和受托实物量，\n才能进一步区分份额与调配成本。')])
    # Keep links in figure coordinates so the same geometry is preserved in the vector PDF.
    x = [.116, .324, .524]
    for xx, name in zip(x, ('签约月', '签约后 1 个月', '签约后 2 个月'), strict=True):
        j.txt(f, xx, .567, name, 13, j.GRAY, True, 'center')
    j.line(f, .055, .535, .602)
    j.txt(f, x[0], .448, '100', 26, N, True, 'center')
    j.txt(f, x[0], .35, '新采购', 15, N, True, 'center')
    for k, q in enumerate([1-split['second'], split['second']], 1):
        amount = q*100
        xx = x[k]
        f.add_artist(FancyArrowPatch((xx-.135, .445), (xx-.072, .445), transform=f.transFigure,
                                     arrowstyle='-|>', mutation_scale=15, lw=1.6, color=j.GRAY))
        j.txt(f, xx, .445, f'交付 {amount:.0f}', 18, N, True, 'center')
        j.txt(f, xx, .342, f"自产   {amount*(1-split['processing']):.1f}", 14.5, G, True, 'center')
        j.txt(f, xx, .274, f"受托   {amount*split['processing']:.1f}", 14.5, B, True, 'center')
    j.line(f, .055, .215, .602)
    foot(f, '订单按两批相加，产量按自产和受托相加。同一吨货只计算一次。')
    return f


def market(v, n, total):
    grid = v['batch_grid']
    empirical = grid['benchmark'][1]['shape']
    main = chosen(v)['local'][1]
    f = page(n, total, '市场检验    /    价量关系', '42 组分批与代工方案都未重现实测价量同向变化',
             '后段市场的同期相关为 +0.412。预先选定的第 9 号方案为 −0.324。提前获知需求也没有消除差距。',
             '来源    分批交货一阶解。2022 年 11 月至 2025 年 9 月，扣除通胀后的月均现货与全国月产量的 34 次对数变化。',
             '横轴为同期相关，纵轴为价格领先产量一个月的相关', [
                 ('每个点都重新求解', '改变第二批比例、加工份额、调配成本及\n需求信息时点。42 组的同期相关都为负。'),
                 ('同一轮涨价可以伴随不同的产量', '第 9 号方案中，需求贡献 +0.145，经营\n成本和建设价格合计贡献约 −0.469。'),
                 ('数值精度与市场匹配分开看', '一阶解代回全幅非线性条件，首期 672 个\n检查点均超差。需单独检验高阶解。')])
    a = j.axis(f, [.108, .229, .479, .36])
    a.set(xlim=(-.61, .56), ylim=(-.18, .52), xticks=[-.5, -.25, 0, .25, .5],
          yticks=[-.1, 0, .1, .2, .3, .4, .5])
    a.grid(color=j.LINE, lw=.68)
    a.axvline(0, color=j.GRAY, lw=1)
    a.axhline(0, color=j.GRAY, lw=1)
    for notice, color in [(0,B), (1,G)]:
        x, y = np.array([[t['local'][1]['shape'][k] for k in (2,5)]
                         for t in grid['cases'] if t['design']['notice'] == notice]).T
        a.scatter(x, y, marker='o' if not notice else '^', color=color, s=52, alpha=.87,
                  edgecolors='white', lw=.4, label='提前获知需求' if notice else '当期获知需求')
    a.scatter(main['shape'][2], main['shape'][5], s=142, lw=1.7, facecolor='none', edgecolor=N)
    a.scatter(empirical[2], empirical[5], marker='D', s=96, color=A, zorder=6)
    for data, label, dst, color in [(empirical, '市场实测', (.14,.427), A), (main['shape'], '9 号', (-.137,-.102), N)]:
        a.annotate(label, xy=(data[2],data[5]), xytext=dst, color=color, weight='bold', fontsize=12,
                   arrowprops=dict(arrowstyle='-', shrinkB=9, color=color, lw=1.2))
    a.legend(loc='upper left', framealpha=.95, facecolor='white', edgecolor='none', fontsize=11.5)
    foot(f, '每种信息时点各 21 组。部分方案的价量响应相同，散点会重合。')
    return f


def turnover(v, n, total):
    st = v['stock_turnover']
    f = page(n, total, '库存核对    /    真实调查', '固定货龄规则解释不了冶炼厂库存的变化',
             '调查库存分为可自由调配、留给客户履约和客户自有三类。单看总量，多种分法都能配平。固定每批货的留存率后，误差明显增大。',
             '来源    46d  冶炼厂调查，2023 年 7 月至 2025 年 9 月。前段拟合固定比例，后段用当月实绩产量重构库存。',
             '库存误差除以当月产量后的均方根，单位为百分比', [
                 ('同一总量可对应不同货权', '若允许两个月内发货且不逐单核对，零机动\n和正机动库存都能与实物总账相符。'),
                 ('对照只需知道上月存量', '2025 年前九个月，沿用上月库存误差约为\n9.55%，固定货龄规则最低仍有 25.46%。'),
                 ('加上真实的交付要求', '若每吨非机动货都须有已下订单接收，\n还要核对生产日、发运日和货权转移日。')])
    a = j.axis(f, [.19, .231, .404, .373])
    groups = ['沿用上月库存','沿用库存产量比','固定货龄规则']
    a.set(yticks=range(3), yticklabels=groups, xticks=[0,10,20,30], xlim=(0,39.5), ylim=(2.48,-.49))
    a.grid(axis='x',color=j.LINE)
    for t, h in enumerate(st['holdout']):
        color = G if t == 0 else B
        low, high = holdout_range(h)
        for k, val in enumerate([h['stock']['rmse'], h['ratio']['rmse'], low]):
            y = k+(.14 if t else -.14)
            a.barh(y, val*100, .221, color=color, label=f"末 {h['testing']} 个月" if k == 0 else None)
            a.text(val*100+.8, y, f'{val*100:.2f}', color=color, va='center', fontsize=11.5,weight='bold')
    a.legend(ncol=2, frameon=False, loc='lower center', bbox_to_anchor=(.4, .949),fontsize=11.4)
    foot(f, '两个检验期重叠。固定规则取各期限、各机动量假设中的最低误差。')
    return f


def holdout_range(h):
    errors = [n for r in h['curves'] for n in (r['zero']['rmse'], *r['R7']['rmse'])]
    return min(errors), max(errors)


def reserved_rows(v):
    bundle = v['reserved_grid']
    chosen_values = bundle['scope']['chosen']
    cases = [t for t in bundle['cases'] if all(t['design'][k] == value for k, value in chosen_values.items()
             if k != 'advance')]
    require([r['id'] for r in cases] == [8, 26, 44, 62, 80] and
            [r['id'] for r in cases if r['support']['min_relevant'] <= 0] == [44, 62, 80], 'Reserves')
    require(len(bundle['cases']) == 90 and not bundle['failures'] and
            all(r['local'][1]['shape'][2] < 0 for r in bundle['cases']), 'Reservation moments')
    return cases


def reservations(v, n, total):
    rows = reserved_rows(v)
    f = page(n, total, '备货决策    /    货权', '机动库存降到零时，厂里仍有等待交付的货',
             '固定第二批占比 25%、受托比例 50%。把到期货物的一部分提前一个月备妥，分别核算企业机动货、履约货和客户货。',
             '来源    46g  预付备货候选模型。只列各方案确定性锚，星号表示一阶检查发现部分冲击历史下的库存条件可能失效。',
             '确定性锚的期末库存占当月产量，按提前备货比例分组', [
                 ('备货越多，机动部分越少', '从零提前备货升至一半，机动库存占产量\n的比例从 6.57% 降到 1.72%。'),
                 ('机动库存为零的两组', '提前备货 75% 和 100% 时，实物库存仍为\n产量的 29.67% 和 39.24%。'),
                 ('适用范围仍受约束', '44 号可能越过正库存边界。62、80 号可能\n不满足零库存的最优条件，仍需分段求解。')])
    a = j.axis(f, [.107, .249, .48, .309])
    a.set(xlim=(-.6,4.6), ylim=(0,46), yticks=range(0,41,10))
    a.grid(axis='y', color=j.LINE)
    base = np.zeros(5)
    for k, col, label in (('free', G, '企业机动'), ('reserved', B, '卖方履约'), ('customer', '#9AB9CA', '客户货')):
        values = np.array([r['anchor'][k] for r in rows])*100
        a.bar(range(5), values, width=.54, bottom=base, color=col, label=label)
        base += values
    ticks = [f"{r['design']['advance']:.0%}" + (' *' if r['support']['min_relevant'] <= 0 else '')
             for r in rows]
    a.set_xticks(range(5), ticks)
    for i, (r, tick) in enumerate(zip(rows, a.get_xticklabels(), strict=True)):
        close(base[i], 100*r['anchor']['total'])
        if r['support']['min_relevant'] <= 0:
            tick.set_color(A)
        a.text(i, base[i]+1.4, f"{base[i]:.2f}", ha='center', color=N, weight='bold', fontsize=11.7)
    a.legend(loc='lower center', ncol=3, bbox_to_anchor=(.5,.975), frameon=False, fontsize=11.2)
    foot(f, '由左至右分别为 8、26、44、62、80 号。柱顶标示库存总量占比（%）。')
    return f


def hedge(v, n, total):
    group = v['lock_equivalence']
    f = page(n, total, '套保决策    /    实物合同', '下月交货时，实物锁价可以替代部分期货头寸',
             '假设合同按同一期货报价锁价，交割品级和支付日期相同，企业可以自由调整头寸。实物货款变化和期货结算变化相互抵消。',
             '来源    46e  交付与锁价等价性检验。沿用上一轮 10 号 R7 经济，三个比例使用同一批冲击，每组 552 个决策点。',
             '三方平均期货头寸，正数为多头，负数为空头', [
                 ('锁价越多，交易所头寸越小', '全部锁价后，产业方空头从 0.400 降至\n0.314。下游多头从 0.433 降至 0.347。'),
                 ('次月锁价有适用条件', '金融方头寸、现货、期货及生产决策保持\n一致。若有预付或额外保证金，需另算。'),
                 ('两个月的货不一定能照此处理', '第二月期货报价尚未确定。在 256 个终点\n的例子里，滚动一期期货无法完全复制。')])
    a = j.axis(f, [.11,.235,.483,.329])
    a.set(ylim=(-.52, .52), yticks=[-.4,-.2,0,.2,.4], xlim=(-.51, 2.51))
    a.grid(axis='y', color=j.LINE)
    a.axhline(0, color=N, lw=1)
    for m, (k, col, label) in enumerate([('I',B,'产业方'),('D',G,'下游'),('trader',A,'金融方')]):
        a.bar(np.arange(3)+.214*(m-1), [w['means'][k] for w in group['results']], .185, color=col, label=label)
    a.legend(loc='lower center', ncol=3, bbox_to_anchor=(.5,.963), frameon=False, fontsize=11.2)
    a.set_xticks(range(3), ['完全浮价','一半锁价','全部锁价'])
    foot(f, '头寸单位为模型标准化碳酸锂数量，三方合计为零。')
    return f


def failed_validation(v, n, total):
    b = v['batch_risk']
    rows = list(b['paths'].values())
    fails = sum(t['failed'] for t in rows)
    trials = sum(t['n'] for t in rows)
    f = page(n, total, '冻结政策    /    数值边界', '分批方案在部分检查点未达到原有数值标准',
             f'第 9 号候选方案。路径合计 {trials:,} 次评价，{fails:,} 次未通过。首期 16 种创新和单独的两层分支核算另列入核对表。',
             '来源    分批交货七阶政策。阈值按预设原式、结算和经济可行条件分别检查。数值误差不能解释为对市场的预测误差。',
             '各组路径中未通过检查的次数与全部次数', [
                 ('冻结后重新评价', '同一政策用于当期和下一期决策。每个\n状态展开 16 个一步分支。'),
                 ('区分初始库存', '另用同一组新冲击，分别从零、一倍和\n一点五倍稳态库存出发，检查跨月误差。'),
                 ('保留失败案例', '冲击响应表保留模拟值及状态标记。\n本页不把超差路径当成已验证的机制。')])
    x = [.055,.272,.371,.467,.60]
    vals = [('实验','未通过','总计','峰值残差','最小余量')]
    for label, key in zip(('稳态起点','零起点','一倍起点','1.5 倍起点','需求配对','成本配对'),
                          ('anchor','other0','other1','other1.5','demand','material'), strict=True):
        t = b['paths'][key]
        vals.append((label,f"{t['failed']}",f"{t['n']}",f"{t['peak']:.1e}",f"{t['floor']:.1e}"))
    for i, line in enumerate(vals):
        y = .583 - i*.059
        for k, val in enumerate(line):
            c = A if i and k == 1 and int(val) else N if not i else j.INK
            j.txt(f,x[k],y,val,12,c,not i or c == A,'left' if k == 0 else 'right')
        j.line(f,.055,y-.029,.603)
    foot(f, '每个路径点都需满足原式精度、结算精度以及正的可行余量。')
    return f


def response(v, n, total):
    b = v['batch_risk']
    if not b['selected_pass']:
        return failed_validation(v, n, total)
    rows = b['responses']
    def curve(shock, key):
        return np.array([q['response'] for q in rows if q['shock'] == shock and q['variable'] == key])*1e4
    increments = [curve(k, 'q')[0] for k in ('demand', 'material')]
    checks = sum(t['n'] for t in b['paths'].values())
    require(increments[0] > 0 > increments[1] and min(curve(k, 'spot')[0] for k in ('demand','material')) > 0,
            'Recheck observed signs before reusing the headline')
    f = page(n, total, '分批模型    /    冻结验证', '需求与成本冲击都推高当月价格，产量反应方向相反',
             '仅核对第 9 号分批方案。第 0 月为冲击当月，响应为正向创新相对随机基准的差。两条路径随后使用相同的随机冲击。',
             '来源    9 号分批模型七阶复核。每类冲击 16 对历史，基准为正负创新等权平均。合成参数，纵轴为模型水平差乘一万。',
             '现货和产量在 12 个月内的平均响应', [
                 ('当期产量的反应', f'按图中尺度，需求增加使产量上升\n{increments[0]:.2f}，成本上升使产量下降 {abs(increments[1]):.2f}。'),
                 ('受托加工的反应有时滞', '本期到期量由此前订单决定。当期新增\n订单分成两批，在下一月及再下一月到期。'),
                 ('数值与市场检验分开', f'冻结后，{checks:,} 个路径点达到原式容差。\n这些结果只适用于检查到的状态和冲击。')])
    for i, (key, name) in enumerate([('spot','现货价格'), ('q','总产量')]):
        a = j.axis(f, [.103+i*.275, .249, .211, .295])
        a.set(xlim=(-.3,11.3), xticks=[0,3,6,9,11])
        a.grid(axis='y',color=j.LINE)
        a.axhline(0, color=j.GRAY, lw=.92)
        a.set_title(name, fontsize=13, color=N, weight='bold', pad=8)
        for shock, color, style, marker in [('demand',G,'-','o'), ('material',A,'--','s')]:
            y = curve(shock,key)
            a.plot(range(len(y)), y, color=color, lw=2.1, linestyle=style, marker=marker, markersize=4.3)
    j.txt(f, .21, .15, '需求创新为正（实线）', 12, G, True, 'center')
    j.txt(f, .476, .15, '成本创新为正（虚线）', 12, A, True, 'center')
    return f


def builders(v):
    pages = [timing, flow, market]
    if 'batch_risk' in v:
        pages.append(response)
    pages.append(turnover)
    if 'reserved_grid' in v:
        pages.append(reservations)
    return pages + [hedge]


def figures(buf, v):
    pages = builders(v)
    with warnings.catch_warnings(), j.PdfPages(buf, metadata={'Title':'碳酸锂订单传导、生产与库存机制'}) as pdf:
        warnings.filterwarnings('error', message='Glyph .*')
        for i, make in enumerate(pages, 1):
            f = make(v, i, len(pages))
            try:
                f.canvas.draw()
                renderer = f.canvas.get_renderer()
                for node in f.texts:
                    bounds = node.get_window_extent(renderer).transformed(f.transFigure.inverted())
                    require(bounds.x0 > .022 and bounds.x1 < .975 and bounds.y0 > .015 and bounds.y1 < .986,
                            'Figure margin '+node.get_text())
                pdf.savefig(f)
            finally:
                j.plt.close(f)
    saved = j.PdfReader(buf).pages
    require(len(saved) == len(pages) and all(len(p.extract_text()) > 146 for p in saved), 'PDF text')


def workbook(stream, v):
    book = j.Workbook()
    first = book.active
    first.title = '阅读导航'
    index = []
    checks = {}
    def add(name, origin, description, heads, records, percent=(), sci=(), widths=None, digits=4):
        sheet = first if name == first.title else book.create_sheet(name)
        sheet.sheet_view.showGridLines = False
        sheet.sheet_view.zoomScale = 88
        headings = heads.split()
        sheet.append([name+'    /    碳酸锂期现价格形成机制研究'])
        sheet.append([description])
        sheet.append(headings)
        for record in records:
            require(len(record) == len(headings), 'Sheet width '+name)
            sheet.append(record)
        size = sheet.max_row
        require(size > 3, 'Empty sheet')
        checks[name] = (size, len(headings))
        if sheet != first:
            index.append([name, origin, size-3, description])
        for k in (1,2):
            sheet.merge_cells(start_row=k,start_column=1,end_row=k,end_column=len(headings))
        for i, col in enumerate(headings,1):
            sheet.column_dimensions[j.get_column_letter(i)].width = (
                (widths or {}).get(i,max(16,2*len(col)+6)))
        for i, row in enumerate(sheet.iter_rows(),1):
            sheet.row_dimensions[i].height = ([34,48,32][i-1] if i<=3 else 42 if sheet == first else 28)
            for k, c in enumerate(row,1):
                bg = {1:N,2:j.PALE,3:G}.get(i,'#F3F7F8' if i%2 == 0 else '#FFFFFF')
                c.fill = j.PatternFill('solid',fgColor=bg[1:])
                linked = sheet == first and k == 1 and i > 3
                c.font = j.Font(name='Microsoft YaHei',size=14 if i==1 else 10.5,
                                color='FFFFFF' if i in (1,3) else B[1:] if linked else j.INK[1:],
                                bold=i in (1,3) or linked, underline='single' if linked else None)
                c.alignment = j.Alignment(vertical='center', indent=1, wrap_text=True)
                if i > 3 and isinstance(c.value,(int,float)):
                    require(np.isfinite(c.value), 'Nonfinite cell')
                    if k in percent:
                        c.number_format = '0.00%'
                    elif k in sci:
                        c.number_format = '0.000E+00'
                    elif isinstance(c.value,float):
                        c.number_format = '#,##0.'+'0'*digits
        sheet.auto_filter.ref = 'A3:'+j.get_column_letter(len(headings))+str(size)
        sheet.freeze_panes = 'B4'
        sheet.sheet_properties.pageSetUpPr.fitToPage = True
        sheet.page_setup.orientation = 'landscape'
        sheet.page_setup.paperSize = sheet.PAPERSIZE_A3
        sheet.page_setup.fitToWidth = 1
        sheet.page_setup.fitToHeight = 0
        sheet.print_title_rows = '1:3'
        if sheet != first:
            sheet['A1'].hyperlink = j.Hyperlink(ref='A1',location="'阅读导航'!A1")
        return sheet

    fo = v['forward_orders']
    primary = []
    for key, run in fo['results'].items():
        for target, d in run['targets'].items():
            for mode, r in d['scores'].items():
                primary.append([SIGNS[key], NAMES[target], LABELS[mode], r['n']] +
                               [r.get(k) for k in ('mae','with_mae','gain','wins','direct','rmse','with_rmse')])
    add('材料与锂盐','46c','误差改善为基准减扩展。数量用环比百分点，价格用对数差乘百。少于四次只报数量。详见 46c 各基准控制项。',
        '信号 目标 检验 次数 基准绝对误差 加入后误差 改善 改善次数 简单预测误差 基准均方根 加入后均方根',primary,
        widths={1:34,2:27,3:27})
    extra = fo['supplemental']
    ahead = []
    for h, x in extra['horizon']['results'].items():
        for key, r in x['scores'].items():
            ahead.append([int(h), LABELS[key], r['n']] + [r.get(k) for k in
                          ('mae','with_mae','gain','wins','direct','rmse','with_rmse')])
    add('提前发布检验','46c','从磷酸铁锂预告发布时点重新训练。间隔按两种产品的目标月计算，未使用事后发布的数据。单位为百分点。',
        '月数 对照 次数 基准绝对误差 加入后误差 改善 改善次数 零增长误差 基准均方根 加入后均方根',
        ahead, widths={2:30})
    transfers = []
    for key, label in [('early','含锂盐排产'), ('daily','日均增速输入'),
                       ('no_plan','去锂盐排产'), ('frozen','后五期冻结')]:
        q = extra['trials'][key]
        for source, text in [('y','SMM 初报'),('book','后续底表'),('steel','Mysteel 总量'),('original','原样本分子')]:
            s = q['cross']['scores'][source]
            transfers.append([label,text,s['n'],s['mae'],s['with_mae'],s['gain'],s['wins'],s['direct']])
    add('换源对照','46c','在共同目标月使用同一组 SMM 训练结果，改变产量评估来源。扩样时原样本口径仅替换当月分子。单位为百分点。',
        '模型 评价值 共同月数 基准误差 加入上月材料后 改善 改善次数 零增长误差', transfers,widths={1:23,2:23})
    split = chosen(v)['design']
    add('订单示意','分批交付','每 100 单位假设订单中的两次到期额。加工比例以到期量为分母，未计另行发生的灵活采购。',
        '签约后月数 当期到期额 自产交付 受托交付 受托比例',
        [[i, q*100,(1-split['processing'])*q*100,split['processing']*q*100,split['processing']]
         for i,q in enumerate([1-split['second'], split['second']],1)],(5,),widths={1:24,2:24})
    ident = []
    for r in v['toll_identification']['pairs']:
        x, y = r['left'], r['right']
        close(x['routing']*x['processing']**2,y['routing']*y['processing']**2)
        ident.append([r['pair'],x['second'],x['processing'],x['routing'],y['processing'],y['routing'],
                      x['routing']*x['processing']**2, r['differences']['moments'],r['toll_difference'],
                      r['fee_difference']])
    add('加工识别','46f','两套方案的调配系数乘加工比例平方相同。价量矩最大差接近零，受托数量和加工费可以不同。差值为模型单位。',
        '比较组 第二批甲乙 甲加工比例 甲调配系数 乙加工比例 乙调配系数 共同乘积 价量矩最大差 加工量最大差 加工费最大差',
        ident,(2,3,5),(8,),digits=6)
    def shape(z):
        return [*z['sd'], *z['shape'][2:]]
    grid = v['batch_grid']
    add('实测基准','全国月度市场','按每段月均现货和月产量的相邻对数变化计算，价格经 CPI 平减。跨期项使用全窗标准差，不跨分界点。',
        '月份 变化数 价格标准差 产量标准差 同期相关 价格自相关 产量自相关 价领先量 量领先价',
        [[label,q['n'],*shape(q)] for label,q in zip(['2020.01 至 2022.10','2022.11 至 2025.09'],
                grid['benchmark'], strict=True)], (3,4),widths={1:29})
    def design(x):
        d = x['design']
        return [x['id'],'提前一月' if d['notice'] else '当月', d['second'],d['processing'],d['routing']]
    add('分批方案','42 组一阶解','数字 9 为事先选定方案。各窗按同一实测口径重算模型矩。每组首期 16 点代回全幅条件，此处不能据一阶解宣布非线性通过。',
        '编号 需求信息 第二批比例 加工比例 调配系数 窗口 价格标准差 产量标准差 同期相关 价格自相关 产量自相关 价领先量 量领先价 首期超差点',
        [[*design(x),label,*shape(x['local'][i]),x['raw_failed']] for x in grid['cases']
            for i,label in enumerate(('前段','后段'))], (3,4,7,8))
    add('同期分解','42 组一阶解','后段同期相关由需求、经营成本和建设价格三部分相加。路径相关中位数与按期望样本协方差标准化所得的相关定义有别。',
        '编号 同期相关 需求贡献 成本贡献 建设价格贡献 模拟条数 正相关条数 路径相关中位 自产相关中位',
        [[x['id'], x['local'][1]['shape'][2], *x['local'][1]['contribution'], x['simulation']['full']['n'],
          x['simulation']['full']['positive'], x['simulation']['full']['quantile'][1],
          x['simulation']['own']['quantile'][1]] for x in grid['cases']])
    st = v['stock_turnover']
    results = []
    for hold in st['holdout']:
        for k, ref in [('stock','沿用上月库存'),('ratio','沿用上月比值')]:
            z = hold[k]
            results.append([hold['start'],hold['testing'],ref, None,z['rmse'],z['rmse'],z['observed'],z['volatility']])
        for t in hold['curves']:
            z = t['zero']
            results.append([hold['start'],hold['testing'],'机动量为零',t['life'],z['rmse'],z['rmse'],
                            z['observed'],z['volatility']])
            results.append([hold['start'],hold['testing'],'八条 R7 路径',t['life'],*t['R7']['rmse'],
                            t['R7']['observed'][0],None])
    add('库存重构','46d','误差为库存差额除以当月产量后的均方根。波动为库存变动除以上月产量的标准差。八条 R7 路径显示误差范围，不合并报告单一波动。',
        '起始月 月数 假设 最长交期月 误差最低 误差最高 实测波动 重构波动',results,(5,6,7,8),widths={3:23})
    def clock(x):
        return ['月末以前' if x['calendar']=='prior' else '最接近月末',x['survival']]
    add('货龄分配','46d','固定规则列最差一期误差占产量的下界，变动规则列相邻批次留存率差的最低峰值。机动上限按 R7 峰值的倍数计算。',
        '调查时点 存续率 最长月数 机动货处理 规则 机动量零 R7最低 R7最高 一倍内 两倍内',
        [[*clock(t),t['life'],'新货' if t['mode']=='fresh' else '滚存','固定' if t['target']=='uniform_error' else '变动',
          t['zero'],*t['R7x8'],t['up_to_cap'],t['up_to_double']] for t in st['grid']], (2,6,7,8,9,10))
    add('订单覆盖','46d','订单下界假定机动上限为一倍，空白为无法由两批已下订单覆盖。机动下界放开订单上限另算，二者不要求同时达到。',
        '调查时点 存续率 第二批比例 当期加工比 订单峰值下界 机动峰值下界 单删最低 单删最高',
        [[*clock(t),t['second'],t['processing'],t['order_floor'],t['unbounded']['full'],
          *t['unbounded']['leave']] for t in st['order_check']], range(2,9))
    if 'reserved_grid' in v:
        rr = v['reserved_grid']['cases']
        add('备货锚点','46g','机动、履约和客户货为确定性锚库存占当月产量。后三列价量统计为后段一阶结果。橙色标记图册选取的五组。',
            '编号 需求信息 第二批比例 加工比例 调配系数 备货比例 机动 履约 客户货 总库存 库存分支 同期相关 价领先量 量领先价',
            [[*design(r),r['design']['advance'],*[r['anchor'][q] for q in ('free','reserved','customer','total')],
              '内点' if r['branch']=='interior' else '零机动', *[r['local'][1]['shape'][t] for t in (2,5,6)]]
             for r in rr],(3,4,6,7,8,9,10))
        for row in reserved_rows(v):
            cell = book['备货锚点'].cell(row['id']+4, 1)
            require(cell.value == row['id'], 'Anchor label')
            cell.fill = j.PatternFill('solid',fgColor='FADAC4')
        add('备货边界','46g','边界为一阶诊断。全部符号界限非正时存在违反风险。抽样未越界不排除其他路径越界。原式另在首期 16 个冲击点检验。',
            '编号 备货比例 机动下界 对偶下界 最低相关余量 反例数 抽样越界路径 总路径 首期超差点 原条件峰值',
            [[r['id'],r['design']['advance'],r['support']['lower']['free'],r['support']['lower']['dual'],
              r['support']['min_relevant'],r['support']['witnesses'],r['support']['crossed'],
              v['reserved_grid']['scope']['paths'],r['raw_failed'],r['peak']] for r in rr],(2,),(3,4,5,10))
    if 'batch_risk' in v:
        b = v['batch_risk']
        label = dict(spot='现货', forward='期货', q='总产量', own='自产业务', toll='受托加工', planned='下月排产',
                     c='新增采购', due='本期到期', open_book='未交付量', inv='机动库存', delivered='实物交付',
                     ds='灵活用量', j='新开工', capacity='有效产能', fee='加工费', consumption_i='产业方消费',
                     consumption_d='下游消费', mix_cost='调配支出')
        group = dict(anchor='锚点起步', other0='零库存', other1='一倍库存', demand='需求配对', material='成本配对')
        group['other1.5'] = '一点五倍库存'
        add('分批冻结验证','分批高阶','第 9 号分批模型。首期检查 16 个冲击点。另用跨月与配对实验检查冻结政策，数值结论只涵盖被检状态。',
            '检查 评估点 超差点 最大残差 结算误差 最小余量 后段相关 机动库存峰值',
            [[group.get(name, name), r['n'],r['failed'],r['peak'],r['settlement'],r['floor'],r.get('pooled'),r.get('stock_peak')]
             for name,r in {**b['impact'],**b['paths']}.items()], (8,), (4,5,6),widths={1:20})
        gate = '抽查各组通过' if b['selected_pass'] else '验证未通过，保留诊断值'
        add('分批冲击响应','分批高阶','9 号方案。'+gate+'。正负创新等概率，基准取两者均值。第 0 月为冲击后首次决策。模型原始水平，标准误只反映模拟误差。',
            '冲击 月份 变量 正创新条件均值 负创新条件均值 随机基准 正向响应 模拟标准误',
            [['需求' if r['shock']=='demand' else '经营成本',r['month'],label[r['variable']],r['plus'],r['minus'],
              r['base'],r['response'],r['mc_se']] for r in b['responses']],sci=(7,8),digits=8,
            widths={3:21,4:22,5:22,6:20,7:20,8:20})
        add('分批两层分支','分批高阶','路径 0 三个检查点分别展开两层冲击。共用原始需求和成本过程，阈值为 1e-8。',
            '路径 起点月 两层分支 绝对误差 是否通过',
            [[t['path'],t['t'],t['branches'],t['absolute'],'是' if t['absolute']<=b['plan']['raw'] else '否']
             for t in b['direct']],sci=(4,),widths={1:20,2:20,3:20,4:22,5:20})
    lock = v['lock_equivalence']
    add('次月锁价','46e','第 44 轮 10 号冻结政策。头寸为 552 次决策均值。货款变化为所有后继中的最大绝对值。金额与数量用模型单位。',
        '锁价比例 产业持仓 下游持仓 金融持仓 平均承诺 后继数 超差点 货款变化 产业抵消误差 下游抵消误差 原式峰值',
        [[r['fraction'],*[r['means'][k] for k in ('I','D','trader','C')],r['successors'],r['failed'],
          r['max_branch_transfer'],r['offset']['seller'],r['offset']['buyer'],r['foc']['full']]
         for r in lock['results']],(1,),(8,9,10,11),digits=6)
    z = lock['two_month']
    add('两个月锁价','46e','同一状态的两层冲击树。缺口以中间期资金需求衡量，不能解读为商品定价误差。报价为边际无差异价格。',
        '第一层分支 终点数 均方根缺口 最大缺口 产业报价 下游报价 报价差',
        [[z['n'],z['second_branches'],z['rms'],z['maximum'],*z['direct'],z['spread']]],sci=(3,4,7),digits=8,
        widths={5:22,6:22})
    add('来源核对','公开摘要','文件相对仓库 docs/validation，哈希将换行规范为 LF。逐期商业原件和模拟私有文件未写入本表。',
        '研究内容 汇总文件 SHA256',[[TITLES[name],path(name).name,digest(path(name),True)] for name in v],
        widths={1:25,2:60,3:90})
    add('阅读导航','目录','点击蓝色表名进入各表，点击表顶标题返回。企业调查、合成政策和可行性界限分别列示。',
        '核对表 对应实验 行数 读数说明', index, widths={1:25,2:22,3:11,4:104})
    for i, row in enumerate(index,4):
        first.cell(i,1).hyperlink = j.Hyperlink(ref='A'+str(i), location="'"+row[0]+"'!A1")
    book.save(stream)
    check = j.load_workbook(stream)
    try:
        require({s.title:(s.max_row,s.max_column) for s in check} == checks, 'Workbook shape')
        require(all(s.freeze_panes == 'B4' and s.auto_filter.ref for s in check), 'Reader navigation')
        require(all(c.data_type not in ('e','f') for s in check for row in s for c in row), 'Static values')
        close(check['实测基准']['E5'].value,grid['benchmark'][1]['shape'][2])
        close(sum(check['订单示意'].cell(k,2).value for k in [4,5]),100.)
        if 'reserved_grid' in v:
            close(check['备货锚点'].cell(48,10).value,reserved_rows(v)[2]['anchor']['total'])
        if 'batch_risk' in v:
            require(check['分批冲击响应'].max_row == 435, 'Response rows')
    finally:
        check.close()
    return checks


def run(out, scope='verified'):
    data = collect(scope)
    pdf, xlsx = BytesIO(), BytesIO()
    figures(pdf, data)
    checks = workbook(xlsx, data)
    dest = private_directory(out)
    print(len(builders(data)), 'pages,', len(checks), 'worksheets')
    for name, buffer in [(PDF, pdf), (BOOK, xlsx)]:
        with (dest / name).open('xb') as f:
            f.write(buffer.getvalue())
        print(name, digest(dest / name))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--scope', choices=MORE, default='verified')
    cli.add_argument('--out', type=Path, required=True)
    args = cli.parse_args()
    run(args.out, args.scope)
