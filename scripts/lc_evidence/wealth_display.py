"""Local, read-only presentation of the phase-five receipt and typed numerical tables."""

from io import BytesIO
from math import ceil, floor, log10
from pathlib import Path

from openpyxl import Workbook, load_workbook
from openpyxl.styles import Font, PatternFill
from openpyxl.worksheet.hyperlink import Hyperlink

from .dispatch_book import GOLD, NAVY as DARK, TEAL as GREEN, sheet
from .dispatch_figures import BLUE, GRAY, INK, NAVY, ORANGE, PALE, TEAL, Line2D, PdfPages, frame, note, plt
from .record import HERE, ROOT, read, require

PLAN = read(HERE / "wealth_scope.json")
LABEL = {
    "old": "原政策持续同向", "constant": "新政策持续同向", "fixed": "原失败状态",
    "children": "对应后继状态", "turn": "中途全部反向", "release": "恢复随机抽取", "iid": "独立随机路径",
}
TERMS = {"on_delivery": "当期支付", "defer": "下期结清", "equal_consumption": "两期消费相等"}
LINES = {"benchmark": "合成基准", "first": "第一线", "second_profile_quarters": "第二线 · 季度",
         "second_installation_then_trial": "第二线 · 试料"}
EXIT = {"synthetic": "合成月率", "mean_32y": "平均 32 年", "mean_10y": "平均 10 年",
        "mean_5y": "平均 5 年"}
EULER = ("E35.bond_euler_WID[0]", "E35.bond_euler_WID[1]", "E35.bond_euler_WID[2]", "E35.bond_euler_F")
SCI = "0.00E+00"
PCT = "0.00%"


def line(f, y, a=.055, b=.945):
    f.add_artist(Line2D([a, b], [y, y], color=GRAY, lw=1))


def page(n, title, intro, source):
    f = plt.figure(figsize=(13.8, 8.2))
    note(f, .055, .942, "碳酸锂期现价格形成机制研究     /     第五阶段", 11, TEAL, True)
    note(f, .945, .942, ("随机政策验证", "建设与开工", "库存与贸易")[n - 1], 11, INK, True, "right")
    note(f, .053, .86, title, 23, NAVY, True)
    note(f, .055, .792, intro, 13, INK)
    line(f, .082)
    note(f, .055, .045, source, 10, INK)
    note(f, .945, .045, f"结构与求解复核    /    {n:02d}", 10, TEAL, True, "right")
    return f


def status(r):
    if r["visited"] != r["planned"]:
        return "未走完"
    if r["max_raw"] > PLAN["raw"] or r["max_settlement"] > PLAN["settlement"]:
        return "超差"
    if r["failures"] or min(r["minima"].values()) <= 0:
        return "未通过"
    return "通过"


def groups(record):
    group = {"old": {**record["old"], "histories": record["old"]["trajectories"]}, **record["samples"]}
    for k in LABEL:
        yield k, group[k], k not in ("fixed", "children")


def policy(record):
    samples, old = record["samples"], record["old"]
    same, iid = samples["constant"], samples["iid"]
    bad = [LABEL[k] for k in ("turn", "release") if status(samples[k]) != "通过"]
    heading = "持续同向检验通过" if status(same) == "通过" else "持续同向检验仍有失败"
    heading += "，冲击改变方向后仍有失败" if bad else "，两组冲击切换检验通过"
    f = page(1, heading,
             f"同一组持续冲击下，修正财富近似前后的最大原条件残差分别为 {old['max_raw']:.2e} 和 {same['max_raw']:.2e}。",
             "冻结政策复算    /    原条件容差 1e-8，结算容差 1e-12    /    工作簿「政策验证」「财富与约束」")
    rows = list(groups(record))
    for x, s in ((.055, "样本"), (.236, "最大原条件残差 ÷ 容差"), (.562, "倍数"), (.646, "失败点 / 检查点"),
                 (.79, "失败路径 / 总数"), (.91, "判定")):
        note(f, x, .70, s, 11, INK, True, "left" if x <= .236 else "center")
    line(f, .667)
    ratios = [r["max_raw"] / PLAN["raw"] for k, r, paths in rows]
    lo = min(-1, floor(log10(min(x for x in ratios if x > 0))))
    hi = max(1, ceil(log10(max(ratios))))
    x = lambda v: .236 + .275 * (log10(v) - lo) / (hi - lo) if v > 0 else .236
    step = .054
    for power in range(lo, hi + 1):
        pos = x(10**power)
        f.add_artist(Line2D([pos]*2, [.28, .665], lw=1.2, color=INK if not power else GRAY,
                            ls="--" if not power else "-"))
        note(f, pos, .255, f"{10**power:g}", 10, INK, not power, "center")
    for i, (k, r, paths) in enumerate(rows):
        y, val = .634 - step*i, ratios[i]
        col = TEAL if status(r) == "通过" else ORANGE
        note(f, .055, y, LABEL[k], 12, NAVY, k in ("old", "constant", "iid"))
        f.add_artist(Line2D([x(1), x(val)], [y]*2, lw=2.4, color=col))
        f.add_artist(Line2D([x(val)], [y], marker="o", color=col, ms=7))
        note(f, .562, y, f"{val:.3g}", 11, col, True, "center")
        note(f, .646, y, f"{r['failures']:,} / {r['visited']:,}", 11, NAVY, False, "center")
        path_text = f"{r['failed_histories']} / {r['histories']}" if paths else "—"
        note(f, .79, y, path_text, 11, NAVY, False, "center")
        note(f, .91, y, status(r), 12, col, True, "center")
    note(f, .055, .183, f"每条路径计划 {PLAN['horizon']} 个月，每个状态核对全部 16 个一期分支。旧失败点和后继按点计数，虚线表示原条件容差。", 12)
    note(f, .055, .124, f"独立随机组共 {iid['histories']} 条路径，{iid['failed_histories']} 条未通过。其余各组用于压力检验或开发复核，不宜合并计算失败概率。", 12, INK)
    return f


def construction(r):
    g = r["gestation"]
    dates, arr = g["construction_months"], g["e07_spectrum_minimum"]
    n = g["project_cases"]
    f = page(2, "沿用原开工成本，延长建设期后出现更优的开工安排",
             f"永兴两条生产线分开计时，建设期为 {min(dates)} 至 {max(dates)} 个月。{n} 组线性爬坡试算中，有 {g['both_signs_better']} 组在正、反两种调整下都能增加期末消费。",
             "永兴投用窗口    /    E07 开工成本、E16 投资条件、E33 生产者预算    /    工作簿「建设情景」「单方调整」")
    note(f, .055, .692, "开工成本的最小曲率随建设期下降", 15, NAVY, True)
    note(f, .055, .642, "仅考察贴现开工成本，浅蓝区域为项目日期范围", 11, INK)
    ax = frame(f, [.102, .274, .427, .32])
    lags = sorted(map(int, arr))
    vals = [arr[str(k)] for k in lags]
    ax.axvspan(min(dates)-.5, max(dates)+.5, color=PALE, zorder=-1)
    ax.bar(lags, vals, color=[BLUE if k == 3 else TEAL if a > 0 else ORANGE for k, a in zip(lags, vals)], width=.68)
    ax.axhline(0, lw=.9, color=INK)
    ax.set(xlim=(.3, max(lags)+.7), ylim=(-.22, .23), yticks=[-.2, -.1, 0, .1, .2],
           xticks=[1, 3, 5, 7, 8, 10, 12, 14, 17])
    ax.set_xlabel("建设期（月）", labelpad=8, fontsize=11)
    note(f, .575, .692, "怎样检查生产者会不会改变计划", 15, NAVY, True)
    note(f, .575, .616, "先在固定价格下调整新开工", 13, BLUE, True)
    note(f, .575, .548, f"连续 {g['shifted_starts']} 个月前后错开，峰值偏离原开工量 {g['peak_fraction']:.0%}。\n产量随有效产能变化，保持利用率不变。", 12)
    note(f, .575, .445, "再检查预算、借款下界和期末状态", 13, BLUE, True)
    note(f, .575, .373, f"此前消费不变，期末恢复原有资产和产能。\n最小消费增益折现后为 {g['min_gain']:.2e} 个最终品单位。", 12)
    note(f, .575, .268, "最后检查爬坡权重", 13, BLUE, True)
    note(f, .575, .199, f"给定内点稳态条件，{g['negative_bound']} 组情景的总成本曲率\n上界为负，已包括调产成本和单调爬坡。", 12)
    note(f, .055, .125, "合成基准建设期为 3 个月。长建设期下应先复核在建项目对新开工成本的影响，再求解随机政策。", 12, INK)
    return f


def trade(r, t):
    b = r["buffer"]
    example = b["example_at_parity_five_pct_Q"]
    f = page(3, "贸易收支能够配平，持有库存仍需满足最优条件",
             f"在合成稳态，现货和期货价格相同。按当前贴现、损耗和仓储成本计算，正库存要求一期期货升水超过 {b['entry_basis_pct']:.2f}%。",
             "合成参数，两期收支试算    /    E24 库存互补、E35 债券条件、E38 资源清算    /    工作簿「库存边界」「贸易收支」")
    note(f, .055, .692, "库存越多，持有最后一单位所需的升水越高", 14, NAVY, True)
    note(f, .055, .64, "边际收益等于边际成本时的期货升水率（%）", 11, INK)
    d = t["buffer_inventory.csv"]
    ax = frame(f, [.108, .317, .365, .28])
    ax.plot([100*x["amount_over_Q"] for x in d], [x["basis_pct_for_equality"] for x in d],
            color=TEAL, lw=2.4, marker="o", ms=5)
    ax.set(xlim=(-3, 103), xticks=[0, 25, 50, 75, 100])
    ax.set_xlabel("库存量 / 月产量（%）", labelpad=8, fontsize=11)
    note(f, .526, .692, "进口月产量的 5%，次月出口剩余库存", 14, NAVY, True)
    note(f, .526, .64, "固定生产与耗用，边境按现货价结算，期末清偿外债。", 11, INK)
    for x, s in zip((.526, .706, .807, .905), ("支付方式", "首期消费", "债券残差", "库存对偶")):
        note(f, x, .569, s, 11, INK, True, "left" if x == .526 else "center")
    line(f, .54, .526)
    for i, (key, title) in enumerate(TERMS.items()):
        a = example[key]
        y = .503 - i*.067
        note(f, .526, y, title, 11.4, NAVY, True)
        for x, val, ok in ((.706, a["cI"][0], a["cI"][0] > 0), (.807, a["E35_I"], False), (.905, a["E24_dual"], False)):
            if val is None:
                note(f, x, y, "—", 12, INK, False, "center")
            else:
                col = TEAL if (ok if x == .706 else abs(val) < 1e-8) else ORANGE
                note(f, x, y, f"{val:.5f}" if x == .706 else f"{val:.2e}", 11, col, True, "center")
    line(f, .33, .526)
    note(f, .526, .263, "当期支付使生产者消费为负，无法计算贴现因子。\n两期消费相等时债券条件成立，库存对偶仍为正。", 11.5)
    note(f, .055, .16, f"{b['two_date_cases']} 组试算中有 {b['nonpositive_cases']} 组至少一期消费非正。引入净进口时，要同时说明谁收付款、谁持有对外资产和最终品如何清算。", 12, INK)
    return f


def grid(book, title, subtitle, names, widths, body, formats=None, color=GREEN):
    sheet(book, title, subtitle, names.split(), widths, body, color=color, freeze=1)
    ws = book[title]
    ws["A1"] = f"结构与求解复核    /    {title}"
    for row in ws.iter_rows(min_row=4):
        for i, cell in enumerate(row, 1):
            if formats and i in formats and cell.value is not None:
                cell.number_format = formats[i]
            if cell.value in ("通过", "超差", "未通过", "未走完", "消费非正", "可改善", "正消费"):
                ok = cell.value in ("通过", "正消费")
                cell.font = Font(name="微软雅黑", size=10, bold=True, color=GREEN if ok else GOLD)
                cell.fill = PatternFill("solid", fgColor="DFF4EF" if ok else "FFEBD6")
    return ws


def policy_book(book, r):
    groups_list = list(groups(r))
    grid(book, "政策验证", "原政策为 R7C，候选政策为 R7C-W。每个点重算 16 个一期分支。原条件上限 1e-8，结算上限 1e-12。按点核对的两组不计路径。",
         "样本 计划点数 已查点数 失败点数 路径数 失败路径 最大原残差 容差倍数 最大结算误差 判定",
         [24, 12, 12, 12, 12, 12, 17, 13, 17, 13],
         [[LABEL[k], x["planned"], x["visited"], x["failures"], x["histories"] if paths else None,
           x["failed_histories"] if paths else None, x["max_raw"], x["max_raw"]/PLAN["raw"],
           x["max_settlement"], status(x)] for k, x, paths in groups_list],
         {7: SCI, 8: "0.000", 9: SCI})
    grid(book, "财富与约束", "列出四类债券欧拉条件的绝对残差上限。消费变化以确定性锚为基准。库存距离为（启动期货价 − 当前期货价）÷ 现货价，包含超差点。",
         "样本 工资家庭 生产者 下游 金融家庭 生产者消费最低变化 生产者消费最高变化 距库存边界最小值",
         [23, 16, 16, 16, 16, 19, 19, 18],
         [[LABEL[k], *[x["max_euler"][j] for j in EULER], *x["range_cI_rel"], x["min_distance"]/100]
          for k, x, paths in groups_list if k != "old"],
         {**{i: SCI for i in range(2, 6)}, 6: PCT, 7: PCT, 8: PCT})
    keys = ["inventory_gap", "capacity", "collateral", "wealth", "next_wealth", "debt", "consumption", "J"]
    grid(book, "最小余量", "各列独立取最小值，可能来自不同状态。零库存分支需要库存对偶严格为正。财富指金融家庭结算后的净金融财富。",
         "样本 库存对偶 产能余量 抵押余量 当期财富 后继财富 借款余量 消费 新开工",
         [23] + [15]*8, [[LABEL[k], *[x["minima"][j] for j in keys]] for k, x, paths in groups_list],
         {i: SCI for i in range(2, 10)})


def project_book(book, r, t):
    g = r["gestation"]
    rows = t["gestation.csv"]

    def key(x):
        return [LINES[x["line"]], x["L"], x["R"], x["extra_month"], EXIT[x["exit"]]]

    labels = "产线 建设月数 爬坡月数 宽限月数 退出情景 "
    w = [21, 10, 10, 10, 15]
    grid(book, "建设情景", "永兴两条线分开设定时点，采用线性爬坡示例。K 为有效产能，J 为新开工。产量、价格和开工使用模型单位。原条件通过仅为候选稳态。",
         labels + "月退出率 新开工J 产能K 产量Q 价格P 利用率 原条件残差",
         w + [12, 12, 12, 12, 12, 12, 15],
         [[*key(x), *[x[k] for k in ("delta", "J", "K", "Q", "P", "utilization", "raw")]] for x in rows],
         {6: "0.0000%", 11: PCT, 12: SCI}, DARK)
    grid(book, "单方调整", "折现增益来自期末消费变化。两种调整均增加消费即记可改善。总曲率上界涵盖给定内点条件下的单调爬坡，负值说明这个调整方向仍可改善。",
         labels + "开工曲率 总曲率 总曲率上界 正向增益 反向增益 借款余量 最终状态误差 判定",
         w + [11, 11, 12, 14, 14, 12, 14, 15],
         [[*key(x), *[x[k] for k in ("starts_curvature", "net_curvature", "upper_all_g", "pv_gain_plus",
                                       "pv_gain_minus", "min_debt_slack", "max_terminal")],
           "可改善" if min(x["pv_gain_plus"], x["pv_gain_minus"]) > 0 else "未发现改善"] for x in rows],
         {9: SCI, 10: SCI, 12: SCI}, DARK)
    grid(book, "开工成本", "E07 只包含开工相关成本。最小曲率低于零提示非凸，主体是否存在可行且更优的选择见「单方调整」。",
         "建设月数 最小曲率 日期范围 符号", [20, 24, 34, 30],
         [[int(k), v, "项目情景" if int(k) in g["construction_months"] else
           "合成基准" if int(k) == g["benchmark"]["L"] else "其他时长", "负" if v < 0 else "非负"]
          for k, v in sorted(g["e07_spectrum_minimum"].items(), key=lambda pair: int(pair[0]))], color=DARK)


def buffer_book(book, t):
    grid(book, "库存边界", "固定贴现、借款松弛、期货最优条件成立时的边际等式。零库存适用不等式，首行给出边界。正库存量为假设值。",
         "库存与月产量之比 库存量 边际持有成本 临界升水率 临界期货价 持有成本现值",
         [24, 20, 20, 21, 20, 20],
         [[x["amount_over_Q"], x["inventory"], x["marginal_pv_cost"], x["basis_pct_for_equality"]/100,
           x["required_forward"], x["pv_cost"]] for x in t["buffer_inventory.csv"]], {1: PCT, 4: PCT, 6: SCI}, GOLD)
    trades = t["buffer_trade.csv"]
    prefix = "支付方式 价差 进口占月产量 时期 "
    widths = [20, 10, 13, 9]

    def key(x):
        return [TERMS[x["terms"]], x["spread"], x["amount_over_Q"], x["t"]]

    grid(book, "贸易收支", "第 0 期进口入库，第 1 期出口余量。价差使进口单价上浮、出口单价下浮。贸易损益和外部资产归生产者，净出口与对外债权可为负，货币量均用最终品计。",
         prefix + "净进口 库存 对外付款 贸易损益 期初净债权 期末净债权 最终品净出口 生产者消费",
         widths + [13]*8, [[*key(x), *[x[k] for k in ("net_imports", "inventory", "lc_payment", "trade_income_I",
                  "old_external_claim", "new_external_claim", "net_final_exports", "consumption_I")]] for x in trades],
         {2: PCT, 3: PCT, **{i: SCI for i in range(5, 13)}}, GOLD)
    grid(book, "账务与最优条件", "仅首期有后继。任一期消费非正时，债券与库存两列留空。正消费上界为该支付方式下进口量占月产量的严格上限，假设没有外债上限。",
         prefix + "最大账务误差 未列外账的预算差 未列净出口的资源差 债券条件残差 库存对偶 正消费上界 两期消费",
         widths + [16, 17, 17, 15, 15, 14, 16],
         [[*key(x), *[x[k] for k in ("max_error", "budget_I_without_external_account",
                  "resource_without_final_exports", "E35_I_to_next", "E24_dual_to_next", "limit_over_Q")],
           "正消费" if x["positive_both"] else "消费非正"] for x in trades],
         {2: PCT, 3: PCT, **{i: SCI for i in range(5, 10)}, 10: PCT}, GOLD)


def comparisons(book, r):
    grid(book, "冲击切换", "前段保持同一组符号，再分别全部反向或恢复随机。首个失败时点从 0 计，空白表示该组无失败。随机后段重复编号从 0 起。",
         "样本 同向月数 重复编号 路径数 失败路径数 首个失败时点 失败点数 最大原残差",
         [23, 15, 15, 15, 15, 16, 15, 18],
         [[LABEL[x["kind"]], *[x[k] for k in ("prefix", "repeat", "paths", "failed", "first_h", "failures", "peak")]]
          for x in r["switches"]], {8: SCI})
    grid(book, "短期配对", "追加试验，同向期结束后再抽取 24 个月。两套政策分别推进各自的状态，各前段长度的后续创新相同。只统计实际复核的配对路径。",
         "同向月数 每套路径数 原失败路径 新失败路径 仅原失败 仅新失败 原失败点数 新失败点数 原最大残差 新最大残差",
         [13, 13, 14, 14, 13, 13, 14, 14, 15, 15],
         [[x[k] for k in ("prefix", "paths", "parent_failed_paths", "candidate_failed_paths",
                           "only_parent_fails", "only_new_fails", "parent_failures", "candidate_failures",
                           "parent_peak", "candidate_peak")] for x in r["paired"]], {9: SCI, 10: SCI})
    grid(book, "同状态对照", "同一起点按各自政策重算。选择原政策失败点、新政策切换失败点及独立组各批次的最大残差点。末列为生产者欧拉条件用 60 位精度重新求和的差异。",
         "选点来源 检查点 原通过 新通过 共同失败 仅原失败 仅新失败 原最大残差 新最大残差 逐点复核差 高精度差异",
         [21, 10, 10, 10, 12, 12, 12, 15, 15, 15, 15],
         [[LABEL[key], *[x[k] for k in ("n", "old_passed", "new_passed", "both_failed", "old_only_failed",
                 "new_only_failed", "old_max_raw", "new_max_raw", "max_scalar_gap", "max_decimal_gap")]]
          for key, x in r["same_state"]["groups"].items()], {k: SCI for k in range(8, 12)})


def workbook(record, t):
    book = Workbook()
    book.remove(book.active)
    ws = grid(book, "复核索引", "点击左栏跳转。三类检验分别对应冻结随机政策、确定性稳态的单方调整、固定产量和耗用的两期收支。所有数量均来自合成参数。",
              "工作表 检验内容 解释范围", [25, 50, 62], [
                  ["政策验证", "同向、切换、随机和失败状态复算", "每一组单列。只有独立随机路径按整条路径独立抽取。"],
                  ["财富与约束", "四类主体的债券最优条件及消费变化", "超差点同样纳入统计，不以消费正值代替方程检验。"],
                  ["最小余量", "库存、产能、抵押、消费与偿付", "最小余量属于有限样本，不能保证无限期可行。"],
                  ["冲击切换", "同向若干个月后反向或恢复随机", "分开列示不同时长和后段重复，首个失败时点从 0 计。"],
                  ["短期配对", "同一串后段创新下的两政策对照", "追加实验。每套政策分别推进，按配对路径比较。"],
                  ["同状态对照", "两套政策从相同状态重新计算", "按失败或较大残差选点，不能用来估算总体失败概率。"],
                  ["建设情景", "项目日期组合与稳态原条件", "给定企业时间窗口，未将项目时长用于随机政策。"],
                  ["开工成本", "开工调整成本的曲率", "单独检查建设期对跨期开工成本的影响。"],
                  ["单方调整", "保持价格及利用率不变的生产者偏离", "期末回到原资产和实物状态，同时检验预算和债务余量。"],
                  ["库存边界", "启动库存的条件升水", "给定价格、损耗、仓储费用和利率，未作行业校准。"],
                  ["贸易收支", "净进口、贸易收入与最终品支付", "对外资产与国内债券分列，期初和期末对外净资产为零。"],
                  ["账务与最优条件", "逐期核对账务和生产者最优条件", "没有对外部借贷作最优选择，未求解开放经济均衡。"],
              ])
    policy_book(book, record)
    comparisons(book, record)
    project_book(book, record, t)
    buffer_book(book, t)
    for cell in ws["A"][3:]:
        require(cell.value in book.sheetnames, "Workbook destination missing")
        cell.hyperlink = Hyperlink(ref=cell.coordinate, location=f"'{cell.value}'!A1")
        cell.font = Font(name="微软雅黑", size=11, bold=True, underline="single", color=GREEN)
        ws.row_dimensions[cell.row].height = 42
    out = BytesIO()
    book.save(out)
    book.close()
    out.seek(0)
    check = load_workbook(out, read_only=True, data_only=True)
    try:
        require(check["建设情景"].max_row == 3 + len(t["gestation.csv"]) and
                check["贸易收支"].max_row == 3 + len(t["buffer_trade.csv"]), "Workbook row counts")
    finally:
        check.close()
    return out.getvalue()


def render(out_dir: Path, record: dict, tables: dict):
    """Save two new local files. Refuse to replace a previous run."""
    out = Path(out_dir).resolve()
    require(not out.is_relative_to(ROOT) or out.is_relative_to(ROOT / "local"), "Private display path")
    pdf_path, xlsx_path = out / "结构与求解复核.pdf", out / "结构与求解明细.xlsx"
    require(not pdf_path.exists() and not xlsx_path.exists(), "Display already exists")
    pdf_bytes = BytesIO()
    with PdfPages(pdf_bytes, metadata={"Title": "碳酸锂期现价格形成机制研究 · 结构与求解复核"}) as doc:
        for draw in (lambda: policy(record), lambda: construction(record), lambda: trade(record, tables)):
            f = draw()
            try:
                doc.savefig(f)
            finally:
                plt.close(f)
    data = workbook(record, tables)
    out.mkdir(parents=True, exist_ok=True)
    for path, content in ((pdf_path, pdf_bytes.getvalue()), (xlsx_path, data)):
        with path.open("xb") as file:
            file.write(content)


if __name__=="__main__":
    import argparse
    from . import buffer, gestation, wealth_run
    from .record import digest

    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--tables", required=True, type=Path)
    cli.add_argument("--out", required=True, type=Path)
    args = cli.parse_args()
    report = wealth_run.validate(read(args.tables/"audit.json"))
    for key, value in report["local_sha256"].items():
        require(digest(args.tables/key)==value, "Local inputs changed")
    summary, detail = gestation.run()
    b, t = buffer.compute()
    require(summary==report["gestation"] and b==report["buffer"], "Structural checks changed")
    render(args.out, report, {"gestation.csv":detail, **t})
