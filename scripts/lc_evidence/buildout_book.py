"""Make a private, values-only workbook from the verified buildout archive."""
import argparse
from io import BytesIO
from pathlib import Path

from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill

from .dispatch_book import GOLD, NAVY, TEAL, sheet
from .record import ROOT, close, digest, read, require, rows

EXIT = {"no_exit":"无退出", "mean_32y":"均寿命32年", "mean_10y":"均寿命10年",
        "mean_5y":"均寿命5年", "synthetic":"合成设定"}
RULE = {"installation_then_trial":"安装后试车", "profile_quarters":"投运季度"}
COUNTRY = {"chile":"智利", "argentina":"阿根廷", "both":"两国合计"}
PCT = "0.000%"
TON = "#,##0.00"


def tab(book, title, note, cols, widths, records, color=TEAL, pct=(), tonnes=(), freeze=2):
    sheet(book, title, note, cols, widths, records, color, freeze)
    ws = book[title]
    ws["A1"] = "第三阶段    /    " + title
    ws.row_dimensions[2].height = 49
    for line in ws.iter_rows(min_row=4):
        for c in line:
            if c.column in pct:
                c.number_format = PCT
            elif c.column in tonnes:
                c.number_format = TON
            if c.value in ("超界", "不相容", "超出"):
                c.fill = PatternFill("solid", fgColor="FFEBD6")
                c.font = Font(name="微软雅黑", color=GOLD, size=10, bold=True)


def projects(book, info):
    p = info["project"]
    tab(book, "项目时点", "永兴两条线与安居试用同一爬坡时长。永兴以 2021 年 3 月为条件起点，宽限指达产期限延后月数。"
        "安居以试车或首袋内检作为投用假设。三线交集只说明时间上允许。",
        ["永兴二线依据","宽限\n月","安居投用月","安居满权月份\n2024年","两线组合数","永兴两线\n相容组合数","三线相容\n组合数","可共用时长\n月"],
        [21,11,17,20,15,17,16,18],
        [[RULE[v["yx_rule"]],v["slack"],v["anju_first"],"5—6 月" if v["end_source"]=="annual_H1" else "7—9 月",
          v["pairs"],v["yx_possible"],v["joint_possible"],"、".join(map(str,v["common_ages"])) or "无"]
         for v in p["timing"]], NAVY)
    tab(book, "永兴累计服务", "假设开工一个单位，投用前不提供服务。逐月累加存续率乘爬坡权重，从开工月算起。"
        "单位为满权服务月。采用无宽限时点组合，界值未必能达到，不代表实际产量。",
        ["二线时点依据","产线","退出假设","观察期（月）","组合数","累计服务下界（月）","累计服务上界（月）"],
        [21,13,20,17,13,24,24],
        [[RULE[v["yx_rule"]],"一线" if v["line"]=="first" else "二线",EXIT[v["exit"]],
          v["horizon"],v["combinations"],v["infimum"],v["supremum"]] for v in p["service"]], NAVY)
    tab(book, "安居爬坡", "每行包括 5 个满权月份与 5 种退出假设。严格相容要求爬坡权重处于 0 与 1 之间且不下降，同时覆盖两年集团产量。"
        "外部补量按两年相同吨数或相同比例各自求最低需求，再列 25 种情形的范围。路线和 2023 年均按 2 万吨/年。",
        ["投用月","2024年新增\n吨/年","锂辉石路线\n约束","情形数","严格相容\n零补量","线性爬坡\n零补量相容","最低补量\n最小值（吨）","最低补量\n最大值（吨）","最低比例\n最小值","最低比例\n最大值"],
        [15,16,15,11,14,16,17,17,15,15],
        [[v["first"],v["new_2024"],"加入" if v["condition"]=="route" else "不加",v["cases"],v["annual_strict"],
          v["linear_ok_annual"],*v["ton_range"],*v["share_range"]] for v in p["tests"]],
        NAVY, pct=(9,10), tonnes=(7,8))
    tab(book, "爬坡精度", "仅检验锂辉石路线的容量约束。按开工率允许误差的半宽，列出被排除的极限阶跃个数。"
        "最大可容规模要求容纳所有单调路径，按 ±0.5 个百分点核算。末列从 0.5 起搜，目标为 2 万吨/年。",
        ["投用月","退出假设","最紧阶跃月","受限数\n±0.5百分点","受限数\n±0.75百分点","受限数\n±1百分点","最大可容规模\n吨/年","所需误差半宽\n百分点"],
        [16,19,17,17,17,17,20,19],
        [[v["first"],EXIT[v["exit"]],v["tightest"],v["blocked_half"],v["blocked_three_quarters"],
          v["blocked_one"],v["guaranteed_t"],v["minimum_half_pp"]] for v in info["frontier"]["conditional_limits"]],
        NAVY, tonnes=(7,))


def company(book, info, tables):
    observed = {int(v["年度"]):int(v["产量吨"]) for v in tables["天齐产销率复核"]
                if v["来源"]=="TQ2025" and v["产品"]=="碳酸锂"}
    data = []
    for v in info["project"]["annual"]:
        q = observed[v["year"]]
        close(v["min_outside"],max(0.,q-v["maximum"]))
        data.append([v["year"],v["first"] if v["new"] else "仅旧厂",
                     "整月" if v["clock"]=="whole_months" else "自然日",v["new"],q,
                     v["maximum"],v["min_outside"],v["min_fraction"],v["new_weight_needed"]])
    tab(book, "天齐年产上限", "集团碳酸锂产量含委外。旧厂按 34,500 吨/年，安居假设投用后立即满负荷。"
        "最低缺口是此假设下模型上限外的数量，无法据此确定委外规模。所需权重超过 100% 表示仅靠期内新增能力无法补齐。",
        ["年份","安居投用假设","时点算法","新增规模\n吨/年","披露产量\n吨","假设上限\n吨","最低缺口\n吨","占披露量","新增能力\n所需权重"],
        [12,19,14,16,16,17,16,16,18],data, GOLD,pct=(8,9),tonnes=(6,7))
    labels = [("天齐四品与制造业","四品合计减制造业","左四品合计吨","右化学原料及化学制品制造业吨"),
              ("天齐产量范围","环境报告减制造业","左锂化工品产量吨不含奎纳纳","右制造业产量吨"),
              ("天齐重合两品跨版","新版减旧版","左吨","右吨")]
    tab(book, "天齐披露对照", "按实物吨核对，四品合计不换算碳酸锂当量。环境报告排除奎纳纳。新版募集说明书另列期现销售口径。"
        "差额均为左列减右列，超界表示显示精度不足以解释。",
        ["年份","核对范围","产品","指标","左列（吨）","右列（吨）","差额（吨）","半步界（吨）","与零相容"],
        [12,23,15,11,17,17,16,17,15],
        [[r["年度"],label,r.get("产品","多产品"),r.get("指标","产量"),float(r[x]),float(r[y]),
          float(r["差额吨"]),float(r["半步界吨"]),"相容" if r["显示精度可容零"]=="True" else "不相容"]
         for name,label,x,y in labels for r in tables[name]], GOLD,tonnes=(5,6,7))


def brine(book, tables):
    tab(book, "蓝科产能", "蓝科采用盐湖工艺。公告年产能假设全年可用，分别按四等份、季度日历天数分配。"
        "年化下界由单季产量的显示精度下界折算，仅检验分配规则。2025 年仅核至三季度。",
        ["季度","产量来源","产能来源","季天数","年产能对照\n吨/年","季产量下界\n吨","四等份下界\n吨/年","日历下界\n吨/年","四等份","日历法"],
        [14,13,13,11,16,17,17,17,12,12],
        [[r["quarter"],r["pdf"],r["nameplate_source"],int(r["days"]),int(r["annual_comparator_t"]),
          float(r["output_floor_t"]),float(r["equal_annual_floor_t"]),float(r["calendar_annual_floor_t"]),
          *["超界" if r[k]=="True" else "未超" for k in ("exceeds_equal","exceeds_calendar")]]
         for r in tables["蓝科年度分摊检验"]], GOLD,tonnes=(6,7,8))
    tab(book, "蓝科库存", "缺口等于期末库存减期初库存，再减区间产量、加销量。重叠区间共用原始披露端点，不能累加。"
        "按最低绝对缺口降序排列，末列表示单独使该区间相容所需的显示误差倍数。",
        ["起点季末","终点季末","跨季数","缺口（吨）","取整界（吨）","最低绝对缺口（吨）","所需倍数","核对"],
        [15,15,12,16,18,24,16,15],
        [[r["opening"],r["closing"],int(r["periods"]),float(r["gap_t"]),float(r["allowance_t"]),
          float(r["minimum_abs_t"]),float(r["required_multiple"]),"超界" if float(r["minimum_abs_t"]) else "未超"]
         for r in sorted(tables["蓝科库存跨期约束"],key=lambda x:-float(x["minimum_abs_t"]))], GOLD)


def trade(book, market):
    tab(book, "贸易在途", "各窗口从 2025 年 1 月开始，测试 0 至 3 个月固定时滞和所列区间。"
        "例如 0—1 表示可跨当月及次月到货。缺行保留未知，能配平只表明存在一种发运分配。",
        ["来源地","截至月份","直接报告\n月数","汇总月数","缺行月数","相容区间（月）","到货 ±0.5 吨时相容区间（月）"],
        [15,15,13,13,14,35,35],
        [[COUNTRY[v["country"]],v["end"],v["reported"],v["aggregate"],v["no_row"],
          *["、".join(x.replace("-","—") for x in v[k]) or "无" for k in ("feasible","feasible_half_t")]]
         for v in market["timing"]], TEAL)
    tab(book, "货源与库存", "以中国到货统计为准。各期库存介于调查值与上限倍数乘调查值之间。"
        "列出各情景下表观消失量及占比下界的范围。末列取情景中最小倍数。两国合计单独计算，各国下界不能相加。含 2025 年 9 月的窗口使用取整数据。",
        ["起月","止月","货源","库存上限\n倍数","情景数","数量下界\n最小（吨）","数量下界\n最大（吨）","占比下界\n最小值","占比下界\n最大值","下界可为零\n所需最小倍数"],
        [14,14,15,14,11,17,17,15,15,18],
        [[*market["windows"][v["window"]],COUNTRY[v["origin"]],v["cap"],v["scenarios"],
          *v["floor_t"],*v["min_share"],min(v["zero_cap"])] for v in market["origin_bounds"]],
        TEAL,pct=(8,9),tonnes=(6,7))


def build(inputs):
    inputs = Path(inputs)
    audit = inputs/"audit.json"
    info = read(audit)
    require(info["row_counts"].keys()==info["local_sha256"].keys(), "Incomplete audit")
    tables = {}
    for name, sha in info["local_sha256"].items():
        require(Path(name).name==name and name.endswith(".csv"), "Unexpected input path")
        table = rows(inputs/name,sha)
        require(len(table)==info["row_counts"][name], "Changed table length")
        tables[Path(name).stem] = table
    book = Workbook()
    book.properties.title = "碳酸锂 · 建设与市场边界"
    book.properties.creator = "DSGE-LC"
    book.remove(book.active)
    require(not info["model_changed"] and not info["estimated"], "Scope changed")
    p, b, market = info["project"], info["brine"], info["market"]
    stock = b["inventory"]
    adjust, = stock["single_adjustment"]
    factor = b["nameplate"]["fixed_2024_2025"]["1"]["min_factor"]
    sample = [r for r in p["tests"] if r["condition"]=="route" and r["new_2024"]==20000]
    overview = [["建设时点","相容组合",
                 "永兴二线投运的两种口径分别与安居的试车、首袋内检对照。先看三线能否共用一种爬坡时长。"]]
    for v in sample:
        overview.append(["安居投用假设",v["first"],f"按新增产能 2 万吨/年并加入工艺路线约束，{v['cases']} 组中有 "
                         f"{v['annual_strict']} 组可同时覆盖 2023 与 2024 年集团产量，线性爬坡有 {v['linear_ok_annual']} 组。"])
    overview += [["天齐集团","统计范围","募集说明书的产品表包含委外加工。集团产量与自有设备上限之间的差距，无法分配到具体工厂。"],
                 ["蓝科产能","所需份额合计",f"2024 年和 2025 年前三季若共用固定季度份额，最低合计为 {factor:.2%}。"
                  "各年分别分配可行，跨年沿用同一比例无法解释全部产量。"],
                 ["蓝科库存",f"{stock['failures']} / {stock['spans']} 个区间超界",
                  f"若仅有一次调整，发生在 {adjust['quarter']}，需增加 {adjust['low_t']:g} 至 {adjust['high_t']:g} 吨。"
                  "差额来源未明，不作采购或损耗归因。"]]
    for r in tables["天齐产销率复核"]:
        if r["允许显示半步后相容"]=="False":
            overview.insert(4, ["天齐产销率", r["年度"]+"年"+r["产品"], f"{r['来源']} 披露 {r['披露产销率百分数']}%，复算为 "
                               f"{float(r['复算产销率百分数']):.2f}%，取整不足以解释差异。"])
    for v in market["origin_bounds"]:
        if v["window"]=="main26" and v["origin"]=="both":
            start, end = market["windows"][v["window"]]
            lo,hi = v["min_share"]
            overview.append(["智利与阿根廷",f"库存上限 {v['cap']:g} 倍",
                             f"{start} 至 {end}，两国货源在全国表观消失量中的占比下界随口径变化，为 {lo:.3%} 至 {hi:.3%}。"])
    overview.append(["本地核验",f"{len(tables)} 份表", "各表已核对 SHA256 和行数。清单 audit.json 的 SHA256 前 20 位为 "
                     +digest(audit)[:20]+"。"])
    tab(book, "概览", f"核算截至 {info['last_month']}。各项检验均以指定的时间、口径和约束为前提。"
        "未改动模型或估计参数。本表含非公开核算数据，仅用于本机复核。",
        ["主题","检验条件","主要发现与读表提示"],[22,25,86],overview,NAVY,freeze=0)
    projects(book,info)
    company(book,info,tables)
    brine(book,tables)
    trade(book,market)
    return book


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs",required=True,type=Path)
    parser.add_argument("--out",required=True,type=Path)
    opts = parser.parse_args()
    target = opts.out.resolve()
    require(target.suffix.lower()==".xlsx" and not target.is_relative_to(ROOT)
            and not any((p/".git").exists() for p in target.parents), "Private workbook outside repository only")
    require(not target.exists(), "Use a fresh filename")
    stream = BytesIO()
    build(opts.inputs).save(stream)
    with target.open("xb") as handle:
        handle.write(stream.getvalue())
    print(target.name, digest(target))


if __name__ == "__main__":
    main()
