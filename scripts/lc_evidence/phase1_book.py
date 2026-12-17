"""Local-only workbook and a bilingual field catalogue for the 17 December release."""

from math import isclose
import re

from .record import require

# One field can belong to multiple files. Units refer to the printed values in the CSVs.
COLUMNS = """month 统计月份
monthly_spot 月均现货价
quote_days 月内现货报价天数
sc6_usd 锂精矿到岸报价
fx_fred FRED月均汇率
book_t 底表产量
installed_gwh 动力电池装车量
lfp_t 磷酸铁锂产量
ncm_t 三元材料报告量
stock_t 调查库存
survey 库存调查日
receipts_lots 仓单手数
receipt_date 仓单日期
imports_t 进口量
exports_t 出口量
net_t 净进口量
trade_source 贸易来源版本
cn_schedule 海关计划日
cn_posted 海关实际发布日
un_first_mark 联合国新增标记日
rounded_report 取整转述日
original_value_verified 贸易首值已核实
first_t 首报绝对量
published_at 首报时间
first_mom_pct 首报环比
case_t 单月替换口径产量
later_t 后报产量
paired_t 同版总产量
report 工艺报告编号
report_date 工艺报告日
sc_t 锂辉石产量
sc_pct 锂辉石开工率
mica_t 锂云母产量
mica_pct 锂云母开工率
salt_t 盐湖产量
salt_pct 盐湖开工率
recycle_t 回收产量
sum_gap_t 四工艺之和减总量
Q_log 锂辉石产量变化
U_log 锂辉石开工变化
Q_total_log 同版总量变化
implied_status 隐含产能区间关系
cpi 消费价格指数
cpi_date CPI发布日
fx_daily_mean 月内汇率均值
ore 矿石投入
acid 四川硫酸投入
ash 纯碱投入
naoh 液碱投入
power 平段电力投入
cost 名义五项投入
real_cost 平减五项投入
acid_review 硫酸环比核查
cost_floor 已知来源最晚日
acid_date 硫酸公布日
alkali_date 液碱末次公布日
cost_vintage_verified 成本时点已核实
contract 合约
quote_date 主报价日
spot 当日现货
close 收盘价
settle 结算价
days_to_expiry 剩余天数
dlog_cost 实际五项投入变化
source_key 首报来源编号
source_url 首报链接
source_sha256 首报文件指纹
early_or_same_day 不晚于月末发布
level_half_t 吨数显示半步长
rate_half_pp 环比显示半步长
ytd_t 年内累计
later_key 后报编号
later_report 后报日期
later_url 后报链接
wk_t 周报核对量
wk_key 周报编号
wk_page 周报页码
wk_url 周报链接
paired_report_t 同版总产量
paired_report_date 同版报告日
paired_report_key 同版编号
paired_report_url 同版原文
first_book_gap 首报底表差超精度
material_first_book_gap 同时超一吨和精度
post_month_dispersion 后报量有分歧
early_matches_book 月内估算与底表相同
dated_tables 各版量与报告日
ytd_diff_t 累计差分
book_mom_pct 底表环比
book_rate_gap 底表环比差超精度
case_mom_pct 替换口径环比
case_rate_gap 替换环比差超精度
first_pair_mom_pct 相邻首报量回算环比
first_pair_rate_gap 首报回算差超精度
later_mom_pct 后报环比
later_rate_gap 后报环比差超精度
book_case_flip 底表与替换反号
base_only_flip 仅基期不同即反号
implied_base_low_t 前期量下界
implied_base_high_t 前期量上界
implied_base_conflict 前期量区间冲突
prior_later_fits 上月后报量相容
paired 工艺同版可配对
route_change 产量开工可取变化
same_selected_report 两月所选版本相同
common_report 可用共同版本
route_vs_total 工艺与总量反向
route_vs_util 工艺与开工反向
util_flat 工艺变而开工不变
version_flip 产量口径反号
incompatible_base 首报基数冲突
fixed_quote 有主报价
cost_change 投入可取变化
method 配对规则
date 交易日
end_proxy 推算到期日
days 剩余自然日
status 匹配结果
original_reason 原始异常说明
main 主规则
close_basis 收盘减现货
settle_basis 结算减现货
strict_basis_flip 价差严格反号
in_band 剩余25至35日
first_release 当月首报日
release_stamp 当月首报时刻
first_level_available 事后首报含吨数
before_release 早于首报
days_to_first_release 报价领先天数
release_after_month_end 首报晚于月末
option_overlap 与期权标的重合
five_minute_match 五分钟量价一致
day 报价日
scenario 截止规则
cutoff 截止日
target_release 目标公布日
target_unreleased 目标在截止日后公布
target_has_level 事后目标含吨数
prev_growth 已有上月环比
prev_level 已有上月吨数
current_route 已有当月工艺表
prev_route 已有上月工艺表
current_cpi_published 当月CPI已公布
last_published_month 最近已报月份
previous_release 上月首报日
days_since_previous 报价距上次发布
days_to_release 报价领先天数
full_cost_certified 成本实时性已核实
end 月末
quote 报价日前可算上限
inclusive 含同日可算上限
month_end 月末可算上限
added 等到月底才新增
previous 上月
prior_stamp 上月发布时间
prior_mom_pct 上月首报环比
prior_t 上月首报吨数
log_ratio_close 收盘期现对数比
log_ratio_settle 结算期现对数比
same_day_order_verified 日内顺序已核实
fields 不一致字段
settlement_flag 结算检查标记"""
TITLE = dict(x.split() for x in COLUMNS.splitlines())
for lag in range(4):
    TITLE[f"through_{lag}"] = f"连续至滞后{lag}期"
    TITLE[f"through_{lag}_B"] = f"至滞后{lag}期且有报价"
    TITLE[f"M{lag}_possible"] = f"滞后{lag}期水平上限"
    TITLE[f"dM{lag}_possible"] = f"滞后{lag}期变化上限"

GUIDE = {
    "月度背景": ("原底表、贸易与库存核对", "行业背景。贸易计划日、数据库标记日均不保证原值可见。"),
    "联合观察": ("工艺表、价格、五项投入", "事后生产核对。设计投入按吨碳酸锂计，不含天然气、工资等。"),
    "产量版本": ("已存月报、周报及工艺表", "首报指存档中最早记录。替换口径只改2024年6月，保留底表。"),
    "工艺与投入窗口": ("联合观察与开工率版本", "先看可配对与变化标志。连续窗口含当月至指定滞后期全部变化。"),
    "合约配对": ("逐合约日线、现货和五分钟表", "主规则用前一月第十个交易日。备选规则以剩余30日为中心。"),
    "信息截止": ("发布时间与合约配对", "投入为可用上限。quote严格早于，quote_inclusive含同日，month_end截至月底。"),
    "同月截止对照": ("首报晚于月底的主样本", "只比较上月五项投入变化的可算上限。保留同月、同合约。"),
    "已发布前值": ("报价日前已发布的月报", "限严格早于报价日的上月首报，不补缺失吨数。"),
    "待核同日报价": ("同一日名义期现报价", "同日价格顺序待核。对数期现比为自然对数期货价减自然对数现货价。"),
    "首报目标": ("月报原文和补充简报", "仅作未来目标。环比直接取自公告，不用相邻首报量反推。"),
    "日线差异": ("五分钟正成交柱与日线", "开、高、低、收、成交量至少一项不符。未验证官方结算。"),
}


def units(key, value):
    if key.endswith("_t"):
        return "吨"
    if key.endswith("_pct"):
        return "%"
    if key in ("ore", "acid", "ash", "naoh", "power", "cost", "spot", "monthly_spot",
               "close", "settle", "close_basis", "settle_basis"):
        return "元/吨"
    if key in ("days", "quote_days", "days_to_first_release", "days_since_previous",
               "days_to_expiry", "days_to_release"):
        return "日"
    if key.endswith("_log") or key == "dlog_cost":
        return "相邻月对数差"
    if key.startswith("log_ratio"):
        return "对数比"
    if isinstance(value, bool) or key == "original_value_verified":
        return "是/否"
    return dict(sc6_usd="美元/吨", fx_fred="元/美元", fx_daily_mean="元/美元", installed_gwh="GWh",
                receipts_lots="手", rate_half_pp="百分点", cpi="2020年1月为1",
                real_cost="基期元/吨", wk_page="页").get(key, "日期或标识")


def dictionary(tables):
    result = []
    for name, data in tables.items():
        tab = name[:-4]
        source, note = GUIDE[tab]
        for key in data[0]:
            actual = [r[key] for r in data if r[key] is not None and r[key] != ""]
            result.append({"工作表": tab, "字段": key, "中文含义": TITLE[key],
                           "单位或类型": units(key, actual[0] if actual else None),
                           "非空行": len(actual), "总行数": len(data),
                           "频率": "合约日" if tab in ("日线差异", "合约配对", "待核同日报价") else
                           "合约日与截止规则" if tab == "信息截止" else "月度",
                           "来源": source, "用途和限制": note})
    return result


def display(key, v):
    if v is None or v == "":
        return None
    if isinstance(v, bool) or v in ("True", "False"):
        return "是" if v in (True, "True") else "否"
    if isinstance(v, str) and re.fullmatch(r"-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?", v) and key not in (
            "source_key", "report", "wk_page"):
        return float(v)
    require(not str(v).startswith("="), "Unexpected formula in a source field")
    return v


def workbook(folder, tables, info):
    from datetime import datetime
    from io import BytesIO
    from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED
    from openpyxl import Workbook, load_workbook
    from openpyxl.styles import PatternFill, Font, Alignment
    from openpyxl.utils import get_column_letter as col

    path = folder / "第一阶段_观测与时点核验.xlsx"
    book = Workbook()
    book.properties.created = datetime(2026, 12, 17)
    index = book.active
    index.title = "核验总览"
    navy, blue, teal, dark = "173453", "245777", "007364", "183750"

    def style(c, color, ink="FFFFFF", bold=False, size=11, wrap=False):
        c.font = Font(name="Microsoft YaHei", size=size, bold=bold, color=ink)
        c.fill = PatternFill("solid", fgColor=color)
        c.alignment = Alignment(vertical="center", wrap_text=wrap)

    index.sheet_view.showGridLines = False
    index.freeze_panes = "A8"
    for key, width in zip("ABCD", [25, 11, 36, 85]):
        index.column_dimensions[key].width = width
    s = info["panels"]["cutoffs"]["10th"]
    left, right = s["late_only_quote"], s["late_only_month_end"]
    top = [
        "碳酸锂期现价格研究   /   第一阶段观测与时点核验      2026.12.17",
        "先查版本     35 个月有首报环比，21 个月有首报吨数。2024 年 7 月的增减产方向随 6 月基数改变。",
        f"再查时点     同一批 {left['n']} 个月，上月投入变化可算上限从报价日前 {left['dM1_possible']} 月增至月底 {right['dM1_possible']} 月。部分来源尚缺时间戳。",
        "核对合约     固定样本覆盖 39 个独立合约日。LC2404、LC2408 的收盘与结算价差方向相反。",
        "使用范围     按表名跳转。空白为缺失或不适用。逐月原值限本机使用。模型估计与预测检验尚未开展。",
    ]
    for n, label in enumerate(top, 1):
        index.merge_cells(start_row=n, start_column=1, end_row=n, end_column=4)
        style(index.cell(n, 1, label), navy if n == 1 else "ECF4F8",
              "FFFFFF" if n == 1 else dark, n == 1, 16 if n == 1 else 11, True)
        index.row_dimensions[n].height = 40 if n == 1 else 31
    for j, h in enumerate(["工作表", "记录数", "来源", "读表提示"], 1):
        style(index.cell(7, j, h), teal, bold=True)
    index.row_dimensions[7].height = 25
    for i, (filename, values) in enumerate(tables.items(), 8):
        tab = filename[:-4]
        subject, use = GUIDE.get(tab, ("逐字段索引", "含各表字段、单位、频率、非空行数和用途。"))
        for j, val in enumerate([tab, len(values), subject, use], 1):
            cell = index.cell(i, j, val)
            if j == 1:
                cell.hyperlink = f"#'{tab}'!A1"
            style(cell, "EAF4F2" if i % 2 == 0 else "F4F7FA", teal if j == 1 else dark, j == 1, wrap=True)
        index.row_dimensions[i].height = 39
        sheet = book.create_sheet(tab)
        sheet.sheet_view.showGridLines = False
        sheet.freeze_panes = "B3"
        sheet.sheet_properties.pageSetUpPr.fitToPage = True
        sheet.sheet_properties.tabColor = teal if i % 2 else blue
        sheet.sheet_view.zoomScale = 85
        sheet.row_dimensions[1].height = 29
        sheet.row_dimensions[2].height = 34
        sheet.sheet_format.defaultRowHeight = 21
        head = list(values[0])
        last = col(len(head))
        sheet.merge_cells(f"A1:{last}1")
        title = sheet.cell(1, 1, f"  返回总览   /   {tab}     {len(values)} 行     {use}")
        title.hyperlink = "#'核验总览'!A1"
        style(title, navy, bold=True, size=12)
        for j, key in enumerate(head, 1):
            label = TITLE.get(key, key)
            width = max(18, 2*len(label)+6)
            if tab == "字段字典":
                width = [25, 36, 30, 23, 12, 12, 24, 34, 84][j-1]
            elif key.endswith(("_url", "_sha256")) or key in ("fields", "dated_tables", "original_reason"):
                width = 47
            sheet.column_dimensions[col(j)].width = width
            style(sheet.cell(2, j, label), blue, bold=True)
        sheet.auto_filter.ref = f"A2:{last}{len(values)+2}"
        for n, row in enumerate(values, 3):
            for j, key in enumerate(head, 1):
                v = display(key, row[key])
                c = sheet.cell(n, j, v)
                if isinstance(v, str) and v.startswith("https://"):
                    c.hyperlink = v
                flag = (key in ("base_only_flip", "implied_base_conflict", "strict_basis_flip",
                                "added", "version_flip", "route_vs_total", "route_vs_util") and v == "是")
                style(c, "FFE7C9" if flag else ("EFF6F9" if n % 2 else "FFFFFF"),
                      "8F3D0C" if flag else dark, flag, 10, tab == "字段字典")
                if isinstance(v, float) and not v.is_integer():
                    c.number_format = "#,##0.000000"
            if tab == "字段字典":
                sheet.row_dimensions[n].height = 37
    # Canonical ZIP timestamps allow byte comparisons in the same Python environment.
    data = BytesIO()
    book.save(data)
    book.close()
    stamp = "2026-12-17T00:00:00Z"
    with ZipFile(data) as src, ZipFile(path, "x") as out:
        for name in sorted(src.namelist()):
            buf = src.read(name)
            if name == "docProps/core.xml":
                buf = re.sub(rb"(<dcterms:modified [^>]*>)[^<]+", rb"\g<1>" + stamp.encode(), buf)
            out.writestr(ZipInfo(name, (2026, 12, 17, 0, 0, 0)), buf, compress_type=ZIP_DEFLATED)
    check = load_workbook(path, read_only=True)
    try:
        require(check.sheetnames == ["核验总览"] + [f[:-4] for f in tables], "Workbook index")
        for name, records in tables.items():
            sheet = check[name[:-4]]
            require(sheet.max_row == len(records)+2 and sheet.max_column == len(records[0]), "Sheet size")
            for cells, row in zip(sheet.iter_rows(min_row=3, values_only=True), records, strict=True):
                for x, (key, raw) in zip(cells, row.items(), strict=True):
                    expected = display(key, raw)
                    require(x == expected or (isinstance(expected, float) and
                            isclose(x, expected, rel_tol=1e-13, abs_tol=1e-14)), "Workbook value changed")
    finally:
        check.close()
