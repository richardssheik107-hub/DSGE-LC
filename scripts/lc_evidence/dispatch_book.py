"""Build a private Chinese review workbook from the audited dispatch CSVs."""
import argparse
from io import BytesIO
from pathlib import Path
from statistics import correlation

from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

from .record import ROOT, close, digest, mapped, months, read, require, rows

NAVY, TEAL, GOLD = "16344B", "036D70", "94541B"
TARGET = {"Q": "产量", "U": "开工率", "per_day": "日均产量", "relative_total": "相对总量"}
LABEL = {"sichuan5": "五项投入", "spread": "五项价差", "full_book": "行业表成本",
         "full_ore": "矿石", "full_spot": "现货", "spot_less_book": "行业表价差"}
GROUP = {"primary17": "共同窗口", "outside17": "共同窗口以外", "balanced": "扩窗平衡样本",
         "jan_may": "平衡样本 1—5月", "jun_dec": "平衡样本 6—12月", "single_lag1": "仅要求滞后1期"}


def sheet(book, title, note, header, widths, body, color=TEAL, freeze=2):
    ws = book.create_sheet(title)
    ws.sheet_properties.pageSetUpPr.fitToPage = True
    ws.sheet_properties.tabColor = color
    ws.page_setup.orientation = "landscape"
    ws.page_setup.paperSize = ws.PAPERSIZE_A4
    ws.page_setup.fitToWidth, ws.page_setup.fitToHeight = 1, 0
    ws.print_title_rows = "1:3"
    ws.sheet_view.showGridLines = False
    ws.sheet_view.zoomScale = 80
    for j, width in enumerate(widths, 1):
        ws.column_dimensions[get_column_letter(j)].width = width
    for i, row in enumerate([[f"锂辉石路线    /    {title}"], [note], header, *body], 1):
        require(len(row) == (1 if i < 3 else len(widths)), "Column count")
        if i < 3:
            ws.merge_cells(start_row=i, start_column=1, end_row=i, end_column=len(widths))
        ws.row_dimensions[i].height = {1: 33, 2: 39, 3: 36}.get(i, 51 if not freeze else 35)
        for j, value in enumerate(row, 1):
            cell = ws.cell(i, j, value)
            if isinstance(value, str):
                cell.data_type = "s"
            fg = "FFFFFF" if i in (1, 3) else NAVY
            bg = {1: NAVY, 2: "E1EFF6", 3: color}.get(i, "F2F7FA" if i % 2 == 0 else "FFFFFF")
            if value in ("同向", "共同"):
                fg, bg = TEAL, "DFF4EF"
            if value in ("反向", "均反向", "取整未决"):
                fg, bg = GOLD, "FFEBD6"
            cell.font = Font(name="微软雅黑", size=15 if i == 1 else 10,
                             bold=i in (1, 3) or j == 1, color=fg)
            cell.fill = PatternFill("solid", fgColor=bg)
            align = "left" if i < 3 or (i > 3 and widths[j-1] >= 31) else "center"
            cell.alignment = Alignment(horizontal=align, vertical="center", wrap_text=True, indent=int(align=="left"))
            if isinstance(value, float):
                cell.number_format = "0.0000;-0.0000;0.0000"
    ws.freeze_panes = ws.cell(4, freeze + 1)
    if freeze:
        ws.auto_filter.ref = f"A3:{get_column_letter(len(widths))}{ws.max_row}"


def num(v, scale=1):
    return float(v)*scale if v else None


def direction(x, y):
    if x is None or y is None:
        return "缺项"
    if min(abs(x), abs(y)) <= 1e-12:
        return "持平"
    return "同向" if x*y > 0 else "反向"


def monthly(book, tables):
    cal = mapped(tables["calendar"], "month")
    require(list(cal) == months("2022-11", "2025-09"), "Calendar")
    active = [m for m, v in cal.items() if v["common"] == "True"]
    static = mapped(tables["static_check"], "month")
    events = {(v["removed"], v["outcome"]): v for v in tables["source_event"]}
    drops = {(v["removed"], v["outcome"]): v for v in tables["deletions"]
             if (v["family"], v["signal"], v["lag"]) == ("outcome", "spread", "1")}

    def verify(record, exclude, y):
        use = [m for m in active if m not in exclude]
        require(len(use) == int(record["n"]), "Omission count")
        val = correlation([float(cal[m]["lagged_spread"]) for m in use], [float(cal[m][y]) for m in use])
        close(val, float(record["r"]))
        return val

    detail, impact = [], []
    for i, (m, v) in enumerate(cal.items()):
        a = static.get(m)
        test = ("缺项" if not a else "取整未决" if not a["sichuan5"] else
                "均反向" if a["all_bills_opposite"] == "True" else "非全反向")
        require(v["identified"] == "False", "Scope changed")
        group = "共同" if m in active else "窗外"
        x, q, u = (num(v[k]) for k in ("lagged_spread", "Q", "U"))
        detail.append([m, group, direction(x, q), direction(x, u), x, num(v["Q"], 100), num(v["U"], 100),
                       test, v["exclusion"], v["missing_levels"].replace("|", "、"), "不可归因"])
        linked = [t for t in list(cal)[i:i+3] if t in active]
        one = [verify(drops[m, y], [m], y) for y in "QU"] if m in active else [None]*2
        source = []
        for y in "QU":
            rec = events.get((m, y))
            require(bool(rec) == bool(linked), "Source coverage")
            if rec:
                require(rec["dropped"].split("|") == linked, "Shared endpoints")
                source.append(verify(rec, linked, y))
        impact.append([m, group, *one, *(source or [None]*2), len(active)-len(linked) if linked else None,
                       "、".join(linked) or "未涉及"])
    sheet(book, "逐月检查", "同向比较上月实际价差变化与本月锂辉石产量、开工率变化。后两项展示 100 × 对数差。"
          "当期另看四种五项投入价差是否均与当期开工率反向。窗外方向供核对，不计入共同窗口。",
          ["结果月", "窗口", "与产量", "与开工率", "上月价差变化\n万元/吨", "产量变化\n对数点", "开工率变化\n对数点",
           "当期四口径", "未入共同窗口的原因", "缺投入水平的月份", "因果判断"],
          [13, 10, 11, 12, 17, 14, 14, 15, 31, 23, 13], detail)
    sheet(book, "删月复核", "只删结果月保留其他配对。删原始月则同时剔除使用该月水平的所有配对，最多涉及当月及后两个月。"
          "表中为上月价差变化与本月变化的 Pearson 相关系数。留白表示该操作不适用。",
          ["删除月份", "窗口", "删结果月\n产量", "删结果月\n开工率", "删原始月\n产量", "删原始月\n开工率",
           "删原始月\n剩余期数", "删原始月涉及的结果月"],
          [15, 12, 16, 16, 16, 16, 14, 37], impact, GOLD)


def comparisons(book, tables, extra=False):
    data = []
    for v in tables["扩窗对照" if extra else "contrasts"]:
        if extra:
            g = v["group"]
            if v["outcome"] not in ("Q", "U") or v["signal"] not in ("full_book", "spot_less_book"):
                continue
            if g not in ("primary17", "outside17", "balanced") and v["lag"] != "1":
                continue
            group = "剔除" + g[-4:] + "年" if g.startswith("exclude_") else GROUP[g]
        else:
            if v["spec"] != "base" or v["signal"] not in ("sichuan5", "spread") or v["outcome"] not in ("Q", "U"):
                continue
            group = "共同窗口"
        data.append([group, LABEL[v["signal"]], TARGET[v["outcome"]], int(v["lag"]), int(v["n"]),
                     num(v["r"]), num(v["rho"]), int(v["same"]), int(v["opposite"]), int(v["zero"])])
    note = ("扩窗改用行业表外购矿成本。季节与剔年分组只列滞后 1 期，完整结果见扩窗对照.csv。"
            if extra else "共同窗口要求本期与前三期投入变化均可核对。五项价差为实际现货价减实际五项投入。")
    sheet(book, "扩窗对照" if extra else "时滞比较", note +
          "滞后 1 指上月信号与本月结果。除价差取算术差，其余取对数差。各行只作描述。",
          ["样本", "信号", "结果", "滞后月数", "月数", "线性相关", "秩相关", "同向", "反向", "持平"],
          [23, 19, 16, 13, 11, 15, 15, 11, 11, 11], data, NAVY)


def build(inputs):
    inputs = Path(inputs).resolve()
    audit = read(inputs/"audit.json")
    tables = {}
    require(audit["row_counts"].keys() == audit["local_sha256"].keys(), "Audit lists differ")
    for name, sha in audit["local_sha256"].items():
        require(Path(name).name == name and name.endswith(".csv"), "Unexpected table path")
        table = rows(inputs/name, sha)
        require(len(table) == audit["row_counts"][name], "Row count")
        tables[Path(name).stem] = table
    book = Workbook()
    book.remove(book.active)
    book.properties.title = "碳酸锂 · 成本与排产核查"
    book.properties.creator = "DSGE-LC"
    info, proxy, firms = audit["primary"], audit["proxy"], audit["firms"]
    require(info["candidate"] is None and not info["causal_identification"], "Review scope")
    lines = [["样本范围", "2022.11—2025.09", "共同窗口含 " + "、".join(f"{a} 至 {b}" for a,b,_ in info["runs"]) + "。"],
             ["时滞筛查", "未锁定", "投入变化与产量、开工率之间没有稳定通过全部筛查的负相关时滞。"]]
    for key in "QU":
        base = next(v for v in tables["source_event"] if v["removed"]=="none" and v["outcome"]==key)
        worst = min((v for v in tables["source_event"] if v["removed"]!="none" and v["outcome"]==key),
                    key=lambda v: float(v["r"]))
        lines.append(["五项价差与" + TARGET[key], f"同向 {base['same']} / {base['n']}",
                      f"上月价差变化与本月{TARGET[key]}变化相关 {float(base['r']):.4f}。逐一删除原始月后，"
                      f"最低为 {float(worst['r']):.4f}（删 {worst['removed']}，剩 {worst['n']} 个月）。"])
    if "扩窗对照" in tables:
        for v in tables["扩窗对照"]:
            if (v["signal"],v["lag"],v["outcome"]) == ("spot_less_book","1","Q") and v["group"] in (
                    "primary17","outside17","balanced"):
                lines.append(["行业表价差与产量", GROUP[v["group"]], f"上月价差变化与本月产量变化同向 "
                              f"{v['same']} / {v['n']}，相关系数 {float(v['r']):.4f}。"])
    a = audit["exploration"]["static_check"][0]
    lines += [["当期方向", f"均反向 {a['all_opposite']} / {a['n']}",
               f"四种价差变化均与开工率变化反向的月份另标橙色。另有 {a['unresolved']} 个月受取整影响无法判断。"],
              ["成本口径", f"异号 {proxy['opposite_gap']} / {proxy['matched']} 天",
               "相同现货价减去两份成本代理，价差符号有分歧。价差未覆盖全部经营支出。"],
              ["永杉", "2025 年前三季", f"相邻季度中有 {firms['procurement']['opposite_ore_down_sales_cost_up']} 次矿价跌、"
               "单位销售成本升。后者含受托加工，采购与成本确认的时间也可能不同。"],
              ["其他企业", "分开核对", f"容汇仅有 {firms['gas_annual_only']} 个年度购气记录。"
               f"蓝科盐湖路线有 {firms['brine']['opposite']} 组相邻季度产销方向相反。"],
              ["资料核验", f"{len(tables)} 份表", "已核对各表 SHA256 与行数。核算清单 audit.json 的 SHA256 前 20 位为 "
               + digest(inputs/"audit.json")[:20] + "。"]]
    sheet(book, "概览", "第二阶段    /    价差均指现货价扣除相应投入或成本。结果为历史对照，不能归因。"
          "工作簿含本地核算资料，仅供内部复核。",
          ["核查点", "结果或样本", "读表说明"], [23, 24, 86], lines, NAVY, 0)
    monthly(book, tables)
    comparisons(book, tables)
    if "扩窗对照" in tables:
        comparisons(book, tables, True)
    sheet(book, "补采核验", "相邻月的实际成本变化，单位为 100 × 对数差。前两列成本按两份资料可匹配的日期计算。"
          "全月五项投入沿用原月表，日期覆盖不同会影响比较。",
          ["前月", "本月", "前月匹配天数", "本月匹配天数", "两月全覆盖", "补采研报", "行业成本表", "全月五项投入"],
          [14, 14, 18, 18, 17, 17, 17, 19],
          [[v["prior"], v["month"], int(v["n_prior"]), int(v["n_current"]),
            "是" if v["full_calendar"]=="True" else "否", num(v["th"]), num(v["book"]), num(v["full_five"])]
           for v in tables["成本代理跨月"]])
    sheet(book, "采购口径", "企业合同、采购计价与排产时点须分开理解。查阅原文可在企业资料清单中按来源编号和 PDF 页定位。",
          ["企业", "期间", "事项", "披露要点", "适用范围", "来源", "PDF 页"], [11, 19, 16, 57, 34, 13, 10],
          [[v[k] for k in ("企业","期间","事项","披露解释","限制","来源","PDF页")] for v in tables["企业合同口径"]],
          TEAL, 0)
    return book


def main():
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--inputs", required=True, type=Path)
    args.add_argument("--out", required=True, type=Path)
    opt = args.parse_args()
    path = opt.out.resolve()
    require(path.suffix.lower() == ".xlsx" and not path.is_relative_to(ROOT)
            and not any((p/".git").exists() for p in path.parents), "Private .xlsx outside repository only")
    require(not path.exists(), "Use a new filename")
    buffer = BytesIO()
    build(opt.inputs).save(buffer)
    with path.open("xb") as target:
        target.write(buffer.getvalue())
    print(path.name, digest(path))


if __name__ == "__main__":
    main()
