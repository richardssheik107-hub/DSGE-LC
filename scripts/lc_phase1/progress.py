"""Build the 16 December research snapshot. Only the optional local edition reads private diagnostics."""

import argparse
import hashlib
import json
import re
from html import escape
from pathlib import Path
from statistics import median
from urllib.parse import quote

import ash_comparison as ash
import mofcom_inputs as weekly
from mofcom_inputs import digest
from review import assemble, get, rows, validate
from review_complete import comparison_data

TEMPLATE = Path(__file__).with_name("progress_template.html")
STAGES = [
    (
        "经营成本",
        "进行中",
        "投入涨价和企业调整产量的成本，分别如何影响价格？",
        "已有投入报价、现价、产量和开工率。还缺同一工艺的领料、能源与生产记录。",
        "核实采购、到货、投料的时差。用模拟检验哪些成本参数能与调产参数分开估计。",
    ),
    (
        "需求结构",
        "待识别",
        "锂价上涨有多少来自下游对含锂产品需求的变化？",
        "将电池和材料数量与相对价格、支出及其他部门产品对齐，区分实际耗用和采购承诺。",
        "区分需求偏好和价格引起的用量变化，检查下游产量能否提供独立信息。",
    ),
    (
        "建设与扩产",
        "待识别",
        "新开工减少，经过多长时间才会影响实际供给？",
        "逐项目核对开工、工程投入、投产、爬坡和达产时间，分开记录数量与造价。",
        "核实单位建设投入的变动，检查有效产能能否解释投产后的产量和开工率。",
    ),
    (
        "期货抵押",
        "待识别",
        "保证金要求何时限制套保，并改变期货价格？",
        "对齐合约规则的生效日、交易者资产和持仓，核实哪些时候约束实际生效。",
        "分清规则调整、财富变化和抵押冲击。约束持续宽松的样本不能单独识别该效应。",
    ),
]


def navigation():
    buttons = []
    stages = []
    for i, (label, status, *text) in enumerate(STAGES):
        buttons.append(
            f'<button class="phase" aria-pressed="{str(i == 0).lower()}" aria-controls="step{i}"><i>0{i + 1}</i><strong>{label}</strong><span>{status}</span></button>'
        )
        content = "".join(
            f"<p><b>{title}</b>{value}</p>"
            for title, value in zip(["研究问题", "所需证据", "怎样判断"], text, strict=True)
        )
        hidden = "" if i == 0 else " hidden"
        stages.append(f'<div id="step{i}" class="details"{hidden}>{content}</div>')
    return "".join(buttons), "".join(stages)


def local_links(folder):
    check = get("complete_review")["page_sha256_lf"]
    book = get("workbook")["historical_local_check"]["workbook_sha256"]
    more = Path("研究复核/商务部周度化工核验")
    price = "商务部月内均价与月末周价.csv"
    table = "同端点变化与能源抵消幅度_仅本地.csv"
    files = [
        ("交互核验", Path("第一阶段_成本传导与数据核验.html"), check),
        ("成本工作簿", Path("第一阶段_经营成本与生产决策核对.xlsx"), book),
        ("全国月价", more / "结果" / price, weekly.verify()["local_sha256"][price]),
        ("四项投入", more / "四项投入对照" / table, ash.verify()["local_sha256"][table]),
    ]
    links = []
    for label, path, expected in files:
        validate(digest(folder / path) == expected)
        links.append(f'<a href="{quote(path.as_posix())}">{label}</a>')
    source = rows(folder / files[-1][1])
    pp = [abs(float(r["四项减三项涨跌幅_百分点"])) for r in source if r["累计月数"] == "1"]
    validate(len(pp) == 28)
    return "".join(links), f"单月涨跌幅的绝对差中位数为 {median(pp):.2f} 个百分点。"


def render(folder=None):
    d = assemble()
    x = comparison_data()
    base = ash.verify()
    m = weekly.verify()
    validate(not any(base[k]["ash_flip"] for k in ("single", "cumulative")))
    validate(not base["timing_verified"] and not base["real_parameters_estimated"])
    c = d["counts"]
    validate(c["full_input_months"] == base["levels"] and c["joint_changes"] == x["direct"])
    vals = [
        ("相邻月投入变化", c["input_changes"]),
        ("四项事后可核对", x["direct"]),
        ("截至次月末可核对", x["visible"]),
    ]
    bars = "".join(
        f'<div class="row"><span class="label">{k}</span><span class="track"><i style="width:{100 * v / (c["months"] - 1):.6f}%;background:{col}"></i></span><em>{v} 期</em></div>'
        for (k, v), col in zip(vals, ("#39748c", "#188172", "#bc612c"), strict=True)
    )
    effects = "".join(
        f"<div><span>{label}</span><b>{d['y'][0][k][4]:+.3f}%</b></div>"
        for k, label in [("P", "现货价格"), ("F", "期货价格"), ("Q", "产量")]
    ).replace("-", "−")
    validate(all(y["K_e"][4] == 0 for y in d["y"][:3]) and d["y"][3]["K_e"][4] < 0 and d["y"][0]["J"][4] < 0)
    validate(d["peak"] <= d["tolerance"] == 1e-8 and all(row[-1] for row in d["records"][2:]))
    n = sum(row[2] for row in d["records"][2:])
    buttons, steps = navigation()
    links, added = local_links(folder) if folder else ("", "")
    [eia] = [r["url"] for r in rows(ash.SOURCE) if r["key"] == "TQ_EIA"]
    data = {
        "links": links,
        "localdetail": added,
        "months": c["months"],
        "direct": c["full_input_months"],
        "one": base["single"]["number"],
        "two": base["cumulative"]["number"],
        "weeks": m["quotes_per_series"],
        "n": f"{n:,}",
        "peak": f"{d['peak'] * 1e9:.2f} × 10⁻⁹",
        "effects": effects,
        "bars": bars,
        "J": f"{-d['y'][0]['J'][4]:.3f}",
        "K": f"{-d['y'][3]['K_e'][4]:.3f}",
        "buttons": buttons,
        "stages": steps,
        "ash": escape(m["official_pages"][0]),
        "acid": escape(m["official_pages"][1]),
        "official": escape(x["advice"]),
        "eia": escape(eia) + "#page=38",
    }
    html = TEMPLATE.read_text(encoding="utf8")
    validate(set(re.findall(r"\{\{(\w+)\}\}", html)) == set(data))
    for k, v in data.items():
        html = html.replace("{{" + k + "}}", str(v))
    validate(not re.search(r"(?i)file:///|[A-Z]:[\\/]users[\\/]|<script [^>]*src=|/desktop/|\{\{", html))
    return html


def save(out, local=False):
    validate(out.suffix.lower() == ".html")
    page = render(out.parent if local else None)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("x", encoding="utf8", newline="\n") as f:
        f.write(page)
    return hashlib.sha256(page.encode()).hexdigest()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--include-local", action="store_true", help="Place next to the original phase-one files"
    )
    a = parser.parse_args()
    print(json.dumps({"sha256": save(a.out, a.include_local), "local": a.include_local}))
