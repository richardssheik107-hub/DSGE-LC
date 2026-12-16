"""Build a self-contained Chinese accounting explorer from portable aggregate records."""

import argparse
import hashlib
import json
from itertools import pairwise, product
from pathlib import Path

from .record import (
    HERE,
    ROOT,
    audit,
    check_hashes,
    close,
    digest,
    fingerprints,
    finish,
    private_directory,
    read,
    require,
)

KEYS = ("usage", "feed", "origin", "mix", "technology", "stock_cover", "allocation", "allocation_cover")
OUTPUT = "供需口径核验.html"
TEMPLATE = HERE / "supply.html"
MEMO = ROOT / "docs/validation/lc_evidence_supply_20261216.md"
FILES = [Path(__file__).resolve(), TEMPLATE, MEMO, *(audit(k) for k in KEYS)]
WINDOWS = {
    "book": "主样本 · 2023.07–2025.08",
    "book_overlap": "同期对照 · 2023.07–2024.12",
    "un_overlap": "UN 同期 · 2023.07–2024.12",
    "plus_rounded": "增补取整值 · 2023.07–2025.09",
}
TIMES = {
    (0, "inside"): "当月投料并完工",
    (1, "inside"): "可提前 1 个月投料",
    (1, "trimmed"): "可提前 1 个月 · 扣除首月",
    (2, "inside"): "可提前 2 个月投料",
    (2, "trimmed"): "可提前 2 个月 · 扣除前两月",
}
BASES = {"issuer": "企业披露单耗", "survey": "SMM 2022 年经验值"}
PATHS = {
    "three": "三类基础材料",
    "ordinary": "五类材料",
    "with_six": "五类及全部 622",
    "survey": "五类 · SMM",
}


def unique(rows, **args):
    hits = [r for r in rows if all(r[k] == v for k, v in args.items())]
    require(len(hits) == 1, "Missing or duplicate summary")
    return hits[0]


def pair(p, maximum=1.0):
    require(len(p) == 2 and -1e-8 <= p[0] <= p[1] + 1e-8 and p[1] <= maximum + 1e-8, "Invalid interval")
    return p


def gather():
    records = {k: read(audit(k)) for k in KEYS}
    hashes = {}
    for r in records.values():
        for name, v in r["sha256_lf"].items():
            if name not in hashes:
                hashes[name] = digest(ROOT / name, True)
            require(hashes[name] == v, "Inconsistent input " + name)
    return records


def dataset(records=None):
    e = gather() if records is None else records
    o = e["origin"]
    t = e["technology"]
    s = e["stock_cover"]
    a = e["allocation"]
    h = e["allocation_cover"]
    require(
        e["usage"]["physical_product_years"] == 15
        and not e["usage"]["observes_C"]
        and not e["feed"]["identification"]
        and not o["identifies_actual_import_allocation"]
        and not e["mix"]["actual_share_estimated"]
        and not t["current_national_coefficients"]
        and not s["estimates_coverage"]
        and not a["actual_sector_shares_observed"]
        and not h["estimated_shares"]
        and not h["changed_market_clearing"],
        "Scope",
    )
    require(
        list(e["feed"]["scope"]["periods"]) == list(WINDOWS)
        and [tuple(w) for w in o["scope"]["timings"]] == list(TIMES)
        and h["caps"] == a["scope"]["ceilings"] == [0, 0.25, 0.5, 0.75, 1]
        and h["multipliers"] == s["scope"]["multipliers"] == [1, 1.25, 1.5, 2, 3, 4],
        "Axes",
    )
    require(
        (len(s["shares"]), len(a["summary"]), len(h["summaries"]), len(o["cathodes"])) == (48, 40, 400, 60),
        "Data dimensions",
    )
    national = []
    for win, fix in product(WINDOWS, (False, True)):
        tag = {"window": win, "opening_fixed": fix}
        row = unique(s["zeros"], **tag, products="unrestricted")
        require(row["feasible"] == 4, "Missing national case")
        spans = []
        for k in h["multipliers"]:
            z = unique(s["shares"], **tag, multiple=k)
            spans.append(pair([z["lower"][0], z["upper"][1]]))
            if k == 1:
                prior = unique(o["national"], window=win)
                close(prior["lower"][0], spans[-1][0])
                close(prior["upper"][1], spans[-1][1])
        national.append(
            {**tag, "ranges": spans, "critical": pair(row["multiple"], 10), "binding": row["binding"]}
        )
    grid = []
    routes = []
    for win, (lag, begin) in product(WINDOWS, TIMES):
        meta = {"window": win, "lag": lag, "begin": begin}
        for key in PATHS:
            r = (
                unique(t["summary"], **meta, case="survey")
                if key == "survey"
                else unique(o["cathodes"], **meta, route=key)
            )
            require(0 <= r["includes_zero"] <= r["possible"] <= r["scheduled"], "Feasibility counts")
            require((r["lower"] is None) == (r["upper"] is None) == (r["possible"] == 0), "Empty interval")
            routes.append(
                {
                    **meta,
                    "route": key,
                    "total": r["scheduled"],
                    "possible": r["possible"],
                    "zero": r["includes_zero"],
                    "low": r["lower"],
                    "high": r["upper"],
                }
            )
        for basis in BASES:
            base = {**meta, "basis": basis}
            joint = unique(a["summary"], **base)
            line = unique(routes, **meta, route="ordinary" if basis == "issuer" else "survey")
            require(
                line["zero"] == joint["possible_without_imports"]
                and line["total"] == line["possible"] == joint["settings"],
                "Allocation comparison",
            )
            for fix in [False, True]:
                common = {**base, "opening_fixed": fix}
                cell = []
                for i, c in enumerate(h["caps"]):
                    f = unique(h["summaries"], **common, cap=c)
                    require(
                        f["settings"] == joint["settings"] and 0 <= f["attainable_zero"] <= f["settings"],
                        "Denominator",
                    )
                    pairs = [pair(x) for x in f["lower_by_k"]]
                    require(len(pairs) == len(h["multipliers"]), "Incomplete stock grid")
                    for j in range(2):
                        close(pairs[0][j], joint["min_named_by_cap"][i][j])
                        if c == 1:
                            close(pairs[0][j], line["low"][j])
                        require(
                            all(a[j] + 1e-8 >= b[j] for a, b in pairwise(pairs)),
                            "Stock monotonicity",
                        )
                        if i:
                            require(
                                all(
                                    a[j] + 1e-8 >= b[j]
                                    for a, b in zip(cell[-1]["values"], pairs, strict=True)
                                ),
                                "Residual-cap monotonicity",
                            )
                    require((f["critical"] is None) == (not f["attainable_zero"]), "Conditional threshold")
                    cell.append(
                        {"values": pairs, "threshold": f["critical"], "attain": f["attainable_zero"]}
                    )
                grid.append(
                    {
                        **common,
                        "cases": joint["settings"],
                        "zero": line["zero"],
                        "rest": joint["other_min_if_none"],
                        "results": cell,
                    }
                )
    gaps = t["contributions"]
    for win in WINDOWS:
        close(sum(gaps[win].values()), 1)
    return {
        "national": national,
        "rows": grid,
        "routes": routes,
        "gaps": gaps,
        "coeffs": t["coefficients"],
        "windows": WINDOWS,
        "timing": [[h, b, l] for (h, b), l in TIMES.items()],
        "bases": BASES,
        "names": PATHS,
        "k": h["multipliers"],
        "caps": h["caps"],
        "week": s["weekly_denominator"],
    }


def tables(data):
    national = []
    for row in data["national"]:
        for k, p in zip(data["k"], row["ranges"], strict=True):
            national.append(
                {
                    "样本": WINDOWS[row["window"]],
                    "固定期初": int(row["opening_fixed"]),
                    "库存上限倍数": k,
                    "全国进口来源最小比例": p[0],
                    "全国进口来源最大比例": p[1],
                    "全国零进口耗用所需上限倍数最小值": row["critical"][0],
                    "全国零进口耗用所需上限倍数最大值": row["critical"][1],
                }
            )
    joint = []
    for row in data["rows"]:
        for c, r in zip(data["caps"], row["results"], strict=True):
            threshold = r["threshold"] or [None, None]
            for k, p in zip(data["k"], r["values"], strict=True):
                joint.append(
                    {
                        "样本": WINDOWS[row["window"]],
                        "投料": TIMES[row["lag"], row["begin"]],
                        "单耗": BASES[row["basis"]],
                        "固定期初": int(row["opening_fixed"]),
                        "其余耗用中进口比例上限": c,
                        "库存上限倍数": k,
                        "五类进口比例下限最小值": p[0],
                        "五类进口比例下限最大值": p[1],
                        "设定数": row["cases"],
                        "放开库存上限能全用国产的设定数": r["attain"],
                        "可行组临界倍数最小值": threshold[0],
                        "可行组临界倍数最大值": threshold[1],
                    }
                )
    routes = []
    for r in data["routes"]:
        lo = r["low"] or [None, None]
        hi = r["high"] or [None, None]
        routes.append(
            {
                "样本": WINDOWS[r["window"]],
                "投料": TIMES[r["lag"], r["begin"]],
                "品种与单耗": PATHS[r["route"]],
                "设定数": r["total"],
                "可行数": r["possible"],
                "允许全用国产数": r["zero"],
                "最低进口比例最小值": lo[0],
                "最低进口比例最大值": lo[1],
                "最高进口比例最小值": hi[0],
                "最高进口比例最大值": hi[1],
            }
        )
    return {"全国来源区间.csv": national, "五类材料联合检验.csv": joint, "固定库存下各路线.csv": routes}


def compile_page():
    data = dataset()
    template = TEMPLATE.read_text(encoding="utf8")
    require(template.count("@@DATA@@") == 1, "Template")
    literal = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":")).replace(
        "<", r"\u003c"
    )
    html = template.replace("@@DATA@@", literal).encode("utf8")
    csvs = tables(data)
    info = {
        "sha256_lf": fingerprints(FILES),
        "html_sha256": hashlib.sha256(html).hexdigest(),
        "csv_rows": {k: len(t) for k, t in csvs.items()},
        "versions": len(data["rows"]),
        "new_model_results": False,
        "contains_proprietary_series": False,
        "scope": "Offline inspection of previously certified conditional aggregate ranges, not estimated import shares.",
    }
    return info, html, csvs


def build(out=None):
    info, html, csvs = compile_page()
    if out is not None:
        target = private_directory(out)
        with (target / OUTPUT).open("xb") as f:
            f.write(html)
        return finish(target, info, csvs)
    r = read(audit("supply"))
    check_hashes(r, FILES)
    require(
        r == {**info, "local_sha256": r["local_sha256"]} and set(r["local_sha256"]) == set(csvs),
        "Prior version mismatch",
    )
    return r


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path)
    out = build(cli.parse_args().out)
    print(json.dumps({k: out[k] for k in ("versions", "csv_rows", "html_sha256")}, ensure_ascii=False))
