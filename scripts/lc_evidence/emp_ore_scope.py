"""Audit parallel domestic mine series without treating repeated reports as independent mines."""

import math
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

from .emp_ore import LAGS, calendar_shift, growth, pair, sample
from .emp_ore_data import DAY, RUN
from .record import ROOT, digest, months, read, require

REGISTER = ROOT / "references/lc_evidence_emp_ore_scope_20261225.json"
EXTRACT = [REGISTER, Path(__file__)]


def location(base, key, entry):
    if entry["status"] == 403:
        return base / RUN / "入料A/原件" / (key + ".403.html")
    if key == "hcN3":
        return base / RUN / "工艺延后来源A/hcN3.html"
    if entry["folder"] == "feed":
        return base / DAY / "精矿A/原件" / (key + ".pdf")
    if entry["folder"] == "survey":
        return base / DAY / "原料库存A/原件" / (key + ".pdf")
    return base / RUN / "入料A/原件" / (key + (".html" if key.startswith("list") else ".pdf"))


def reports(base, d):
    import pypdfium2 as pdf
    sources = read(REGISTER)["sources"]
    record, cross = [], {m: dict(d[m]) for m in d}
    for key, item in sources.items():
        src = location(base, key, item)
        require(digest(src) == item["sha256"] and src.stat().st_size == item["size"], key)
        if item["use"] not in ("early_source_check", "dual"):
            continue
        with pdf.PdfDocument(src) as f:
            texts = {}
            for pg in (item["page"], item["page"] - 1):
                page = f[pg - 1]
                try:
                    texts[pg] = re.sub(r"\s+", "", page.get_textpage().get_text_range())
                finally:
                    page.close()
        text = texts[item["page"]]
        unit_page = next((pg for pg, t in texts.items() if "中国样本锂矿资源产量（碳酸锂当量，吨）" in t
                          or "样本辉石矿山产量碳酸锂当量" in t), None)
        m = item["month"]
        month = str(int(m[-2:])) + "月"
        if item["use"] == "dual":
            require(m[:4] + "年" + month in text and m < item["cover"][:7] and "锂云母总产量" in text, key)
        require(month in text and unit_page is not None, "Unit " + key)
        a = int(re.search(r"中国(?:样本)?锂辉石产量为?(\d+)吨", text)[1])
        b = int(re.search(r"锂云母(?:总|矿石)?产量为?(\d+)吨", text)[1])
        if item["use"] == "dual":
            require("hc_mica" not in cross[m], "Duplicate mine")
            cross[m].update(hc_mica=b, hc_mine=a)
        record.append(dict(month=m, source=key, use=item["use"], page=item["page"], unit=unit_page,
                           printed=item["cover"], date_conflict=int(m > item["cover"][:7]), sc=a,
                           mica=b, delta_sc=a-int(d[m]["mine"]), delta_mica=b-int(d[m]["mine_mica"]),
                           sample_vs_broad=int(d[m]["mine_mica"])/b))
    dates = sorted(m for m in d if "hc_mica" in cross[m])
    require(dates == months("2025-01", "2026-05"), "Do not bridge a missing month")
    return sorted(record, key=lambda r: r["month"]), cross


def selections(dependent, width):
    if width == 0:
        yield list(range(len(dependent)))
        return
    touched = set.union(*dependent)
    seq = months(min(touched), max(touched))
    for i in range(len(seq) - width + 1):
        exclude = set(seq[i:i + width])
        if exclude.intersection(touched):
            yield [j for j, block in enumerate(dependent) if not exclude.intersection(block)]


def assess(z, dependent):
    stats = []
    for width in (1, 3):
        estimates = [pair(z[ids])[0] for ids in selections(dependent, width)]
        stats.extend((min(estimates), max(estimates)))
    return dict(n=len(z), raw=pair(z[:, :2])[0], rank=pair(rankdata(z[:, :2], axis=0))[0],
                partial=pair(z)[0], low=stats[0], high=stats[1], block_low=stats[2], block_high=stats[3])


def components(data, z, dates):
    """Collapse both uses of every displayed level before taking independent rounding bounds."""
    w = np.column_stack((np.ones(len(z)), z[:, 2:]))
    v = z[:, 1] - w @ np.linalg.lstsq(w, z[:, 1], rcond=None)[0]
    require(v @ v > 1.e-12 and np.linalg.matrix_rank(w) == w.shape[1], "Relative volume variation")
    weights = defaultdict(float)
    for m, c in zip(dates, v / (v @ v), strict=True):
        weights[m] += c
        weights[calendar_shift(m, 1)] -= c

    def project(sc, mi, half):
        ans = np.zeros(3)
        for m, c in weights.items():
            a, b = float(data[m][sc]), float(data[m][mi])
            require(min(a, b) > half, "Positive ratio")
            u = math.copysign(half, c)
            ans += c * np.log([a / b, (a - u)/(b + u), (a + u)/(b - u)])
        return ans

    q, r = project("th_sc", "th_mica", 5.), project("rate", "rate_mica", .5)
    return np.array([q, r, q - r[[0, 2, 1]]])


def split_scope(data, z, dates, dependency, label, lag):
    table = []
    for width in (0, 1, 3):
        values = []
        for selected in selections(dependency, width):
            values.append(components(data, z[selected], [dates[j] for j in selected]))
        for i, channel in enumerate(("output", "rate", "denominator")):
            table.append(dict(scope=label, lag=lag, width=width, channel=channel, n=len(values),
                              low=min(b[i, 1] for b in values), high=max(b[i, 2] for b in values),
                              min_point=min(b[i, 0] for b in values), max_point=max(b[i, 0] for b in values)))
    return table


def compare(base, d):
    record, data = reports(base, d)
    results, splits = [], []
    for scope in ("TH31", "TH13", "HC13"):
        full = scope == "TH31"
        dates = sample("route", "base") if full else months("2025-04", "2026-04")
        a, b = ("hc_mine", "hc_mica") if scope == "HC13" else ("mine", "mine_mica")
        for lag in ([0, 1] if full else LAGS):
            dependent = []
            variables = {k: [] for k in ("relative", "relative_rate", "sc", "mica")}
            for m in dates:
                u = calendar_shift(m, lag)
                dependent.append({u, m, calendar_shift(u, 1), calendar_shift(m, 1)})
                sc, mica = growth(data, a, u), growth(data, b, u)
                ysc, ymi = growth(data, "th_sc", m), growth(data, "th_mica", m)
                r = growth(data, "rate", m) - growth(data, "rate_mica", m)
                controls = [growth(data, "conc", u)]
                if not full:
                    controls.extend([growth(data, "national_plan", m), growth(data, "real10", m)])
                for kind, y, x in (("relative", ysc - ymi, sc - mica), ("relative_rate", r, sc - mica),
                                   ("sc", ysc, sc), ("mica", ymi, mica)):
                    variables[kind].append([y, x, *controls])
            for k, values in variables.items():
                results.append(dict(scope=scope, lag=lag, target=k, **assess(np.array(values), dependent)))
            if lag in (0, 1):
                splits.extend(split_scope(data, np.array(variables["relative"]), dates, dependent, scope, lag))
    common = [r for r in record if r["use"] == "dual"]
    profile = dict(overlap=len(common), equal_sc=sum(r["delta_sc"] == 0 for r in common),
                   equal_mica=sum(r["delta_mica"] == 0 for r in common),
                   ratio_range=[min(r["sample_vs_broad"] for r in common),
                                max(r["sample_vs_broad"] for r in common)],
                   relative=[r for r in results if r["target"] in ("relative", "relative_rate")])
    profile["split"] = [s for s in splits if s["width"] in (0, 3)]
    return profile, record, results, splits
