"""Read only public pages and local exchange data frozen for the March/April check."""
import csv
import hashlib
import re
from datetime import date
from decimal import Decimal
from pathlib import Path
from urllib.parse import urljoin

from .record import HERE, ROOT, VERIFY, close, digest, mapped, read, require, rows

CATALOG = ROOT / "references/lc_evidence_march_quote_20261219.json"
SUPPLEMENT = VERIFY / "lc_evidence_supplement_20261217.json"
SCOPE = HERE / "march_quote_scope.json"
PLAN = read(SCOPE)
FILES = [SCOPE, CATALOG, SUPPLEMENT, Path(__file__).resolve()]
# Diagnostic added after looking at post-article maxima; no actual price-feed timestamps.
EXTRA = ["scheduled_last", "scheduled_bid", "scheduled_all_bid", "post_all_bid", "late_all_bid"]
DAILY = dict(o="open_price", h="high_price", l="low_price", c="close_price",
             v="volume", p="open_interest", s="settlement_raw")


def extract(pattern, text):
    matches = re.findall(pattern, text)
    require(len(matches) == 1, f"Missing or ambiguous field {pattern}")
    return matches[0]


def smm(text, day):
    printed_day, timestamp = extract(r"发布时间：(\d{4}-\d\d-\d\d)(\d\d:\d\d:\d\d)", text)
    require(printed_day == day and timestamp < "14:00:00", "SMM day/time")

    def grade(name):
        prices = extract(name + r"碳酸锂([\d.]+)-([\d.]+)万元/吨，均价([\d.]+)万元/吨", text)
        lo, hi, shown = (float(Decimal(s) * 10000) for s in prices)
        require(0 < lo <= shown <= hi, "SMM daily range")
        return lo, hi, shown

    lo, hi, shown = grade("电池级")
    il, ih, _ = grade("工业级")
    return dict(day=day, article=timestamp, lower=lo, upper=hi, midpoint=(lo + hi) / 2,
                shown=shown, index=int(extract(r"SMM电池级碳酸锂指数(\d+)元/吨", text)),
                industrial_low=il, industrial_high=ih)


def fubao(first, page, day, issue):
    y, m, d = map(int, extract(r"(2024)年(\d+)月(\d+)日", first))
    require(date(y, m, d).isoformat() == issue and day < issue, "Morning report date")
    month, num, index, ordinary = extract(
        r"现货：(?:(\d+)月)?(\d+)日富宝碳酸锂指数报(\d+)元/吨，.{0,24}?；电池级碳酸锂报(\d+)元/吨", page)
    dt = date.fromisoformat(day)
    require((not month or int(month) == dt.month) and int(num) == dt.day, "Prior quote day")
    return dict(fubao=int(ordinary), report=issue, fb_index=int(index),
                fb_term=int(extract(r"电池级碳酸锂长协均价(\d+)元/吨", page)))


def public_archive(raw, f, expiry):
    from bs4 import BeautifulSoup
    from pypdf import PdfReader

    files = read(CATALOG)["sources"]
    for name, data in files.items():
        path = raw / name
        require(path.stat().st_size == data["size"] and digest(path) == data["sha256"], name)

    def html(name):
        return BeautifulSoup((raw / name).read_bytes(), "html.parser")

    def compact(s):
        return "".join(s.split())

    def pdf(doc, i):
        return compact(doc.pages[i - 1].extract_text())

    rule = PdfReader(raw / "gfex2023.pdf")
    for page, keys in [(1, ["153号", "≥99.5%", "磁性物质"]), (2, ["≥99.2%", "贴水25000元/吨", "最小变动价位为50元/吨"]),
                       (4, ["第10个交易日", "第3个交易日", "成交量的加权平均价"]),
                       (7, ["60天以内", "240天以内", "3月、7月、11月", "重新申请注册"])]:
        require(all(s in pdf(rule, page) for s in keys), "Historical rule")
    for name in ["gfex_delivery.html", "gfex_revocation.html"]:
        require("青海省-1000元/吨" in compact(html(name).get_text()), "Location discount")
    require("2024年7月31日失效" in compact(html("smm_decision_2023.html").get_text()), "Methodology window")
    require("集中注销" in pdf(PdfReader(raw / "march_cancel.pdf"), 25), "Cancellation context")
    require(PLAN["adjustments"] == [["standard", 0], ["qinghai", -1000], ["substitute", -25000]],
            "Delivery terms differ")

    schedule = compact(html("smm_launch.html").get_text())
    require("2024年2月5日" in schedule and "10:00-10:10" in schedule, "Scheduled release")
    quotes, bars, ends = {}, {}, {}
    for c in sorted({c for z in PLAN["dates"] for c in z[3:5]}):
        rows_sina = read(raw / f"sina{c[2:]}.json")
        s = mapped(rows_sina, "d")
        days = list(s)
        delivery = [d for d in days if d.startswith(f"20{c[2:4]}-{c[4:]}-")]
        ref = expiry[c]
        require(days == sorted(days) and len(delivery) == 10 and
                days[-1] == ref["date"] == ref["end_proxy"] == ref["report_day"], "Expiry date")
        require(digest(f / ref["pdf"]) == ref["sha256"] and f"广期所{c[2:]}合约最后交易日" in
                pdf(PdfReader(f / ref["pdf"]), int(ref["page"])), "Expiry report")
        ends[c] = days[-1]
        bars[c] = s
    for mode, day, _, near, far, issue, page in PLAN["dates"]:
        key = day[5:].replace("-", "")
        gs = f"gs{key}"
        note = html(gs + ".html")
        linked = {urljoin(files[gs + ".html"]["url"], x["href"]) for x in note.find_all("a", href=True)}
        require(day + "-结算保证金参数表及交易提示" in compact(note.get_text())
                and files[gs + ".pdf"]["url"] in linked, "Date and PDF link")
        margin = PdfReader(raw / (gs + ".pdf"))
        body = "".join(pdf(margin, len(margin.pages) - i) for i in [2, 1, 0])
        for c in [near, far]:
            dates = list(bars[c])
            require("广期所碳酸锂" + c.lower() in body and dates[dates.index(day) + 1] == issue,
                    "Contract or next session")
            if mode == "end":
                require(day[:7] != issue[:7], "Not last session")
        spot = smm(compact(html(f"smm{key}.html").get_text()), day)
        report = PdfReader(raw / f"fb{key}.pdf")
        quotes[day] = dict(**spot, **fubao(pdf(report, 1), pdf(report, page), day, issue), page=page)
    return quotes, bars, ends


def inventory(raw, ledger):
    """Separate the actual weekly labels from later calendar month totals."""
    from bs4 import BeautifulSoup
    from pypdf import PdfReader

    records = []
    for mm, filename in [("03", "min0329.pdf"), ("04", "stockextra3.pdf")]:
        row = ledger["2024-" + mm]
        page = "".join(PdfReader(raw / filename).pages[3].extract_text().split()).replace(",", "")
        m, d, total = extract(r"据SMM(\d+)月(\d+)日数据显示，周度库存报(\d+)吨", page)
        survey = date(2024, int(m), int(d)).isoformat()
        require(survey == row["previous"], "Weekly date")
        close(float(total), row["previous_stock_t"])
        art = BeautifulSoup((raw / f"smminv{mm}.html").read_bytes(), "html.parser")
        text = "".join(art.get_text().split()).split("登录后查看全文")[0]
        stamp = extract(r"发布时间：(\d{4}-\d\d-\d\d)", text)
        a, b, month, end, physical = extract(
            r"(\d+)月(\d+)日讯：根据SMM的调研显示，截止到2024年(\d+)月(\d+)日，市场总库存量为([\d,]+)吨", text)
        dateline = date(2024, int(a), int(b)).isoformat()
        cap_date = date(2024, int(month), int(end)).isoformat()
        cap = int(physical.replace(",", ""))
        require(survey < cap_date < min(stamp, dateline) and cap_date[:7] == survey[:7], "Release timing")
        records.append(dict(survey=survey, weekly=int(total), calendar_end=cap_date, month_total=cap,
                            shift_tons=cap-int(total), page_date=stamp, body_date=dateline))
    return records


def supplement(f, name):
    sha = read(SUPPLEMENT)["tables_read_or_catalogued"]["期货与报价/" + name]
    return rows(f / name, sha)


def read_sessions(path, ref, days):
    """Read selected tape dates, preserving physical row order even at equal timestamps."""
    require(path.name == ref["filename"] and path.stat().st_size == int(ref["bytes"]), "Tape file")
    with path.open("rb") as fh:
        require(hashlib.file_digest(fh, "sha256").hexdigest() == ref["sha256"], "Tape hash")
    wanted = {d.encode("ascii") for d in days}
    selected = {d: [] for d in days}
    with path.open("rb") as f:
        fields = next(f).decode("utf-8-sig").strip().split(",")
        require(fields[:2] == ["StockID", "date"], "CSV layout")
        for r in csv.DictReader((v.decode("ascii") for v in f if v[7:17] in wanted), fieldnames=fields):
            require(r["StockID"].upper() == ref["contract"], "Contract ID")
            selected[r["date"][:10]].append(r)
    return selected


def snapshots(records, stamp, lower):
    """Last price on volume snapshots, and displayed bids. Never sum price x volume for settlement."""
    series = [(r["date"][11:], float(r["price"]), float(r["vol"]), float(r["amount"]),
               float(r["buy1"]), float(r["sale1"]), int(r["bc1"]), int(r["sc1"])) for r in records]
    require(series and all(v >= 0 for _, _, v, *_ in series) and
            all(x[0] <= y[0] for x, y in zip(series, series[1:])), "Order/volume")
    trades = [r for r in series if r[2] > 0]
    require(trades and all("08:59:00" <= r[0] <= "15:00:00" and r[1] > 0 for r in trades), "Session")
    volume, value = sum(r[2] for r in trades), sum(r[3] for r in trades)
    out = dict(snapshots=len(series), positive=len(trades), qty=volume, value=value,
               settlement_diagnostic=value // (50 * volume) * 50,
               final=trades[-1][1], day_last=max(r[1] for r in trades),
               not_last_times_qty=value - sum(r[1]*r[2] for r in trades))

    def bid_ok(r):
        return r[6] > 0 and r[7] > 0 and 0 < r[4] < r[5]

    # Ex-post diagnostic: final time when even the published low could fit, ignoring all other costs.
    for kind, subset, col in [("last", trades, 1),
                              ("bid", [r for r in series if r[0] <= "15:00:00" and bid_ok(r)], 4)]:
        hits = [r[0] for r in subset if r[col] * 99 >= lower * 100]
        out[kind + "_hits"] = len(hits)
        out[kind + "_until"] = hits[-1] if hits else ""
    for key, valid in [("scheduled", lambda t: t > "10:10:00"),
                       ("post", lambda t: t > stamp), ("late", lambda t: t >= "14:00:00")]:
        group = [r for r in trades if valid(r[0])]
        bids = [r for r in group if bid_ok(r)]
        all_bids = [r for r in series if valid(r[0]) and r[0] <= "15:00:00" and bid_ok(r)]
        require(bids, "Missing post-publication observations")
        out[key + "_n"] = len(group)
        out[key + "_nbid"] = len(bids)
        for field, subset, col in [("last", group, 1), ("bid", bids, 4), ("all_bid", all_bids, 4)]:
            best = max(subset, key=lambda x: x[col])
            out[key + "_" + field] = best[col]
            out[key + "_" + field + "_time"] = best[0]
    return out


def five_minutes(series, low, official):
    """Quote-only snapshots may not capture every print. Cross-check independent file aggregation."""
    sessions = [(9*60+5, 10*60+15), (10*60+35, 11*60+30), (13*60+35, 15*60)]
    labels = [f"{i//60:02d}:{i%60:02d}:00" for start, end in sessions for i in range(start, end+1, 5)]
    require([r["date"][11:] for r in series] == labels, "5-minute grid")
    traded = [(r["date"][11:], float(r["high"])) for r in series if float(r["vol"]) > 0]
    close(max(h for _, h in traded), official)
    hits = [k for k, h in traded if 99*h >= 100*low]
    return dict(bar_count=len(labels), bar_traded=len(traded), bar_hits=len(hits),
                last_bar=hits[-1] if hits else "",
                scheduled_bar=max(h for k, h in traded if k > "10:10:00"))


def local_replay(ticks, f, quotes, bars, ends, daily):
    sources = {(r["contract"], r["frequency"]): r for r in supplement(f, "source_hashes.csv")}
    prior = {(r["trade_date"], r["contract"]): r for r in supplement(f, "tick_replay.csv")}
    observations = {}
    for c in sorted(ends):
        days = [s[1] for s in PLAN["dates"] if c in s[3:5]]
        tape = read_sessions(ticks / "data_tick/futures" / (c+".csv"), sources[c, "tick"], days)
        five = read_sessions(ticks / "option_5min data/futures" / (c+".csv"), sources[c, "5min"], days)
        for d in days:
            z = snapshots(tape[d], quotes[d]["article"], quotes[d]["lower"])
            daily_row, secondary, replay = daily[d, c], bars[c][d], prior[d, c]
            for a, b in DAILY.items():
                close(float(secondary[a]), float(daily_row[b]))
            require(ends[c] == daily_row["expiry_rule_proxy"] and daily_row["settlement_flag"] == "in_range"
                    and z["snapshots"] == int(replay["tick_count"]), "Ledger match")
            for k, col in [("qty", "vol"), ("value", "amount")]:
                close(z[k], sum(float(r[col]) for r in five[d]))
                close(z[k], float(replay[col]))
            close(z["qty"], float(secondary["v"]))
            close(z["final"], float(secondary["c"]))
            close(z["settlement_diagnostic"], float(secondary["s"]))
            close(z["not_last_times_qty"], float(replay["amount_minus_trade_price_qty"]))
            hi = float(secondary["h"])
            z.update(five_minutes(five[d], quotes[d]["lower"], hi))
            require(z["day_last"] <= hi, "Impossible last price")
            observations[d, c] = dict(day=d, contract=c, expiry=ends[c],
                benchmark=max(float(secondary[k]) for k in ("c", "s")), day_high=hi,
                close=float(secondary["c"]), settle=float(secondary["s"]), **z)
    return observations
