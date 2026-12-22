"""Verify market clocks, contracts and public controls; do not infer unobserved publication times."""
from pathlib import Path

import numpy as np

from . import contract_target as ct, target_precision_bridge as bridge, within_quote_tape as tape
from .record import VERIFY, close, digest, doc, mapped, measurement, months, read, require, rows

SPEC = VERIFY/"lc_evidence_within_quote_scope_20261223.json"
SOURCES = VERIFY/"lc_evidence_within_quote_sources_20261223.json"
FOLLOW = VERIFY/"lc_evidence_within_quote_checks_20261223.json"
TAIL = VERIFY/"lc_evidence_within_quote_continuation_20261223.json"
NEWS = VERIFY/"lc_evidence_within_quote_news_20261223.json"
PLAN = read(SPEC)
FILES = [*bridge.FILES, bridge.OUT, SPEC, SOURCES, FOLLOW, TAIL, NEWS, Path(tape.__file__).resolve(), Path(__file__).resolve()]
TERMS = ["front", "target", "further"]
ROLL = ["volume", "open_interest"]
BARS = ["09:55", "10:15", "11:30"]
MONTHS = months("2023-12", "2025-08")


def registry():
    return {**read(SOURCES), **read(NEWS)}


def references(folder, prior, daily):
    from bs4 import BeautifulSoup
    import pypdfium2 as pdf
    verified = {}
    for key, r in registry().items():
        f = (prior if key == "plan" else folder)/r["file"]
        require(f.stat().st_size == r["bytes"] and digest(f) == r["sha256"], "Source "+key)
        verified[key] = r["sha256"]
        if key == "daily":
            with pdf.PdfDocument(f) as report:
                def txt(j):
                    pg = report[j-1].get_textpage()
                    return "".join(pg.get_text_bounded().split())
                require("2025年8月14日" in txt(1), "Report date")
                row = txt(13)
                price = "".join(str(int(float(daily["2025-08-"+j]["P"]))) for j in ("14", "13", "12", "11", "08"))
                require("碳酸锂期货主力合约10:15收盘价" in row and
                        "SMM电池级碳酸锂现货平均价"+price in row, "Parallel clock")
        else:
            text = "".join(BeautifulSoup(f.read_bytes().decode("utf-8"), "html.parser").get_text().split())
            require(r["published"] in text and "碳酸锂" in text, "Publication")
            if key == "preview":
                require("2025-08-0808:18" in text and "矿山因采矿许可证到期" in text
                        and "暂无官方文件证实" in text and "主力LC2511" in text, "Preview")
            elif key == "after":
                require("8月11日" in text and "8月9日到期后已暂停" in text and
                        "报收涨停" in text and "LC2509" in text, "Follow-up")
            elif key == "index":
                require("指数的发布时间是什么时候？每个交易日的上午10：00-10:10" in text, "Index scope")
            elif key == "plan":
                require("拟从2024年2月5日" in text and "工作日上午10:00-10:10" in text
                        and "指数、电池级碳酸锂、工业级碳酸锂" in text, "Planned window")
            else:
                y = int(r["published"][:4])
                require("电池级碳酸锂" in text and f"{y}年8月1日起正式实施生效" in text and f"{y+1}年7月31日失效" in text, "Effective dates")
    return verified


def session_bars(bars, index, ref, code, day):
    window = bars[day]
    active = [v for v in window if float(v["vol"]) > 0]
    require(active, "No active bar")
    market = index[code, day]
    old = ref[code, day]
    fields = ct.ec.st.ca.aggregate(active)
    differences = [k for k, v in fields.items() if v != float(market[k])]
    close(fields["close_price"], float(market["close_price"]))
    close(fields["volume"], float(old["vol"]))
    turnover = sum(float(v["amount"]) for v in active)
    close(turnover, float(old["amount"]))
    close(sum(float(v["vol"]) for v in active), float(old["vol"]))
    require(all(float(old[key]) == float(market[key]) for key in ROLL), "Daily fields")
    intraday = {v["date"][11:16]: float(v["close"]) for v in active}
    require(len(intraday) == len(active) and sorted(intraday) == list(intraday), "Duplicate bar")
    return intraday, turnover/float(old["vol"]), differences


def leading(rows, day):
    live = [r for r in rows if r["trade_date"] == day and float(r["volume"]) > 0]
    counts = np.array([[float(r[k]) for k in ROLL] for r in live])
    winners = [np.flatnonzero(c == c.max()) for c in counts.T]
    require(all(len(v) == 1 for v in winners), "Tied lead")
    codes = [live[v[0]]["contract"] for v in winners]
    require(codes[0] == codes[1], "Different prior leaders")
    return codes[0]


def market(base, folder, refs):
    home = base/"第一阶段_产业依据与方程检验/研究复核"
    daily = mapped(measurement(home, "daily_local.csv", "计算结果"), "date")
    sources = references(refs, home/"缺口补采_20261217/期货与报价", daily)
    hist, old = ct.archive(home)
    d = rows(home/"补采_期货/数据表/market.csv", read(doc("gfex_extra"))["local_sha256"]["market.csv"])
    bars = {(r["contract"], r["trade_date"]): r for r in d}
    require(len(bars) == len(d) == 6119, "Entry count")
    days = sorted({x["trade_date"] for x in d})
    slots = {m: [t for t in days if t[:7] == m][:10] for m in months("2023-12", "2025-10")}
    cpi = ct.ec.rates.cpi()
    month_data = mapped(bridge.tp.tc.costs.panel(base), "month")
    dates = list(slots)
    def price(offset):
        return np.log([[float(daily[days[days.index(t)+offset]]["P"]) for t in slots[m]] for m in MONTHS])
    p = price(0)
    f = {k: np.full((20, 10), np.nan) for k in [*PLAN["checks"], "prior_leader", "preclose", "turnover_in_range"]}
    activity = np.full((20, 10, 3, 2), np.nan)
    board = np.zeros((20, 10, 2, 2))
    verified_volume = np.zeros((20, 10))
    tick = {name: np.full((20, 10), np.nan) for name in ("open", "pre", "post")}
    age = np.full((20, 10, 2), np.nan)
    minutes, audit, gaps, unpriced = [], [], [], []
    prior_lead = []
    for i, month in enumerate(MONTHS[1:]):
        front, code, far = ["LC"+m[2:].replace("-", "") for m in dates[1+i:4+i]]
        group = slots[month]
        require(len(group) == 10 and month_data[month]["contract"] == code and
                month_data[month]["quote_date"] == group[9], "Timing")
        before_month = days[days.index(group[0])-1]
        require(before_month[:7] == MONTHS[i], "Preceding month end")
        lead = leading(d, before_month)
        prior_lead.append(lead == code)
        intraday = {c: ct.bars_by_day(folder, hist[c, "5min"], c, group) for c in [front, code]}
        ticks = tape.read_window(folder, hist[code, "tick"], code, group, old)
        dated = month_data[MONTHS[i]]["published_at"]
        require(dated[:10] < group[9], "Lagged production bulletin")
        for j, day in enumerate(group):
            live = [r for r in d if r["trade_date"] == day and float(r["volume"]) > 0]
            counts = np.array([[float(r[k]) for k in ROLL] for r in live])
            board[i, j] = [counts.max(0), counts.sum(0)]
            ref = bars[lead, day]
            require(float(ref["volume"]) > 0 and float(ref["low_price"]) <= float(ref["close_price"]) <=
                    float(ref["high_price"]), "Fixed prior leader")
            f["prior_leader"][i, j] = float(ref["close_price"])
            detail = dict(month=month, day=day, session=j+1, prior_release=dated, log_spot=p[i+1, j],
                          prior_day=before_month, prior_code=lead)
            for k, c in enumerate([front, code, far]):
                term = TERMS[k]
                detail[term] = c
                r = bars.get((c, day))
                detail[term+"_unequal"] = ""
                if not r:
                    require(not k and not any(float(v["vol"]) for v in intraday[c][day])
                            and float(old[c, day]["vol"]) == 0, "Missing leg")
                    gaps.append([c, day])
                    for field in [*ROLL, "active_until", "settlement_status"]:
                        detail[term+"_"+field] = ""
                    continue
                month_end = dates[1+i+k]
                if month_end == "2025-10":
                    require(c == "LC2510" and r["expiry_rule_proxy"][:7] == month_end, "Outside sample")
                else:
                    require(r["expiry_rule_proxy"] == slots[month_end][9], "Delivery index")
                require(
                        0 < float(r["low_price"]) <= float(r["close_price"]) <= float(r["high_price"])
                        and float(r["volume"]) > 0 and float(r["open_interest"]) >= 0, "Traded leg")
                for h, field in enumerate(ROLL):
                    activity[i, j, k, h] = float(r[field])
                    detail[term+"_"+field] = r[field]
                detail[term+"_settlement_status"] = r["settlement_flag"]
                detail[term+"_active_until"] = ""
                if k == 2:
                    f["next_plus_one"][i, j] = float(r["close_price"])
                    continue
                points, vwap, fields = session_bars(intraday[c], bars, old, c, day)
                detail[term+"_unequal"] = "|".join(fields)
                last = max(points)
                detail[term+"_active_until"] = last
                age[i, j, k] = (15-int(last[:2]))*60-int(last[-2:])
                if not k:
                    continue
                require(not set(fields)-{"volume"}, "Target daily OHLC")
                seal = ticks[day]
                close(seal["final"], float(r["close_price"]))
                close(seal["turnover"]/seal["volume"], vwap)
                low, high = float(r["low_price"]), float(r["high_price"])
                require(low <= seal["at_min"] <= seal["at_max"] <= high, "Snapshot range")
                detail.update(seal, one_price=low == high)
                if low <= vwap <= high:
                    f["turnover_in_range"][i, j] = vwap
                f["preclose"][i, j] = seal["early_final"]
                require(day != "2024-12-17", "Tick transition")
                step = 50 if day < "2024-12-17" else 20
                detail.update(tick_size=step, settlement_raw=r["settlement_raw"], floor_vwap=int(vwap//step)*step)
                tick["open"][i, j] = seal["open"]
                for tag, key in [("pre", "before_price"), ("post", "after_price")]:
                    if seal[key]:
                        tick[tag][i, j] = seal[key]
                verified_volume[i, j] = seal["volume"]
                f["close"][i, j] = float(r["close_price"])
                f["vwap"][i, j] = vwap
                if r["settlement_flag"] == "in_range":
                    q = float(r["settlement_raw"])
                    require(float(r["low_price"]) <= q <= float(r["high_price"]), "Settlement")
                    f["settlement_in_range"][i, j] = q
                else:
                    unpriced.append([c, day, r["settlement_flag"]])
                for t in BARS:
                    if t in points:
                        f[t][i, j] = points[t]
                minutes.append(points)
            audit.append(dict(detail, **{k: v[i, j] if np.isfinite(v[i, j]) else "" for k, v in f.items()}))
    require(slots["2025-08"][5:7] == ["2025-08-08", "2025-08-11"], "Separate announcement dates")
    require(len(audit) == len(minutes) == 200 and
            unpriced == [["LC2509", "2025-08-11", "outside_range"]], "Known invalid date")
    require(np.isfinite(activity[:, :, 1:]).all() and len(gaps) == 7, "Fixed maturity coverage")
    for k in ("close", "10:15", "11:30", "vwap", "next_plus_one"):
        require(np.isfinite(f[k]).all(), "Missing proxy")
    common = sorted(set.intersection(*(set(v) for v in minutes)))
    cube = np.log(np.array([[v[t] for v in minutes] for t in common])).reshape(len(common), 20, 10)
    release = [a["prior_release"][:10] for a in audit if a["session"] == 1]
    early, late = [np.array([a["day"] for a in audit if a["session"] == j]) for j in [3, 6]]
    return dict(tick={k: np.log(v) for k, v in tick.items()}, volume=verified_volume, p=p,
                prior_lead=np.array(prior_lead), lag=price(-1), lead=price(1),
                cpi=np.log([cpi[m][0] for m in MONTHS])[:, None],
                quotes={k: np.log(v) for k, v in f.items()}, activity=activity, board=board, age=age,
                clock=(common, cube), sources=sources, gaps=gaps, invalid=unpriced, release=release,
                early=early, late=late, active=sum(map(len, minutes))), audit
