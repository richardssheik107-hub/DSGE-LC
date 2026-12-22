"""Post-screen timing, release and finite-history probes. Exploratory endpoints only."""
from calendar import monthrange
from hashlib import sha256
from pathlib import Path

import numpy as np

from . import target_precision_math as tm
from .record import VERIFY, close, doc, mapped, measurement, read, require, rows

SPEC = VERIFY / "lc_evidence_target_precision_followup_20261223.json"
PLAN = read(SPEC)
CLOCK = VERIFY / "lc_evidence_target_precision_clock_20261223.json"
FILES = [SPEC, CLOCK, Path(__file__).resolve()]


def shift(snapshot, data, valid):
    """Change in the centered covariance in fixed units. No fitted regressors."""
    def raw(k):
        return np.log(np.array([x[k] for x in snapshot]))
    def trimmed(x):
        y = x[valid]
        return y-y.mean()
    p, b = trimmed(data["p"]), trimmed(data["b"])
    w, h = trimmed(np.diff(raw("spot"))), trimmed((raw("f")-raw("spot"))[1:])
    point = raw("future")[:-1]
    dp = trimmed(point-raw("spot")[1:])
    df = trimmed(point+data["b"]-raw("f")[1:])
    close(abs(b-h-(df-dp)).max(), 0., 1.e-12)
    base = np.linalg.norm(p)*np.linalg.norm(b)
    cross = float(p@b/base)
    terms = dict(initial=float(w@h/base), move_growth=float((p-w)@(b+h)/2/base),
                 move_futures=float((p+w)@df/2/base), move_spot=float(-(p+w)@dp/2/base))
    close(sum(terms.values()), cross, 1.e-11)
    return dict(n=int(valid.sum()), ending=cross, earlier=float(np.corrcoef(w, h)[0, 1]),
                new_spread_old_price=float(np.corrcoef(w, b)[0, 1]),
                old_spread_new_price=float(np.corrcoef(p, h)[0, 1]), terms=terms)


def comparison(target, pred, baseline):
    gains = abs(target-baseline)-abs(target-pred)
    improvement = (target-baseline)**2-(target-pred)**2
    drops = (gains.sum()-gains)/(len(gains)-1)
    return dict(absolute=float(gains.mean()), squared=float(improvement.mean()),
                wins=int((gains > 0).sum()), leave=[float(drops.min()), float(drops.max())])


def replay(y, news, issues, ends):
    """Forecast log(P_end/F_issue), using prior reported growth. No current expiry training."""
    require(len(y) == len(news) == len(issues) == len(ends) and
            (issues < ends).all() and np.all(issues[1:] > issues[:-1])
            and np.all(ends[1:] > ends[:-1]), "Chronology")
    rec = []
    for j, stamp in enumerate(issues):
        ix = np.flatnonzero(ends < stamp)
        if len(ix) < 8:
            continue
        require(max(ix) < j, "Late training")
        x, t = news[ix], y[ix]
        cc = x-x.mean()
        require(cc@cc > 1.e-12, "Constant news")
        slope = (cc@(t-t.mean()))/(cc@cc)
        guess = t.mean() + (news[j]-x.mean())*slope
        coef, _, rank, _ = np.linalg.lstsq(np.column_stack([np.ones_like(x), x]), t, rcond=None)
        require(rank == 2, "Missing release rank")
        close(guess, coef[0]+coef[1]*news[j], 1.e-11)
        rec.append(dict(origin=stamp, end=ends[j], train=len(ix), known=ends[max(ix)], signal=news[j],
                        slope=slope, average=t.mean(), adjusted=guess, realized=y[j]))
    require(len(rec) > 1, "No history after warmup")
    y0, avg, out = [np.array([v[k] for v in rec]) for k in ("realized", "average", "adjusted")]
    return dict(n=len(y0), first=rec[0]["origin"], last=rec[-1]["origin"],
                mae=float(abs(y0-out).mean()), average_mae=float(abs(y0-avg).mean()),
                raw_mae=float(abs(y0).mean()), over_mean=comparison(y0, out, avg),
                over_zero=comparison(y0, out, 0.)), rec


def extra_checks(data, snapshots, logs):
    changes = {}
    for key, sample in snapshots.items():
        mask = np.array([z["age"] <= 7 for z in sample])
        changes[key] = dict(full=shift(sample, data, np.ones(20, bool)),
                            fresh=shift(sample, data, mask[1:] & mask[:-1]))
    issues, ends = [np.array([z[k] for z in logs[1:]]) for k in ["issue", "terminal"]]
    require(np.all(issues[1:] == ends[:-1]), "Date continuity")
    stamp = [z["previous"][:7] for z in logs]
    days = np.array([monthrange(*map(int, t.split("-")))[1] for t in stamp])
    require([z["previous"][:7] for z in logs[1:]] == [z["issue"][:7] for z in logs[:-1]],
            "Daily rates")
    slope = np.diff(np.log(days))
    flash = {"monthly": data["report"], "daily": data["report"]-slope}
    report, private = {}, []
    for name, rate in flash.items():
        adjusted, tape = replay(data["err"], rate, issues, ends)
        private.extend(dict(field=name, **z) for z in tape)
        ranges = {}
        for length in tm.PLAN["delete_levels"]:
            _, keep = tm.cut_masks(20, length)
            cor = [np.corrcoef(data["err"][m], rate[m])[0, 1] for m in keep]
            ranges["cut"+str(length)] = [float(min(cor)), float(max(cor))]
        adjusted.update(corr=float(np.corrcoef(data["err"], rate)[0, 1]), influence=ranges)
        report[name] = adjusted
    report["calendar_corr"] = float(np.corrcoef(data["err"], slope)[0, 1])
    return dict(timing=changes, replay=report), private


def draws():
    seeds, n = PLAN["seeds"], PLAN["draws"]
    require(len(set(seeds)) == 2 and n > 0, "Seed design")
    raw = np.vstack([2*np.random.Generator(np.random.PCG64(seed)).integers(
        0, 2, size=(n, 69*4), dtype=np.int8)-1 for seed in seeds])
    return raw.astype(float), sha256(raw.tobytes()).hexdigest()


def sampled(mat, signs, length):
    # The first eleven observations in the extended history equal the core window.
    m = mat[:, :, :length]
    z = m-m.mean(2, keepdims=True)
    sd = np.sqrt(np.einsum("ijk,ijk->ij", z, z))
    valid = (sd > 1.e-13).all(1)
    require(len(signs) == len(valid) and valid.all(), "Degenerate history")
    def corr(i, j):
        return np.einsum("ij,ij->i", z[:, i], z[:, j])/(sd[:, i]*sd[:, j])
    return dict(pq=corr(0, 1), ps=corr(0, 2), now=corr(0, 3), gap=corr(0, 3)-corr(3, 4))


def one(tape, signs, gaps):
    fields = ["price", "route", "stock", "spread", "next"]
    a = np.ascontiguousarray(np.vstack([tape[k] for k in fields]).T)
    realized = (signs@a).reshape(len(signs), len(fields), 15)
    res = {}
    for label, n in [("core", 11), ("extended", 15)]:
        m = sampled(realized, signs, n)
        profile = tm.flags(m)["all"]
        meet = m["gap"] >= gaps[label]
        tally = np.stack([profile, meet, profile & meet], axis=1)
        res[label] = tally.reshape(2, -1, 3).sum(1)
    return res


def distribution(results):
    # Keep maxima conditional on each design. No inference from a winning row.
    summary = {}
    for tag in tm.PLAN["joint"]:
        count = np.stack([z[tag] for z in results])
        require(count.shape == (495, 2, 3) and np.all(count[:, :, 2] <= count[:, :, :2].min(2)),
                "Complete candidates")
        total = count.sum(1)
        summary[tag] = dict(low=total.min(0).tolist(), median=np.median(total, axis=0).tolist(),
                            high=total.max(0).tolist(), nonempty=(total > 0).sum(0).tolist(),
                            seed_high=count.max(0).tolist())
    return dict(plan=PLAN, columns=["four_signs", "at_least_gap", "intersection"], results=summary)


def rotations(base, logs):
    """Keep actual LC expiries, rotate only issue sessions across the entire chain."""
    home = base/"第一阶段_产业依据与方程检验/研究复核"
    daily = mapped(measurement(home, "daily_local.csv", "计算结果"), "date")
    bars = rows(home/"补采_期货/数据表/market.csv", read(doc("gfex_extra"))["local_sha256"]["market.csv"])
    slots = {"prior": [], "inclusive": []}
    x = np.zeros((21, 10, 2))
    target = []
    for i, v in enumerate(logs):
        chosen = [b for b in bars if b["contract"] == v["contract"] and b["trade_date"][:7] == v["month"]
                  and b["trade_date"] <= v["issue"]]
        chosen.sort(key=lambda b: b["trade_date"])
        calendar = [row["trade_date"] for row in chosen]
        require(len(set(calendar)) == len(chosen) == 10 and calendar[-1] == v["issue"],
                "Ten original sessions")
        for j, b in enumerate(chosen):
            require(float(b["volume"]) > 0 and b["expiry_rule_proxy"] == v["terminal"] and
                    0 < float(b["low_price"]) <= float(b["close_price"]) <= float(b["high_price"]),
                    "Early-month trade")
            x[i, j] = [float(daily[calendar[j]]["P"]), float(b["close_price"])]
        for key, seq in slots.items():
            seq.append(calendar.index(v[key]))
        target.append(float(daily[v["terminal"]]["P"]))
    grid = np.log(x)
    expiry = np.log(np.array(target)[1:])
    def locate(ix):
        p, f = grid[np.arange(21), ix].T
        g, b, y = np.diff(p), (f-p)[1:], expiry-p[1:]
        def pair(mask):
            z = np.corrcoef([g[mask], b[mask], y[mask]])
            return [float(z[0, 1]), float(z[1, 2]), float(z[0, 1]-z[1, 2])]
        out = dict(full=pair(np.ones(20, bool)))
        for width in tm.PLAN["delete_levels"]:
            terms = np.array([pair(mask) for mask in tm.cut_masks(20, width, 1)[1]])
            out["cut"+str(width)] = [terms.min(0).tolist(), terms.max(0).tolist()]
        return out
    rotations = {k: [locate(np.roll(v, shift)) for shift in range(21)] for k, v in slots.items()}
    return dict(plan=read(CLOCK), fixed=[locate(j) for j in range(10)], rotated=rotations)
