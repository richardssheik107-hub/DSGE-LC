"""Split co-movement into nearby basis and calendar-spread contributions."""
from pathlib import Path

import numpy as np

from . import target_precision_math as tm, contract_target as ct
from .record import VERIFY, close, doc, mapped, measurement, read, require, rows

SPEC = VERIFY / "lc_evidence_target_precision_legs_20261223.json"
FILES = [*ct.FILES, ct.OUT, SPEC, Path(__file__).resolve()]
PAIRS = dict(now=("growth", "basis"), near=("growth", "front"), calendar=("growth", "calendar"),
             finish=("basis", "forward"), deferred=("calendar", "between"),
             early=("front", "first"))


def split(fields, mask):
    require(np.sum(mask) >= 4, "Too few traded pairs")
    p, b, x, c = [fields[k][mask] for k in ["growth", "basis", "front", "calendar"]]
    close(abs(b-x-c).max(), 0., 1.e-11)
    def corr(u, v):
        a, z = fields[u][mask], fields[v][mask]
        require(np.std(a) > 1.e-12 and np.std(z) > 1.e-12, "Degenerate clock")
        return float(np.corrcoef(a, z)[0, 1])
    out = {k: corr(*v) for k, v in PAIRS.items() if k != "early" or np.any(fields["first"] != 0)}
    norm = np.linalg.norm(p-p.mean())*np.linalg.norm(b-b.mean())
    out["near_part"] = float((p-p.mean())@x/norm)
    out["calendar_part"] = float((p-p.mean())@c/norm)
    close(out["near_part"]+out["calendar_part"], out["now"], 1.e-11)
    return out


def summary(fields, keep):
    out = dict(n=int(keep.sum()), full=split(fields, keep))
    for length in tm.PLAN["delete_levels"]:
        subset = tm.cut_masks(len(keep), length, lag=1)[1] & keep
        a = [split(fields, mask) for mask in subset]
        out["cut"+str(length)] = {k: [min(w[k] for w in a), max(w[k] for w in a)] for k in a[0]}
    return out


def collect(base, logs):
    home = base/"第一阶段_产业依据与方程检验/研究复核"
    daily = mapped(measurement(home, "daily_local.csv", "计算结果"), "date")
    bars = rows(home/"补采_期货/数据表/market.csv", read(doc("gfex_extra"))["local_sha256"]["market.csv"])
    index = {(x["contract"], x["trade_date"]): x for x in bars}
    times = sorted({x["trade_date"] for x in bars})
    matched = np.zeros((20, 10), bool)
    # The current month contract is last month's next contract.
    spot, next_contract = np.zeros((2, 21, 10))
    front = np.full((20, 10), np.nan)
    def close_on(day, key, terminal):
        row = index.get((key, day))
        if row is None or float(row["volume"]) <= 0:
            return np.nan
        require(row["expiry_rule_proxy"] == terminal and
                0 < float(row["low_price"]) <= float(row["close_price"]) <= float(row["high_price"]),
                "Maturity or price mismatch")
        return np.log(float(row["close_price"]))
    missing = []
    pairs = []
    for i, v in enumerate(logs):
        grid = [d for d in times if d[:7] == v["month"] and d <= v["issue"]]
        require(len(grid) == 10 and grid[9] == v["issue"] < v["terminal"], "Session index")
        for j, day in enumerate(grid):
            spot[i, j] = np.log(float(daily[day]["P"]))
            next_contract[i, j] = close_on(day, v["contract"], v["terminal"])
            if not i:
                continue
            near = logs[i-1]["contract"]
            require(logs[i-1]["terminal"] == v["issue"] and day <= v["issue"], "Near expiry")
            front[i-1, j] = close_on(day, near, v["issue"])
            ok = np.isfinite(front[i-1, j])
            matched[i-1, j] = ok
            if not ok:
                missing.append(dict(month=v["month"], session=j+1, contract=near))
            pairs.append(dict(day=day, session=j+1, front=near, target=v["contract"],
                              start=v["issue"], end=v["terminal"], traded=bool(ok),
                              spot_log=spot[i, j], near_log=front[i-1, j] if ok else "",
                              next_log=next_contract[i, j]))
    require(np.isfinite(next_contract).all(), "Unavailable next quote")
    expiry = np.log([float(daily[z["terminal"]]["P"]) for z in logs[1:]])
    values = dict(growth=np.diff(spot, axis=0), basis=next_contract[1:]-spot[1:],
                  front=front-spot[1:], calendar=next_contract[1:]-front,
                  between=np.repeat((expiry-spot[1:, 9])[:, None], 10, axis=1),
                  first=spot[1:, 9:]-spot[1:], forward=expiry[:, None]-spot[1:])
    close(abs(values["forward"]-values["first"]-values["between"]).max(), 0., 1.e-11)
    balanced = matched.all(1)
    require(balanced.sum() >= 10, "Too few balanced contracts")
    # No interval remains between day ten and the first expiry on day ten.
    saved = {}
    for j in range(10):
        fields = {k: z[:, j] for k, z in values.items()}
        saved[str(j+1)] = {
            "available": summary(fields, matched[:, j]),
            "balanced": summary(fields, balanced),
        }
    return dict(plan=read(SPEC), matched=int(matched.sum()), missing=missing,
                balanced=int(balanced.sum()), sessions=saved), pairs


def settlement(folder, pairs):
    """Post-analysis endpoint check. Near-leg weighted values can include already traded days."""
    cert = ct.validate(read(ct.OUT))["local_sha256"]
    source = rows(folder/"contracts.csv", cert["contracts.csv"])
    daily = rows(folder/"delivery_days.csv", cert["delivery_days.csv"])
    require((len(source), len(daily), len(pairs)) == (20, 200, 200), "Settlement support")
    targets = ["expiry_spot", "delivery_spot", "weighted_spot", "vwap"]
    changes = {k: np.diff(np.log([float(z[k]) for z in source])) for k in targets}
    out = {}
    for j in range(7):
        calendar, fraction = [], []
        for i, (u, v) in enumerate(zip(source[:-1], source[1:], strict=True)):
            quote = pairs[10*(i+1)+j]
            day = daily[10*i+j]
            require(quote["day"] == day["date"] < u["expiry"] == quote["start"]
                    and u["contract"] == day["contract"] == quote["front"]
                    and v["contract"] == quote["target"] and v["expiry"] == quote["end"],
                    "Calendar and terminal linkage")
            close(quote["near_log"], np.log(float(day["close"])), 1.e-11)
            calendar.append(quote["next_log"]-quote["near_log"])
            fraction.append(sum(float(q["volume"]) for q in daily[10*i:10*i+j+1])/float(u["volume"]))
        out[str(j+1)] = dict(n=19, correlations={k: float(np.corrcoef(calendar, z)[0, 1])
                                                 for k, z in changes.items()},
                             accrued=float(np.median(fraction)))
    return out
