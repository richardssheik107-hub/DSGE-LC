"""Retrospective four-variable comparison on two archived G6 rules, without refitting."""
import argparse
from pathlib import Path

import numpy as np

from . import main_candidate as main
from .record import (VERIFY, check_hashes, close, digest, doc, fingerprints, finish, intake,
                     mapped, measurement, months, private_directory, read, require, rows, write_json)

wr, bridge = main.pc.wr, main.pc.qa.bridge
FILES = list(dict.fromkeys([*main.FILES, main.OUT, *bridge.FILES, bridge.OUT, Path(__file__).resolve()]))
OUT = VERIFY / "lc_evidence_market_joint_20261223.json"
DATES = months("2024-05", "2025-09")
CLOCKS = [str(i+1) for i in range(10)] + ["week", "end"]
LABELS = [f"{s}/{f}/{c}" for s in ("SMM", "Mysteel") for f in ("close", "settle") for c in CLOCKS]
WINDOWS = {"short": [0, 11], "matched": [0, 15], "quotes": [0, 16], "post_label": [9, 15]}
SHARES = {"free": 0., "half": .5, "all": 1.}
METRICS = ["pq", "pi", "pb", "qi", "qb", "ib", "partial_ib_pq", "sd_p", "sd_q", "sd_i", "sd_b"]
PLAN = dict(roles=main.ROLES, seed=wr.wr.PLAN["seed"], levels=[52, 69], months=DATES,
            windows=WINDOWS, metrics=METRICS, observed=LABELS, primary=[9, 33],
            chains="log real spot and primary tonnes and survey growth; log F/P for next LC",
            stock="inv + lambda*(physical-inv) + constant, fixed 0..1 and nonnegative",
            shares=SHARES, grid=16, guard=1.e-12, separation=1.e-9, paths=256,
            scope="Retrospective aligned changes, not a forecast, independent cohorts or new policy.")
TABLES = ["calendar.csv", "profiles.csv", "bounds.csv", "sensitivity.csv"]


def observations(base, night):
    home = base/"第一阶段_产业依据与方程检验/研究复核"
    inventory = base/"排产时点_20261220/库存口径/正式"
    weekly = mapped(intake(home, "lc_inventory.csv"), "date")
    panel = mapped(bridge.tp.tc.costs.panel(base), "month")
    monthly = mapped(rows(inventory/"monthly.csv",
                          read(bridge.tp.tc.cm.pc.OUT)["local_sha256"]["monthly.csv"]), "month")
    daily = mapped(measurement(home, "daily_local.csv", "计算结果"), "date")
    bars = rows(home/"补采_期货/数据表/market.csv", read(doc("gfex_extra"))["local_sha256"]["market.csv"])
    market = {(v["contract"], v["trade_date"]): v for v in bars}
    require(len(market) == len(bars), "Duplicate contract date")
    book = mapped(rows(night/"合约终值_D/contracts.csv",
                       read(main.pc.ep.ct.OUT)["local_sha256"]["contracts.csv"]), "contract")
    days = sorted({d for _, d in market})
    cpi = bridge.tp.tc.ec.rates.cpi()
    series, calendar, flags = [], [], []
    for j, t in enumerate(DATES):
        tag = "LC"+str(np.datetime64(t, "M")+1)[2:].replace("-", "")
        week = max(w for w in weekly if w[:7] == t)
        dates = [d for d in days if d[:7] == t]
        v = panel[t]
        close(cpi[t][0], float(v["cpi"]), 2.e-10)
        if j < 16:
            require(tag == v["contract"] and dates[9] == v["quote_date"], "Panel key")
        q = sum(float(v[k+"_t"]) for k in ("sc", "mica", "salt"))
        stock, other = float(weekly[week]["smelter_t"]), float(monthly[t]["text"])
        close(stock, float(monthly[t]["book"]))
        require((tag in book) == (j < 16) and monthly[t]["book_date"] == week, "Matched month")
        if tag in book:
            b = book[tag]
            expiry = [d for d in days if d[:7] == DATES[j+1]][9]
            require(b["expiry"] == expiry and b["start"] == dates[9], "Expiry and quote")
            close(float(b["expiry_spot"]), float(daily[expiry]["P"]))
        for slot, d in zip(CLOCKS, dates[:10]+[week, dates[-1]]):
            bar = market[tag, d]
            rule = bar["expiry_rule_proxy"]
            prices = [float(daily[d]["P"]), float(bar["close_price"]), float(bar["settlement_price"])]
            p, f, h = prices
            require(min(*prices, q, stock, other, float(bar["volume"])) > 0 and d < rule and
                    (rule == expiry if tag in book else rule[:7] == "2025-10"), "Positive active quote")
            if tag in book and slot == "10":
                for value, field in zip(prices, ("spot10", "close10", "settle10")):
                    close(value, float(b[field]))
            if bar["settlement_flag"] != "in_range":
                flags.append([tag, d, slot, bar["settlement_flag"]])
            calendar.append(dict(month=t, slot=slot, day=d, contract=tag, rule=rule, matched=tag in book,
                                 spot=p, close=f, settle=h, flag=bar["settlement_flag"], cpi=cpi[t][0],
                                 q=q, survey=week, smm=stock, mysteel=other, release=monthly[t]["reported"]))
            series.append([np.log(p/cpi[t][0]), np.log(f/p), np.log(h/p), *np.log([q, stock, other])])
    x = np.asarray(series).reshape(17, 12, 6)
    price, basis, goods = bridge.load(base, inventory, bridge.tp.validate(read(bridge.tp.OUT)))
    for a, b in [(x[:, :10, 0], price[5:]), (x[:16, :10, 1], basis[4:]),
                 (np.diff(x[:16, 0, 3:].T), goods[[0, 2, 3]])]:
        np.testing.assert_allclose(a, b, atol=1.e-12, rtol=0.)
    dx = np.diff(x, axis=0)
    panel = np.concatenate([np.stack([dx[:, :, 0], dx[:, :, 3], dx[:, :, i], x[1:, :, f]],
                                     axis=-1).transpose(1, 0, 2) for i in (4, 5) for f in (1, 2)])
    # Next month's tenth session, not the delivery or last settlement quote.
    future = np.broadcast_to((x[2:, 9, 0, None]-x[1:-1, :, 0]).T, (4, 12, 15)).reshape(48, 15)
    return panel, future, calendar, flags


def histories(night):
    prior = read(wr.OUT)["cases"]
    result = {}
    for role, key in main.ROLES.items():
        ref = main.fw.inputs()[key][0]
        info, z = wr.repack(night/"双窗实物B"/key, key, ref)
        require(info["valid"] and all(prior[key][k] == v for k, v in info.items()), "Archived rows")
        require(digest(night/"原料投影政策"/key/"rule.npz") == ref["frozen"] and
                digest(night/"原料随机"/key/"order6.npz") == ref["policy"], "Frozen policy")
        tape = {k: z[:, 52:69, j] for j, k in enumerate(wr.fo.pc.KEYS)}
        require(z.shape[:2] == (256, 69) and np.isfinite(z).all() and
                (tape["physical"] > tape["inv"]).all() and (tape["inv"] > 0.).all(), "Full tapes")
        np.testing.assert_allclose(sum(tape["q_"+k] for k in ("sc", "mica", "salt")), tape["q"],
                                   rtol=0., atol=1.e-8)
        result[role] = tape
    return result


def model(z, share):
    change = lambda x: np.diff(np.log(x))
    inv = z["inv"]+share*(z["physical"]-z["inv"])
    return np.stack([change(z["spot"]), change(z["q"]), change(inv),
                     np.log(z["forward"]/z["spot"])[:, 1:]], axis=-1)


def residual_pair(x, stock):
    """Batched Frisch-Waugh residuals. stock can hold a full grid of inventory definitions."""
    design = np.concatenate([np.ones_like(x[:, :, :1]), x[:, :, :2]], axis=2)
    u, r = np.linalg.qr(design)
    require(np.max(np.linalg.cond(r)) < 1.e8, "Ill-conditioned controls")

    def residual(a):
        return a-u@(u.swapaxes(1, 2)@a)

    b, i = residual(x[:, :, 3:4]), residual(stock)
    length = np.linalg.norm(b, axis=1, keepdims=True)
    require(length.min() > 1.e-10 and np.linalg.norm(i, axis=1).min() > 1.e-10,
            "Degenerate partial correlation")
    return b/length, i


def profiles(x):
    centered = x-x.mean(axis=1, keepdims=True)
    norm = np.linalg.norm(centered, axis=1)
    require(np.isfinite(norm).all() and norm.min() > 1.e-10, "Flat or missing series")
    z = centered/norm[:, None, :]
    r = (z.swapaxes(1, 2)@z)[:, *np.triu_indices(4, 1)]
    b, i = residual_pair(x, x[:, :, 2:3])
    partial = (b*i).sum(axis=1)/np.linalg.norm(i, axis=1)
    return np.column_stack([r, partial, norm/np.sqrt(x.shape[1]-1)])


def surface(z, n):
    """Growth at vertices and per-change uniform bilinear interpolation errors.

    Compactify an arbitrary constant amount C >= 0 via r=M/(M+C).
    For X=(I+lambda*E)/M and Z=1+r*(X-1), g=diff(log Z)/r.
    At r=0 use the limiting vector diff(X). For r>0 the removed scalar
    is common to all dates, so correlations remain unchanged.
    """
    i = z["inv"]
    scale = np.sqrt(i.min(1)*z["physical"].max(1))[:, None]
    v, e = i/scale, (z["physical"]-i)/scale
    r = np.linspace(0., 1., n+1)
    lam = r**1.3
    x = v[:, :, None]+e[:, :, None]*lam
    dx = np.diff(x, axis=1)
    h = 1.+(x[:, :, :, None]-1.)*r
    require((h > 0).all() and (e >= 0).all(), "Positive inventory")
    g = np.empty((*dx.shape, n+1))
    g[:, :, :, 0] = dx
    g[:, :, :, 1:] = np.log1p(dx[:, :, :, None]*r[1:]/h[:, :-1, :, 1:])/r[1:]
    # Z increases in lambda. e_t*Z_{t-1}-e_{t-1}*Z_t is affine in r, independent of lambda.
    low = np.minimum(h[:, :, :-1, :-1], h[:, :, :-1, 1:])
    det = e[:, 1:]*v[:, :-1]-e[:, :-1]*v[:, 1:]
    line = np.diff(e, axis=1)[:, :, None]*(1.-r)+det[:, :, None]*r
    div = e[:, :, None, None]/low
    dll = (r[1:]*np.maximum(abs(line[:, :, :-1]), abs(line[:, :, 1:]))[:, :, None, :]*
           (div[:, 1:]+div[:, :-1])/(low[:, 1:]*low[:, :-1]))
    # g = integral from X_{t-1} to X_t of 1/(1+r*(u-1)) du.
    radius = np.maximum(abs(x[:, :, :-1]-1.), abs(x[:, :, 1:]-1.))
    span = np.maximum(abs(dx[:, :, :-1]), abs(dx[:, :, 1:]))
    drr = ((2*span*np.maximum(radius[:, 1:], radius[:, :-1])**2)[:, :, :, None]/
           np.minimum(low[:, 1:], low[:, :-1])**3)
    error = (np.diff(lam)[None, None, :, None]**2*dll+np.diff(r)**2*drr)/8.
    return g.reshape(*dx.shape[:2], -1), error.reshape(*dx.shape[:2], -1)


def corner(x, op):
    y = op(x[:, :-1], x[:, 1:])
    return op(y[:, :, :-1], y[:, :, 1:])


def bound(x, grid, error):
    """Orthogonal residualization is a contraction. A nonpositive floor gives no certificate."""
    b, i = residual_pair(x, grid)
    n = int(np.sqrt(error.shape[-1]))
    dots = (b*i).sum(1).reshape(-1, n+1, n+1)
    norms = np.linalg.norm(i, axis=1).reshape(-1, n+1, n+1)
    slack = np.linalg.norm(error, axis=1).reshape(-1, n, n)+PLAN["guard"]
    low = corner(dots, np.minimum)-slack
    high = corner(norms, np.maximum)+slack
    floor = np.where(low > 0, low/high, -1.).min((1, 2))
    vertex = (dots/norms).min((1, 2))
    require((floor <= vertex+1.e-12).all(), "Bound exceeds a vertex")
    return floor, vertex


def omissions(window):
    a, b = WINDOWS[window]
    yield 0, "full", np.arange(a, b)
    if window != "post_label":
        for width in (1, 2):
            for start in range(a, b-width+1):
                keep = [j for j in range(a, b) if not start <= j < start+width]
                yield width, DATES[start+1], np.array(keep)


def needed(floor, observed_max):
    """Relative distance of ONE residual to the nearest ray making rho <= observed_max."""
    # Use a nonnegative cap for a conservative, acutely angled distance.
    a, c = np.maximum(0., floor), max(0., observed_max)
    return np.maximum(0., a*np.sqrt(1.-c*c)-c*np.sqrt(1.-a*a))


def describe(x):
    return [float(a) for a in (np.min(x), np.median(x), np.max(x))]


def profile_rows(w, label, x, future, saved):
    a, b = WINDOWS[w]
    result = profiles(x[:, a:b])
    future_corr = [None]*len(x)
    if b <= 15:
        f = future[:, a:b]
        basis = x[:, a:b, 3]
        unit = lambda y: (y-y.mean(1, keepdims=True))/np.linalg.norm(
            y-y.mean(1, keepdims=True), axis=1, keepdims=True)
        future_corr = (unit(f)*unit(basis)).sum(axis=1).tolist()
    for j, vector in enumerate(result):
        saved.append(dict(window=w, group=label, index=LABELS[j] if label == "survey" else j,
                          **dict(zip(METRICS, vector)), future=future_corr[j]))
    return result, future_corr


def experiment(obs, future, tapes):
    prof, bounds, sensitive = [], [], []
    models = {k: {s: model(z, l) for s, l in SHARES.items()} for k, z in tapes.items()}
    grids = {k: surface(z, PLAN["grid"]) for k, z in tapes.items()}
    windows = {}
    for w in WINDOWS:
        observed, targets = profile_rows(w, "survey", obs, future, prof)
        summary = dict(primary=observed[PLAN["primary"]].tolist(), future=targets[9],
                       observed=observed[:, 6].tolist(), model={}, omissions={})
        fits = {}
        for role, views in models.items():
            fits[role] = {}
            for s, x in views.items():
                mat, f = profile_rows(w, role+"/"+s, x, x[:, 1:, 0], prof)
                fits[role][s] = mat
                summary["model"][role+"/"+s] = dict(median=np.median(mat, axis=0).tolist(),
                    partial=describe(mat[:, 6]), future=None if f[0] is None else describe(f))
        # Count same-tape improvements separately, no weighting or selection on an omnibus score.
        summary["wins"] = {}
        for s in SHARES:
            a, b = [fits[role][s] for role in main.ROLES]
            gap = abs(a[:, None, :7]-observed[:, :7])-abs(b[:, None, :7]-observed[:, :7])
            wins = []
            for d in (gap, -gap):
                better = d < -1.e-10
                counts = np.column_stack([better.sum(0), better.all(axis=2).sum(0)])
                wins.append(dict(primary=counts[PLAN["primary"]].tolist(), low=counts.min(0).tolist(),
                                 high=counts.max(0).tolist()))
            summary["wins"][s] = wins

        for width, start, keep in omissions(w):
            empirical = profiles(obs[:, keep])[:, 6]
            top = float(empirical.max())
            for role, (grid, error) in grids.items():
                lo, vertices = bound(models[role]["free"][:, keep], grid[:, keep], error[:, keep])
                margin = lo-top
                threshold = top+PLAN["separation"]
                key = role+"/"+str(width)
                result = dict(top=top, lo=float(lo.min()), margin=float(margin.min()),
                              vertex=float(vertices.min()), above=int(sum(lo > threshold)),
                              grid_above=int(sum(vertices > threshold)))
                if not width:
                    result["adjustment_lower"] = describe(needed(lo, top))
                    result["batches"] = [int(sum(z > threshold)) for z in np.split(lo, 4)]
                summary["omissions"].setdefault(key, []).append(result)
                for label, u in zip(LABELS, empirical):
                    if role == "reference":
                        sensitive.append(dict(window=w, width=width, start=start, clock=label, partial=u))
                for j, (floor, vertex) in enumerate(zip(lo, vertices)):
                    bounds.append(dict(window=w, width=width, start=start, group=role, path=j,
                                       floor=floor, vertex=vertex, top=top, margin=margin[j]))
        for key, details in summary["omissions"].items():
            if len(details) > 1:
                summary["omissions"][key] = dict(
                    n=len(details), top=max(z["top"] for z in details),
                    **{field: min(z[field] for z in details) for field in ("margin", "above", "grid_above")})
            else:
                summary["omissions"][key] = details[0]
        windows[w] = summary
        print(w, summary["omissions"], flush=True)
    return windows, (prof, bounds, sensitive)


def validate(v):
    check_hashes(v, FILES)
    require(v["plan"] == PLAN and list(v["windows"]) == list(WINDOWS) and
            v["flags"] == [["LC2509", "2025-08-11", "7", "outside_range"]] and
            v["estimation_ready"] is False, "Rules and limitations")
    for w, (a, b) in WINDOWS.items():
        data = v["windows"][w]
        y = np.asarray(data["observed"])
        require(y.shape == (48,) and np.max(abs(y)) <= 1. and
                (data["future"] is None) == (b == 16), "Measured scope")
        np.testing.assert_allclose(np.array(data["primary"])[:, 6], y[PLAN["primary"]], atol=1.e-12)
        for role in main.ROLES:
            full = data["omissions"][role+"/0"]
            close(full["top"], max(y))
            close(full["margin"], full["lo"]-max(y))
            close(full["adjustment_lower"][0], needed(full["lo"], max(y)))
            require(full["lo"] <= full["vertex"] and sum(full["batches"]) == full["above"],
                    "Full bound")
            for width in ([0] if w == "post_label" else range(3)):
                q = data["omissions"][role+"/"+str(width)]
                require(0 <= q["above"] <= q["grid_above"] <= PLAN["paths"] and
                        (q["above"] == PLAN["paths"]) == (q["margin"] > PLAN["separation"]) and
                        (width == 0 or q["n"] == b-a-width+1), "Matched sensitivity")
            for s in SHARES:
                info = data["model"][role+"/"+s]
                u, m, h = info["partial"]
                require(full["lo"] <= u <= m <= h <= 1. and (info["future"] is None) == (b == 16),
                        "Three inventory views")
                close(info["median"][6], m)
        for pair in data["wins"].values():
            counts = np.asarray([p["primary"] for p in pair])
            require(counts.shape == (2, 2, 8) and counts.min() >= 0 and
                    (counts.sum(0) <= PLAN["paths"]).all() and
                    (counts[:, :, :7] >= counts[:, :, -1:]).all(), "Paired wins")
    return v


def run(base, out):
    private_directory(out)
    main.validate(read(main.OUT))
    night = base/"夜间推进_20261223"
    obs, future, cal, flags = observations(base, night)
    windows, tables = experiment(obs, future, histories(night))
    v = dict(plan=PLAN, flags=flags, windows=windows, estimation_ready=False, sha256_lf=fingerprints(FILES))
    return finish(out, validate(v), dict(zip(TABLES, (cal, *tables))))


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--base", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--publish", action="store_true")
    args = cli.parse_args()
    report = run(args.base, args.out)
    if args.publish:
        write_json(OUT, report)
