"""#385. Read-only 16-way re-expansion of timed demand and repriced portfolios."""
from itertools import product
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from . import live_timedtree as timed, live_floor_verify as stock, live_quota_verify as risk
from .record import digest, fingerprints, read, require

FILES = list(dict.fromkeys([*timed.FILES, *stock.FILES, *risk.FILES, Path(__file__).resolve()]))
TOL = timed.P["tolerance"]
peak = stock.peak
CLEAR = {"settlement", "clearing", "bond_clear", "transfer", "inherited", "leaf_holdings"}
STATE = {"transition", "queue", "shock", "initial", "pair", "stock_link"}


def signal(state, rho, weights, sigma, signs):
    """State 0 contains only the now share of current demand news in excess of 23."""
    now, later, end = weights
    require(now > 0 and min(weights) >= 0 and abs(sum(weights)-1.) < 1e-14 and sigma > 0,
            "Recoverable demand signal")
    news = (state[:, 0]-state[:, 23])/now
    pre = rho*state[:, 0]+later*news+state[:, 24]
    return pre[:, None]+now*sigma*signs[None, :], pre, end*news


def transition(t, x, z):
    m = t.m
    p = m.p
    weights = (m.now, m.later, m.end)
    d, known, queued = signal(x, p.shock_persistence[0], weights, m.primitive[0], m.eps[:, 0])
    # Rebuild the entire vector. The 0 innovation is already applied by signal.
    fixed = np.column_stack((
        known, *(p.shock_persistence[j]*x[:, j] for j in (1, 2, 3)),
        z["q"], z["c"], (1-p.depreciation)*(x[:, 6]+x[:, 10]), x[:, 8], z["j"],
        x[:, 7], (1-p.depreciation)*x[:, 9], z["next_bonds"][:, :3],
        z["h"][:, :2], z["forward"], z["planned"], z["inv"],
        (1-m.late)*z["c"]+m.late*x[:, 5], z["a_sc"], z["a_mica"], z["a_salt"],
        known, queued, x[:, 25:27]+z["raw_buy"]-z["raw_use"]))
    if t.extra:
        fixed = np.column_stack((fixed, z["down"]))
    require(fixed.shape == (len(x), m.ns), "Full state dimensions")
    y = np.repeat(fixed[:, None, :], 16, axis=1)
    y[:, :, 0] = d
    y[:, :, 1:4] += m.eps[None, :, 1:]*np.asarray(p.shock_scales[1:])
    return y


def center(t):
    m = t.m
    i, label, family = timed.alt.CASES[t.ix]
    weights = timed.alt.P["designs"][label]
    require(i == t.id and family == "energy" and label in ("front", "half") and
            list((m.now, m.later, m.end)) == weights and
            m.primitive[0]*m.now == m.p.shock_scales[0] and
            m.p.shock_persistence[3] >= 0 and m.p.shock_scales[3] > 0 and
            np.array_equal(m.eps, np.array(list(product((-1., 1.), repeat=4)))) and
            np.array_equal(m.prob, np.full(16, 1./16)) and np.array_equal(t.prob, np.full(8, .125)) and
            peak(t.policy[:, [3, 14, 15]]) <= 1e-10, "Timing, sign weights or paired collateral")
    x = m.center.copy()
    x[14:16] = t.h[:2]
    require(np.array_equal(x, t.center) and peak(t.h.sum()) <= TOL["clear"] and
            peak(x[[0, 23, 24]]) <= 1e-12 and t.lam == 1., "Repriced initial positions")
    return x


def add(target, values):
    for k, v in values.items():
        require(np.isfinite(v), "Nonfinite "+k)
        target[k] = max(float(v), target.get(k, 0.))


def tighten(target, values):
    for k, v in values.items():
        require(np.isfinite(v), "Nonfinite "+k)
        target[k] = min(float(v), target.get(k, np.inf))


def controls(t, x, v):
    # cash() checks old holdings against volume. Free mode has no finite box.
    context = (t if t.mode == "near" else
               SimpleNamespace(m=t.m, extra=t.extra, volume=np.inf, allocation=t.allocation))
    z, errors, margins, pay, room = risk.controls(context, x, v)
    if t.mode == "free":
        del errors["volume"], errors["old_limit"]
    errors["physical"] = peak(z["physical"]-z["inv"]-z["client"]-z["earmarked"])
    errors["gross"] = peak(z["inv"]+t.m.qref-t.m.positive_anchor[17]*np.exp(v[:, 17]))
    errors["capacity"] = peak(np.minimum(z["space"], z["mult"]), z["space"]*z["mult"])
    return z, errors, margins, pay, room


def leaf(t, x, v, z):
    gap, checks = stock.boundary(t, x, v, z)
    checks.update(leaf_holdings=peak(z["h"]-t.h), leaf_inventory=stock.validity(z["inv"], gap),
                  leaf_raw=peak(t.residual(x, v, scaled=False)))
    return checks


def parent(t, x, z, states, choices, terminal):
    m, n = t.m, len(x)
    y = transition(t, x, z)
    y8 = states.reshape(n, 8, -1)
    future_x = y.reshape(-1, m.ns)
    future_v = np.repeat(choices, 2, axis=0)
    f, errors, low, payoff, margin = controls(t, future_x, future_v)
    delivery = f["spot"].reshape(n, 16)-z["forward"][:, None]
    errors.update(
        transfer=peak(payoff.reshape(n, 16, 3)-z["h"][:, None, :]*delivery[:, :, None]),
        inherited=peak(y8[:, :, 14:16]-z["h"][:, None, :2], y8[:, :, 16]-z["forward"][:, None]),
        transition=peak(y-m.successors(x, z), y[:, 1::2]-y8),
        queue=peak(y[:, 1::2, [0, 23, 24]]-y8[:, :, [0, 23, 24]]),
        shock=peak((y8[:, :, 0]-y8[:, :, 23])/m.now-m.primitive[0]*m.eps[None, 1::2, 0]),
        stock_link=peak(y8[:, :, 18]-z["inv"][:, None]),
        pair=peak(*(a[::2]-a[1::2] for k, a in f.items() if k != "collateral"),
                  np.maximum(margin[1::2]-margin[::2], 0.)))
    if terminal:
        add(errors, leaf(t, future_x, future_v, f))
    values, wedge, discount = risk.pricing(m.p, z, f)
    compressed = {k: v[1::2] for k, v in f.items()}
    errors["bond_foc"] = peak(discount.sum(1)-z["bond_price"][:, None])
    errors["valuation"] = peak(values-risk.src.values(m, z, compressed), values-risk.src.values(m, z, f))
    if t.mode == "near":
        prices, pos = risk.intervals(z["h"], values, z["forward"], t.volume, t.unit)
        add(errors, pos)
    else:
        errors["free_futures"] = peak(wedge, values-z["forward"][:, None])
    delta, down, inventory = risk.carry(t, x, z, future_x, f, wedge, discount)
    add(errors, inventory)
    full = {k: v.reshape(n, 16, *v.shape[1:]) for k, v in f.items()}
    compact = {k: v[:, 1::2] for k, v in full.items()}
    normalized, raw = stock.kkt(z["inv"], delta, m.qref, m.pref)
    for scaled, label in ((False, "raw"), (True, "scaled")):
        eq = m.conditions(x, z, full, scaled, m.prob).reshape(n, m.nu)
        small = m.conditions(x, z, compact, scaled, t.prob).reshape(n, m.nu)
        errors["twins_"+label] = peak(eq-small)
        errors["stock_derivative_"+label] = peak(eq[:, 19]-delta/(m.pref if scaled else 1.))
        if t.mode == "near":
            eq[:, 10:13] = prices/np.array([m.c0.spot, m.c0.q, m.c0.q]) if scaled else prices
        eq[:, 19] = normalized if scaled else raw
        if t.extra:
            eq[:, -1] = down/m.c0.spot if scaled else down
        filed = t.equations(x, z, compressed, scaled)
        errors["fold_"+label] = peak(filed[:, :m.nu]-eq)
        errors[label] = peak(eq, filed)
    return errors, low


def threshold(k):
    if k in CLEAR:
        return TOL["clear"]
    if k in STATE:
        return 1e-11
    return TOL["normalized" if k == "scaled" else "raw"]


def verify(t, directory):
    """Recheck every saved parent and each full 16-way conditional kernel. No writes."""
    directory = Path(directory)
    info = read(directory/"audit.json")
    d = info["depth"]
    file = directory/"solution.npz"
    require(info["sha256_lf"] == fingerprints(timed.FILES) and info["ix"] == t.ix and
            info["source"] == t.artifact and info["mode"] == t.mode and t.mode in ("near", "free") and
            info["closure"] == t.closure and info["limit"] == getattr(t, "volume", None) and
            d in timed.P["horizons"] and digest(file) == info["artifact"], "Tree scope and provenance")
    with np.load(file, allow_pickle=False) as data:
        require(np.array_equal(data["h"], t.h) and np.array_equal(data["G"], t.policy),
                "Different holdings or boundary rule")
        x, v = ([data[f"{k}{j}"] for j in range(d+1)] for k in ("x", "v"))
    maxima = dict(initial=peak(x[0]-center(t)))
    minima, counts = {}, []
    for j in range(d+1):
        require(v[j].shape == (8**j, t.nu) and x[j].shape == (8**j, t.ns), "Level dimensions")
        width = 96 if j < d else 1024
        zero, binding = 0, np.zeros(3, dtype=int)
        for start in range(0, len(x[j]), width):
            end = min(start+width, len(x[j]))
            state, choice = x[j][start:end], v[j][start:end]
            z, errors, low, _, _ = controls(t, state, choice)
            if t.mode == "near":
                binding += (abs(z["h"]) >= t.volume-1e-9).sum(0)
            zero += int((abs(z["inv"]) <= TOL["raw"]).sum())
            if j == d:
                add(errors, leaf(t, state, choice, z))
            else:
                sl = slice(start*8, end*8)
                more, later = parent(t, state, z, x[j+1][sl], v[j+1][sl], j+1 == d)
                add(errors, more)
                tighten(low, later)
            add(maxima, errors)
            tighten(minima, low)
        require(zero == info["stock"][j]["zero"], "Stock counts")
        if t.mode == "near":
            require(binding.tolist() == info["limits"][j]["active"], "Position counts")
        counts.append(dict(n=len(x[j]), zero=zero, binding=binding.tolist() if t.mode == "near" else None))
    branches = 16*sum(len(u) for u in v[:-1])
    require(branches == info["expanded"], "Full conditional branch count")
    passed = all(v <= threshold(k) for k, v in maxima.items()) and min(minima.values()) > 0.
    return dict(verified=bool(info["passed"] and passed), branches=branches, maxima=maxima,
                minima=minima, levels=counts, ix=t.ix, mode=t.mode, closure=t.closure,
                depth=d, artifact=info["artifact"])
