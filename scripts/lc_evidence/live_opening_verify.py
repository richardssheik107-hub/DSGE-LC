"""#397. Independent read-only inventory, account and contract checks.

The initial survey reference changes only free goods. The boundary is always
evaluated at the original center. Reopen both collateral signs under every
saved parent and retain failures.
"""
from itertools import product
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from . import live_opening as src, live_quota_verify as risk
from .record import digest, fingerprints, read, require

stock = risk.stock
peak = stock.peak
FILES = list(dict.fromkeys([*src.FILES, *risk.FILES, Path(__file__).resolve()]))
T = src.T
CLEAR = {"settlement", "clearing", "bond_clear", "transfer", "inherited", "leaf_holdings"}
STATE = {"transition", "initial", "pair", "stock_link"}


def threshold(key):
    if key in CLEAR:
        return T["settlement"]
    if key in STATE:
        return 1.e-11
    return T["scaled" if key == "scaled" or key.endswith("_scaled") else "raw"]


def combine(target, values, lower=False):
    for key, value in values.items():
        require(np.isfinite(value), "Nonfinite "+key)
        target[key] = (min if lower else max)(target.get(key, float(value)), float(value))


def opening(t):
    """Return a fresh initial vector. Neither the protected volume nor its funding moves."""
    m = t.m
    center = m.center.copy()
    center[14:16] = t.h[:2]
    require(np.array_equal(center, t.center) and peak(t.h.sum()) <= T["settlement"],
            "Original steady-state target and positions")
    protected = m.e*center[19]/m.p.inventory_survival
    require(abs(protected-t.protected) < 1.e-13 and
            abs((center[18]+protected)/m.c0.q-t.anchor) < 1.e-13, "Original cover")
    center[18] = t.opening*m.c0.q-protected
    require(np.isfinite(center).all() and center[18] > 0., "Initial free goods")
    return center


def rush_right(index, rate, step):
    """Right derivative of half of squared positive part as free goods increase.

    Use a forward three-point stencil for each component with a local step.
    At and below the kink the right increment stays zero. Product differences
    avoid subtracting almost equal squared expenditures.
    """
    require(rate > 0. and step > 0., "Positive reduction per unit and step")
    r = np.maximum(index, 0.)
    h = np.where(r > 0., np.minimum(step, .2*r/rate), step)
    require(np.all(h > 0.), "Representable increment")

    def increment(bump):
        change = -np.minimum(bump*rate, r)
        return change*(r+.5*change)

    return (4*increment(h)-increment(2*h))/(2*h)


def urgency(m, x, z):
    delivered = (1-m.late)*z["c"]+m.late*x[:, 5]
    own = z["q"]-m.e*delivered/m.p.inventory_survival-z["inv"]
    return m.share*own-(1.-m.share)*m.p.inventory_survival*x[:, 18]


def carry(t, x, z, y, f, wedge, sdf):
    """Discount marginal sale receipts and rush savings on each of 16 signs."""
    m, p, n = t.m, t.m.p, len(x)
    a, d = p.inventory_survival, m.share
    k = m.factor*m.c0.spot/m.c0.q
    i, before = z["inv"], x[:, 18]
    spot = f["spot"].reshape(n, 16)
    after = f["inv"].reshape(n, 16)
    now = urgency(m, x, z)
    nxt = urgency(m, y, f).reshape(n, 16)
    discount = (p.beta/16)*(z["consumption"][:, 1, None] /
                            f["consumption"][:, 1].reshape(n, 16))**p.gamma[1]

    def pv(quantity):
        return (discount*quantity).sum(1)

    local = z["spot"]+p.storage_linear+p.storage_quadratic*i+k*(i-before)
    future = k*(after-i[:, None])
    delta = (local-d*m.u*np.maximum(now, 0.) -
             pv(a*spot+future+a*(1-d)*m.u*np.maximum(nxt, 0.)))
    # Forward cost increments, with continuation prices and other controls held fixed.
    h = m.qref*1.e-4
    slope = a*(1-d)
    def shift(bump):
        here = (z["spot"]+p.storage_linear+p.storage_quadratic*(i+.5*bump)+
                k*(i-before+.5*bump))
        return bump*(here+pv(k*(i[:, None]-after+.5*bump)-a*spot))
    numerical = ((4*shift(h)-shift(2*h))/(2*h) +
                 m.u*(rush_right(now, d, h)+pv(rush_right(nxt, slope, h))))
    # A binding limit can produce a nonzero pricing wedge. It enters this
    # algebraic substitution only, never the cash accounts or the holdings.
    substitution = (local-d*z["U"]-a*(z["bond_price"]*z["forward"]+wedge[:, 0]) -
                    ((future+slope*f["U"].reshape(n, 16))*sdf[:, :, 0]).sum(1))
    return delta, dict(stock=stock.validity(i, delta), right_derivative=peak(numerical-delta),
                       e24_wedge=peak(substitution-delta), kernel=peak(discount-sdf[:, :, 0]))


def controls(t, x, v):
    m = t.m
    j = m.npositive
    h = np.column_stack((v[:, j:j+2], -v[:, j:j+2].sum(1)))
    z = t.allocation(x, v)
    ledger = risk.book.detail(t, x, z)
    margins = dict(ledger["margins"])
    signed, i = margins.pop("urgency"), margins.pop("inv")
    strict = np.minimum.reduce(list(margins.values()))
    # Floor has no finite position interval. Keep every account in cash().
    context = t if t.mode == "near" else SimpleNamespace(m=m, extra=False, volume=np.inf)
    errors, margin, wealth, pay = risk.cash(context, x, z)
    if t.mode == "near":
        errors["volume"] = peak(np.maximum(abs(h)-t.volume, 0.))
    else:
        del errors["old_limit"]
    r = z["hurry"]
    due = (1.-m.late)*z["c"]+m.late*x[:, 5]
    early = m.e*due/m.p.inventory_survival
    errors.update(ledger=peak(ledger["acc"]), position_columns=peak(z["h"]-h),
                  capacity=peak(np.minimum(z["space"], z["mult"]), z["space"]*z["mult"],
                                z["mult"]-v[:, -6:]*m.c0.spot),
                  gross=peak(i+m.qref-m.positive_anchor[17]*np.exp(v[:, 17])),
                  protected=peak(z["physical"]-i-early, z["client"]+z["earmarked"]-early),
                  urgency=peak(signed-urgency(m, x, z)),
                  rush=peak(r-np.maximum(signed, 0.), np.minimum(r, r-signed),
                            r*(r-signed), z["U"]-m.u*r),
                  no_charge=peak(np.where(signed <= 0., r, 0.),
                                 np.where(signed <= 0., z["U"], 0.)))
    low = dict(collateral=float(margin.min()), wealth=float(wealth.min()), strict=float(strict.min()))
    return z, errors, low, pay, margin, signed


def leaf(t, x, v, z):
    """Terminal linear targets use excess payoffs once, relative to the common anchor."""
    m = t.m
    transfer = (x[:, 14:16]-t.h[:2])*(z["spot"]-x[:, 16])[:, None]
    target = ((x-t.center)/m.scale) @ t.policy.T
    target += (transfer/m.scale[12:14]) @ t.policy[:, 12:14].T
    trial = v[:, :m.npositive].copy()
    trial[:, 19:22] = target[:, 19:22]
    unbounded = m.recover(x, m.positive_anchor*np.exp(trial), z["h"])
    residual = v[:, :m.npositive]-target
    if t.closure == "shared":
        residual[:, 8:11] -= residual[:, 7:8]
    for j, label in enumerate(("sc", "mica", "salt"), 19):
        name = "entry_"+label
        residual[:, j] = (z[name]-unbounded[name])/m.marginal_scale
    gap = residual[:, 17].copy()
    residual[:, 17] = np.minimum(gap, z["inv"]/m.qref)
    keep = np.setdiff1d(np.arange(m.npositive), [3, 4, 7])
    edge, desired = stock.projected(target[:, 17], m.positive_anchor[17], m.qref)
    return dict(leaf_inventory=stock.validity(z["inv"], gap),
                leaf_target=peak(z["inv"]-desired, v[:, 17]-np.maximum(target[:, 17], edge)),
                leaf_holdings=peak(z["h"]-t.h), leaf_fixed=peak(residual[:, keep]),
                leaf_raw=peak(t.residual(x, v, scaled=False)),
                leaf_scaled=peak(t.residual(x, v, scaled=True)))


def parent(t, x, z, states, choices, terminal):
    m, n = t.m, len(x)
    y = stock.old.transition(m, x, z, False)
    kept = states.reshape(n, 8, t.ns)
    future = y.reshape(-1, m.ns)
    policy = np.repeat(choices, 2, axis=0)
    f, errors, low, pay, margin, _ = controls(t, future, policy)
    delivered = f["spot"].reshape(n, 16)-z["forward"][:, None]
    errors.update(transfer=peak(pay.reshape(n, 16, 3)-z["h"][:, None, :]*delivered[:, :, None]),
                  inherited=peak(kept[:, :, 14:16]-z["h"][:, None, :2],
                                 kept[:, :, 16]-z["forward"][:, None]),
                  stock_link=peak(kept[:, :, 18]-z["inv"][:, None]),
                  transition=peak(y-m.successors(x, z), y[:, 1::2]-kept),
                  pair=peak(*(a[::2]-a[1::2] for k, a in f.items() if k != "collateral"),
                            np.maximum(0., margin[1::2]-margin[::2])))
    if terminal:
        combine(errors, leaf(t, future, policy, f))
    values, wedge, discount = risk.pricing(m.p, z, f)
    compressed = {k: v[1::2] for k, v in f.items()}
    errors["bond_foc"] = peak(discount.sum(1)-z["bond_price"][:, None])
    errors["valuation"] = peak(values-risk.src.values(m, z, compressed), values-risk.src.values(m, z, f))
    if t.mode == "near":
        prices, position = risk.intervals(z["h"], values, z["forward"], t.volume, t.unit)
        combine(errors, position)
    else:
        errors["free_futures"] = peak(wedge, values-z["forward"][:, None])
    delta, checks = carry(t, x, z, future, f, wedge, discount)
    combine(errors, checks)
    full = {k: a.reshape(n, 16, *a.shape[1:]) for k, a in f.items()}
    compact = {k: a[:, 1::2] for k, a in full.items()}
    normalized, raw = stock.kkt(z["inv"], delta, m.qref, m.pref)
    for scaled, label in ((False, "raw"), (True, "scaled")):
        eq = m.conditions(x, z, full, scaled, m.prob).reshape(n, m.nu)
        eq8 = m.conditions(x, z, compact, scaled, t.prob).reshape(n, m.nu)
        errors["twins_"+label] = peak(eq-eq8)
        errors["stock_derivative_"+label] = peak(eq[:, 19]-delta/(m.pref if scaled else 1.))
        eq[:, 19] = normalized if scaled else raw
        if t.mode == "near":
            eq[:, 10:13] = prices/np.array([m.c0.spot, m.c0.q, m.c0.q]) if scaled else prices
        submitted = t.equations(x, z, compressed, scaled)
        errors["fold_"+label] = peak(submitted[:, :m.nu]-eq)
        errors[label] = peak(eq, submitted)
    return errors, low


def check_order(records, marks):
    """Check a completed or partial sequence, including rejected and retried steps."""
    order = src.P["cases"]
    require(list(marks) == list(sorted(marks, key=marks.get)) == order, "Opening target order")
    if not records:
        return 0
    i, low = 0, records[0]["reference"]
    for row in records:
        require(i < len(order), "Unexpected attempt after the final target")
        target = marks[order[i]]
        require(low < row["opening"] <= target, "Skipped or repeated opening target")
        hit = row["opening"] == target
        require(row["tag"] == (order[i] if hit else "intermediate"), "Opening label")
        if row["passed"]:
            low = row["opening"]
            i += int(hit)
    return i


def verify(t, directory):
    """Read a tree from disk and check all one-step branches without re-solving."""
    directory = Path(directory)
    info, file = read(directory/"audit.json"), directory/"solution.npz"
    d, m = info["depth"], t.m
    require(t.id == 6 and not t.extra and t.mode in src.P["modes"] and
            t.closure in src.P["terms"] and d in src.P["horizons"] and t.lam == 1. and
            info["source"] == t.artifact and info["origin"] == t.origin and
            info["reference"] == t.anchor and info["opening"] == t.opening and
            info["mode"] == t.mode and info["term"] == t.closure and
            info["sha256_lf"] == fingerprints(src.FILES) and digest(file) == info["artifact"],
            "Opening tree, source, anchor or policy mismatch")
    require(m.factor == 4. and m.link == 0. and min(m.pref, m.qref) > 0. and
            peak(m.kI-m.factor*m.c0.spot/m.c0.q) < 1.e-13 and
            m.p.shock_persistence[3] >= 0. and m.p.shock_scales[3] > 0. and
            np.array_equal(m.p.shock_scales, np.asarray(m.primitive)*[.25, 1., 1., 1.]) and
            np.array_equal(m.eps, np.array(list(product((-1., 1.), repeat=4)))) and
            np.array_equal(m.prob, np.full(16, .0625)) and np.array_equal(t.prob, np.full(8, .125)) and
            peak(t.policy[:, [3, 14, 15]]) <= 1.e-10, "Original shock and collateral kernel")
    with np.load(file, allow_pickle=False) as data:
        x, v = ([data[f"{k}{j}"] for j in range(d+1)] for k in ("x", "v"))
    maxima = dict(initial=peak(x[0]-opening(t)))
    minima, counts = {}, []
    for j in range(d+1):
        require(x[j].shape == (8**j, t.ns) and v[j].shape == (8**j, t.nu), "Stored tree dimensions")
        width = 96 if j < d else 1024
        zero, inactive, binding = 0, 0, np.zeros(3, dtype=int)
        for start in range(0, len(x[j]), width):
            end = min(start+width, len(x[j]))
            state, choice = x[j][start:end], v[j][start:end]
            z, errors, low, _, _, signed = controls(t, state, choice)
            if t.mode == "near":
                binding += (abs(z["h"]) >= t.volume-1.e-9).sum(0)
            zero += int((abs(z["inv"]) <= T["raw"]).sum())
            inactive += int((signed <= 0.).sum())
            if j == d:
                combine(errors, leaf(t, state, choice, z))
            else:
                sl = slice(8*start, 8*end)
                more, later = parent(t, state, z, x[j+1][sl], v[j+1][sl], j+1 == d)
                combine(errors, more)
                combine(low, later, True)
            combine(maxima, errors)
            combine(minima, low, True)
        row = info["levels"][j]
        require((len(x[j]), zero, inactive) == (row["n"], row["zero"], row["no_expedite"]),
                "Inventory or expedited shipments counts")
        if t.mode == "near":
            require(binding.tolist() == info["limits"][j]["active"], "Position counts")
        counts.append(dict(n=len(x[j]), zero=zero, no_expedite=inactive,
                           binding=binding.tolist() if t.mode == "near" else None))
    branches = 16*sum(len(u) for u in x[:-1])
    require(branches == info["expanded"], "Full conditional branch count")
    passed = all(value <= threshold(k) for k, value in maxima.items()) and min(minima.values()) > 0.
    return dict(verified=bool(info["passed"] and passed), branches=branches, maxima=maxima,
                minima=minima, levels=counts, mode=t.mode, term=t.closure, tag=info["tag"],
                depth=d, artifact=info["artifact"])
