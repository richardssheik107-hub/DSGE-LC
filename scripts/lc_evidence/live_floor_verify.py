"""Section 375. Offline checks on every saved parent and its full one-step support.

Column 19 (zero-based) is the producer's E24 inventory condition from E19,
with the emergency term and the target adjustment in section 76. At a leaf
the coefficient on the inventory control is a log-target gap, not a rent.
"""
from itertools import product
from pathlib import Path

import numpy as np

from . import live_floor as src, live_tree_verify as old
from .record import ROOT, digest, fingerprints, read, require

FILES = list(dict.fromkeys([*src.FILES, *old.FILES, ROOT/'docs/06_equation_chain.md',
                            ROOT/'docs/76_lc_stock_adjustment.md', Path(__file__).resolve()]))
TOL = src.T['raw']


def peak(*values):
    result = [float(np.max(np.abs(v))) for v in values]
    require(np.isfinite(result).all(), 'Nonfinite verification')
    return max(result)


def projected(target, anchor, qref):
    """Unconstrained log gross control and its constrained quantity, never a policy edit."""
    boundary = np.log(qref/anchor)
    return boundary, qref*np.expm1(np.maximum(target-boundary, 0.))


def kkt(stock, price, qref, pref):
    """Separate physical and monetary residuals after choosing the normalized branch."""
    q = stock/qref
    g = price/pref
    return np.minimum(q, g), np.where(q < g, stock, price)


def validity(stock, price):
    return peak(np.minimum(stock, 0.), np.minimum(price, 0.),
                np.minimum(stock, price), stock*price)


def carry(m, x, z, future_x, f):
    """E19 price-taking costs. Hold dated invoice prices and other decisions fixed."""
    p = m.p
    a, d = p.inventory_survival, m.share
    k = m.factor*m.c0.spot/m.c0.q
    n = len(x)
    I = z['inv']
    before = x[:, 18]
    def view(v):
        return v.reshape(n, 16)
    def base(state, goods):
        due = (1-m.late)*goods['c']+m.late*state[:, 5]
        return goods['q']-m.e*due/a
    unpledged = base(x, z)
    later = view(base(future_x, f))
    after = view(f['inv'])
    spot = view(f['spot'])
    weight = m.prob*p.beta*np.exp(p.gamma[1]*(np.log(z['consumption'][:, 1, None])-
                                             np.log(view(f['consumption'][:, 1]))))
    def pv(a):
        return (weight*a).sum(1)
    def rush(i):
        return (np.maximum(d*(unpledged-i)-(1-d)*a*before, 0.),
                np.maximum(d*(later-after)-(1-d)*a*i[:, None], 0.))
    now, nxt = rush(I)
    receipts = p.storage_linear+p.storage_quadratic*I+z['spot']-d*m.u*now
    next_cost = k*(after-I[:, None])
    delta = receipts+k*(I-before)-pv(a*(spot+(1-d)*m.u*nxt)+next_cost)
    # Substitute the interior I-party bond and futures equations separately.
    finance = pv(spot-z['forward'][:, None])
    bond = pv(1.)-z['bond_price']
    price = (receipts+k*(I-before)-a*z['bond_price']*z['forward']-
             pv(a*(1-d)*m.u*nxt+next_cost))

    # At zero, only a right derivative is admissible. Isolate inventory-dependent
    # expenditure and lost sales. A smaller step stays on the same rush branch.
    step = min(m.qref*1.e-4, .1*float(now.min()), .1*float(nxt.min()))
    require(step > 0., 'Not in the strict emergency-production regime')
    def cost(i):
        r, rn = rush(i)
        here = ((z['spot']+p.storage_linear)*i+.5*(p.storage_quadratic*i**2+
                m.u*r*r+k*(i-before)**2))
        return here+pv(.5*(k*(after-i[:, None])**2+m.u*rn**2)-a*i[:, None]*spot)
    numerical = (4*(cost(I+step)-cost(I))-(cost(I+2*step)-cost(I)))/(2*step)
    zeros = abs(after) <= TOL
    # Only the future adjustment term for zero-inventory children. This is
    # a contribution to a necessary condition, not a policy counterfactual.
    term = -pv(next_cost*zeros)/z['spot']
    return delta, zeros, term, dict(rush=peak(now*m.u-z['U'], nxt*m.u-view(f['U'])),
                                   e19_derivative=peak(numerical-delta),
                                   quoted_gap=peak(price-delta), bond=peak(bond),
                                   futures=peak(finance))


def boundary(t, x, v, z):
    """Recover the inventory target using the position payoff correction only once."""
    m = t.m
    base = ((x-t.center)/m.scale) @ t.policy[17]
    transfer = (x[:, 14:16]-t.h[:2])*(z['spot']-x[:, 16])[:, None]
    target = base+(transfer/m.scale[12:14]) @ t.policy[17, 12:14]
    edge, desired = projected(target, m.positive_anchor[17], m.qref)
    gap = v[:, 17]-target
    row = 3+list(t.fixed).index(17)
    actual = t.residual(x, v)
    checks = dict(leaf_target=peak(desired-z['inv'], v[:, 17]-np.maximum(edge, target)),
                  leaf_min=peak(actual[:, row]-np.minimum(gap, z['inv']/m.qref)),
                  leaf_full=peak(actual))
    return gap, checks


def check_parent(t, x, z, states, control, child_is_leaf):
    m = t.m
    n = len(x)
    y = old.transition(m, x, z, t.extra)
    checks = dict(transition=peak(y-m.successors(x, z), y[:, 1::2]-states.reshape(n, 8, -1)))
    # Evaluate both collateral signs from primitive shocks, reusing only the
    # stored decisions. Comparing to the high representative tests this reuse.
    future_x = y.reshape(-1, m.ns)
    both = np.repeat(control, 2, axis=0)
    f = t.allocation(future_x, both)
    other = {k: v[1::2] for k, v in f.items()}
    checks['twin_choices'] = peak(*(a[::2]-a[1::2] for k, a in f.items() if k != 'collateral'))
    claim = m.p.collateral_bar*np.exp(future_x[:, 3])
    margin = f['bond_price']*f['next_bonds'][:, 3]-claim*f['spot']*abs(f['h'][:, 2])
    checks['collateral'] = peak(claim-f['collateral'], np.maximum(margin[1::2]-margin[::2], 0.))
    checks['stock_link'] = peak(future_x[:, 18]-np.repeat(z['inv'], 16))
    delta, zeros, term, cost = carry(m, x, z, future_x, f)
    checks.update(cost)
    full = {k: a.reshape(n, 16, *a.shape[1:]) for k, a in f.items()}
    compact = {k: a[:, 1::2] for k, a in full.items()}
    normalized, raw = kkt(z['inv'], delta, m.qref, m.pref)
    # Compare all unmodified dynamic equations before the inventory projection,
    # then verify the solver's two branch choices in their respective units.
    for flag, mode, gap in ((False, 'raw', raw), (True, 'scaled', normalized)):
        whole = m.conditions(x, z, full, flag, m.prob).reshape(n, m.nu)
        eight = m.conditions(x, z, compact, flag, t.prob).reshape(n, m.nu)
        submitted = t.equations(x, z, other, flag)
        checks['fold_'+mode] = peak(whole-eight)
        checks['e24_'+mode] = peak(whole[:, 19]-delta/(m.pref if flag else 1.))
        whole[:, 19] = gap
        checks['branch_'+mode] = peak(submitted[:, :m.nu]-whole)
        checks['dynamic_'+mode] = peak(submitted)
    if child_is_leaf:
        _, twin = boundary(t, future_x, both, f)
        checks.update({'twin_'+k: v for k, v in twin.items()})
    return delta, zeros, term, checks, float(margin.min())


def verify(t, folder):
    """Return JSON-ready aggregates for a target-kernel horizon. No write operations."""
    folder = Path(folder)
    info = read(folder/'audit.json')
    depth = info['depth']
    file = folder/'solution.npz'
    require(t.lam == info['lam'] == 1. and info['case'] == t.id and info['policy'] == t.artifact
            and info['closure'] == t.closure and info['sha256_lf'] == fingerprints(src.FILES)
            and digest(file) == info['artifact'], 'Wrong tree, policy, code or kernel')
    m = t.m
    require(m.interior and m.link == 0. and m.factor == 4. and
            abs(m.kI-m.factor*m.c0.spot/m.c0.q) < 1.e-13 and min(m.pref, m.qref) > 0.
            and np.array_equal(m.eps, np.array(list(product((-1., 1.), repeat=4))))
            and np.array_equal(m.prob, np.full(16, 1./16)) and
            np.array_equal(t.prob, np.full(8, 1./8)) and m.p.shock_persistence[3] >= 0.
            and m.p.shock_scales[3] > 0. and peak(t.policy[:, 3]) < 1.e-10,
            'Inventory scales, covariance pairing or operating regime')
    with np.load(file, allow_pickle=False) as data:
        states, controls = ([data[f'{k}{j}'] for j in range(depth+1)] for k in ('x', 'v'))
    require(np.array_equal(states[0], t.center[None]), 'Start at the designated center')
    checks = {}
    levels = []
    minimum = np.inf
    for j, (x, v) in enumerate(zip(states, controls, strict=True)):
        terminal = j == depth
        require(x.shape == (8**j, t.ns) and v.shape == (8**j, t.nu), 'Wrong stored size')
        total = zero = positive = touching = mismatch = 0
        terms = []
        counts = []
        high, low = -np.inf, np.inf
        step = 1024 if terminal else 96
        for start in range(0, len(x), step):
            end = min(start+step, len(x))
            a, b = x[start:end], v[start:end]
            z = t.allocation(a, b)
            I = z['inv']
            if terminal:
                gap, local = boundary(t, a, b, z)
            else:
                sl = slice(start*8, end*8)
                gap, zeros, term, local, margin = check_parent(
                    t, a, z, states[j+1][sl], controls[j+1][sl], j+1 == depth)
                minimum = min(minimum, margin)
                nr = zeros.sum(1)
                terms.extend(term[nr > 0].tolist())
                counts.extend(nr[nr > 0].tolist())
            local['gross_control'] = peak(I-(m.positive_anchor[17]*np.exp(b[:, 17])-m.qref))
            local['leaf_violation' if terminal else 'stock_violation'] = validity(I, gap)
            local['protected'] = peak(z['physical']-I-z['client']-z['earmarked'])
            for name, val in local.items():
                checks[name] = max(checks.get(name, 0.), val)
            hit = abs(I) <= TOL
            total += len(I)
            zero += int(hit.sum())
            positive += int((gap > TOL).sum())
            touching += int((hit & (gap > TOL)).sum())
            mismatch += int((hit & (z['physical'] <= TOL)).sum())
            high = max(high, float(gap.max()))
            low = min(low, float(gap.min()))
        require((total, zero, positive) == tuple(info['levels'][j][k] for k in
                ('count', 'zero', 'positive_dual')), 'Counts disagree with stored diagnostics')
        row = dict(level=j, nodes=total, zero=zero, positive_gap=positive, both=touching,
                   zero_physical=mismatch, gap_min=low, gap_max=high,
                   gap_unit='terminal_log' if terminal else 'producer_price')
        if not terminal:
            row.update(parents_of_zeros=len(terms), zero_children_16=sum(counts),
                       max_zero_probability=max(counts, default=0)/16,
                       adjustment_over_spot_max=max(terms, default=0.))
        levels.append(row)
    require(all(a['zero_children_16'] == 2*b['zero'] for a, b in zip(levels, levels[1:])),
            'Inconsistent zero transitions between parent and child')
    return dict(case=t.id, closure=t.closure, depth=depth, artifact=info['artifact'],
                verified=bool(info['passed'] and minimum > 0. and max(checks.values()) <= TOL),
                levels=levels, full_branches=16*sum(a['nodes'] for a in levels[:-1]),
                interior_zeros=sum(a['zero'] for a in levels[:-1]), leaf_zeros=levels[-1]['zero'],
                min_child_collateral=minimum, checks=checks)
