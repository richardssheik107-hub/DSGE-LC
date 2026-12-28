"""#692. Financial identities at the original leaf promoted by #670 to date five."""
from collections import Counter
from pathlib import Path

import numpy as np

from . import dispatch_terminal_guard as guard
from .record import ROOT, read, require


REG = ROOT/'references/lc_evidence_dispatch_edge_finance_20261228.json'
PLAN = read(REG)
FILES = list(dict.fromkeys([*guard.FILES, REG, Path(__file__).resolve()]))
OWNERS = 'WIDF'
FREE = (0, 1, 3)
BATCH = 96
TOL, F_LIMIT = PLAN['tol'], PLAN['f_threshold']
peak, combine = guard.peak, guard.combine


def _accounts(t, x, v, z, label, checks):
    """Check consumption controls, E33 by owner and clearing at the same address."""
    c = z['consumption']
    require(c.shape == (len(x), 4) and np.isfinite(c).all() and c.min() > 0.
            and z['bond_price'].min() > 0., 'Positive finite SDF inputs')
    ledger = guard.screen.accounts.detail(t, x, z)
    e = ledger['errors']
    # The independent invoice-based ledger includes the receiving expense
    # for D. It does not charge the producer a second time for paid pickups.
    cash, _, _, _ = guard.screen.risk.cash(t, x, dict(z, ac=z['ac']+z['dispatch_bill']))
    control = t.m.positive_anchor[7:11]*np.exp(v[:, 7:11])
    errors = {'budget_'+k: peak(e['E33.budget_'+k]) for k in OWNERS}
    errors.update(controls=peak(c-control), cash=cash['budget'],
                  clearing=peak(e['bonds_zero'], e['position_zero'], e['settlement_zero']),
                  resources=peak(e['E38.final_resources_redundant_audit']))
    combine(checks, {label+'_'+k: value for k, value in errors.items()})
    return ledger['margins']


def _block(t, x, v, y, w, checks):
    """Expand the original 16 signs. Report each stored date-five node once."""
    m, p, n = t.m, t.m.p, len(x)
    z = t.allocation(x, v)
    margins = _accounts(t, x, v, z, 'parent', checks)
    full = guard.screen.timed.transition(t, x, z)
    require(full.shape == (n, 16, 27), 'Original signed successor kernel')
    transition = peak(full[:, 1::2].reshape(-1, 27)-y, full-m.successors(x, z))
    require(transition <= guard.screen.ck.threshold('transition'), 'Signed child state handoff')
    children, controls = full.reshape(-1, 27), np.repeat(w, 2, axis=0)
    f = t.allocation(children, controls)
    _accounts(t, children, controls, f, 'child', checks)
    later = f['consumption'].reshape(n, 16, 4)
    c = z['consumption']
    discount = p.beta*(c[:, None, :]/later)**np.asarray(p.gamma)
    raw = z['bond_price'][:, None]-discount.mean(1)
    # Compare D before projection as well. Its actual row eight is a KKT
    # residual and must not participate in the W/I/F interior comparison.
    shaped = {k: a.reshape(n, 16, *a.shape[1:]) for k, a in f.items()}
    direct = m.conditions(x, z, shaped, False, m.prob).reshape(n, m.nu)
    compact = {k: a[1::2] for k, a in f.items()}
    native = t.equations(x, z, compact, False)
    scaled = t.equations(x, z, compact, True)
    expected = raw[:, FREE]
    actual = native[:, [6, 7, 9]]
    parity = peak(raw-direct[:, 6:10], expected-actual,
                  expected/p.beta-scaled[:, [6, 7, 9]], later[:, ::2]-later[:, 1::2])
    d_room = margins['debt_D']
    d_scaled, d_raw = guard.screen.stock.kkt(d_room, raw[:, 2], m.c0.output, p.beta)
    d_projected = peak(d_raw-native[:, 8], d_scaled-scaled[:, 8])
    require(max(parity, d_projected) <= TOL,
            'Independent bond rows must reproduce the submitted equations')
    # Equivalent child consumption is the power mean of order -gamma_F.
    # Scaling by the smallest level avoids raising tiny levels to a negative power.
    gamma = p.gamma[3]
    cf = later[:, :, 3]
    low = cf.min(1)
    ratio = c[:, 3]/low*((low[:, None]/cf)**gamma).mean(1)**(1./gamma)
    ratio_error = peak(p.beta*ratio**gamma-discount[:, :, 3].mean(1))
    require(ratio_error <= TOL and np.isfinite(ratio).all(), 'Financier equivalent consumption')
    # The old terminal treatment allowed only W's debt floor to bind here.
    room = margins['debt_W']
    target = guard.leaf.production.target(t, x, z['spot'])[:, 10]
    gap = v[:, 10]-target
    combine(checks, dict(transition=transition, bond_rows=parity, ratio=ratio_error,
                         d_projected=d_projected, d_complement=guard.screen.stock.validity(d_room, raw[:, 2]),
                         old_worker=guard.screen.stock.validity(room, gap),
                         old_cash=peak((x[:, 11]+z['w']*z['nw']-c[:, 0])/z['bond_price']
                                       -z['next_bonds'][:, 0])))
    strict = {k: a for k, a in margins.items() if k not in ('urgency', 'inv', 'debt_D')}
    return raw, ratio, strict, d_room


def _panel(t, x, v, y, w):
    counts = Counter()
    checks, strict_sources = {}, Counter()
    peaks = np.zeros(4)
    strict_min = {}
    f_peak = f_ratio = None
    for start in range(0, len(x), BATCH):
        end = min(start+BATCH, len(x))
        s, child = slice(start, end), slice(8*start, 8*end)
        raw, ratio, strict, d_room = _block(t, x[s], v[s], y[child], w[child], checks)
        peaks = np.maximum(peaks, abs(raw).max(axis=0))
        rf = raw[:, 3]
        idx = int(np.argmax(abs(rf)))
        if f_peak is None or abs(rf[idx]) > abs(f_peak):
            f_peak, f_ratio = float(rf[idx]), float(ratio[idx])
        room = strict['debt_W']
        bound, nonpos, over = abs(room) <= TOL, room <= 0., abs(rf) > F_LIMIT
        for name, mask in dict(old_bound=bound, w_nonpositive=nonpos, overlap=bound & nonpos,
                               d_bound=abs(d_room) <= TOL, d_nonpositive=d_room <= 0.,
                               d_below=d_room < -TOL,
                               f_over=over, f_positive=rf > F_LIMIT, f_negative=rf < -F_LIMIT,
                               f_bound=over & bound, f_nonpositive_w=over & nonpos).items():
            counts[name] += int(mask.sum())
        for name, a in strict.items():
            strict_min[name] = min(strict_min.get(name, np.inf), float(a.min()))
            if np.any(a <= 0.):
                strict_sources[name] += int((a <= 0.).sum())
    top = max(peaks[list(FREE)])
    require(len(x) > 0 and np.isfinite(peaks).all() and counts['f_over'] ==
            counts['f_positive']+counts['f_negative'], 'Complete finite finance census')
    return dict(nodes=len(x), peaks={k: float(peaks[i]) for i, k in enumerate(OWNERS)},
                leader=[OWNERS[i] for i in FREE if peaks[i] == top],
                f_peak_signed=f_peak, f_direction=int(np.sign(f_peak)), f_ratio=f_ratio,
                strict_sources=dict(strict_sources),
                strict_min_keys=sorted(k for k, a in strict_min.items() if a == min(strict_min.values())),
                checks={k: float(a) for k, a in checks.items()}, **counts)


def diagnose(t, x, v):
    """Check only the 5→6 edge of one authenticated #670 initial candidate.

    Absolute owner peaks include unprojected D for context. Only W, I and F
    compete for leader. F counts use a strict |gap| > .1. At ties the first
    absolute F maximum supplies its signed gap and consumption ratio. A
    former worker binding uses |face-floor| <= 1e-8 on the unchanged old
    leaf. Nonpositive strict margins use no tolerance. No equilibrium verdict.
    """
    guard._layout(x, v)
    m = t.m
    require(PLAN['id'] == 692 and TOL == 1.e-8 and F_LIMIT == .1 and
            t.mode == 'near' and not t.extra and t.closure == 'worker'
            and m.pickup_r == .09375 and m.flex_k == m.u and m.title_excluded == 0.
            and m.p.gamma[3] > 0. and m.p.beta > 0.
            and np.array_equal(t.prob, np.full(8, .125))
            and np.array_equal(m.prob, np.full(16, 1./16))
            and guard.screen.ck.threshold('raw') == TOL, 'Original BOTH finance kernel')
    with np.errstate(over='raise', invalid='raise', divide='raise', under='ignore'):
        return _panel(t, x[5], v[5], x[6], v[6])
