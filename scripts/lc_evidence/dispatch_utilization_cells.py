"""#711. Original D activity and signed continuation inputs on the #709 support."""
from pathlib import Path

import numpy as np

from . import dispatch_headroom_rate as rates, dispatch_native_cells as native, dispatch_screen as screen
from .record import ROOT, read, require


REG = ROOT/'references/lc_evidence_dispatch_utilization_20261228.json'
FILES = list(dict.fromkeys([*native.FILES, *rates.FILES, *screen.FILES, REG, Path(__file__).resolve()]))
ROUTES = native.supply.ROUTES
FIELDS = ('q', 'target', 'toll', 'a', 'prev_a', 'K', 'own_share', 'ded', 'weight', 'slope',
          'toll_slope', 'u', 'lambda_own', 'lambda_toll', 'scale', 'eta', 'chi', 'future0',
          'future1', 'entry', 'P', 'prev_q', 'r0', 'mu', 'b', 'batch_ok', 'tail_ok')
TOL = read(REG)['tol']
same = native.supply._check


def _lines(z, field):
    return np.column_stack([z[field+'_'+k] for k in ROUTES])


def _capacity(p, x):
    return (x[:, 6]+x[:, 9:11]@p.ramp_weights)[:, None]


def _support(data, goal, m, a, K):
    """Reproduce the active, fixed-toll #709 test at zero log half-width."""
    t = data['toll']
    slots = data['own']+data['room']
    spare = m.usable*(K-a)*m.other
    # The protected mineral amount is the smallest closing stock from now
    # through every terminal descendant. Salt has no such carried input.
    ore = np.column_stack((data['own'][:, :2]+data['floor'], goal[:, 2]))
    lo, hi = np.maximum(t, goal), np.minimum(goal, t+ore)
    base = t+slots
    batch = data['batch']
    tail = np.maximum(batch, data['q'].sum(1)-data['free_floor'])
    def feasible(floor):
        return np.array([rates.rate(lo[i], hi[i], base[i], spare[i], B) is not None
                         for i, B in enumerate(floor)], dtype=int)[:, None]
    first, last = feasible(batch), feasible(tail)
    require(np.all(last <= first), 'Frozen later deliveries cannot expand support')
    return first, last


def _future(t, x, z, child, controls, a, entry):
    m, p, n = t.m, t.m.p, len(x)
    full = screen.timed.transition(t, x, z)
    same(full, m.successors(x, z), 'Full signed activity transition')
    same(full[:, 1::2].reshape(-1, 27), child, 'D continuation state or ordering')
    states = full.reshape(-1, 27)
    f = t.allocation(states, np.repeat(controls, 2, axis=0))
    compact = t.allocation(child, controls)
    c = z['consumption'][:, 1, None]
    later = f['consumption'][:, 1].reshape(n, 16)
    reduced = compact['consumption'][:, 1].reshape(n, 8)
    require(min(c.min(), later.min(), reduced.min()) > 0., 'Positive producer consumption')
    weight = p.beta*(c/later)**p.gamma[1]
    weight8 = p.beta*(reduced/c)**(-p.gamma[1])
    same(weight, np.repeat(weight8, 2, axis=1), 'Signed and compact producer SDF')
    K = _capacity(p, states)
    activity = _lines(f, 'a')
    require(np.all((activity > 0.) & (activity < K)), 'Positive successor activity below capacity')
    same(states[:, 20:23], np.repeat(a, 16, axis=0), 'Inherited signed activity')
    same(activity, np.repeat(_lines(compact, 'a'), 2, axis=0), 'Paired activity controls')
    change = m.chi*(activity-states[:, 20:23])/K
    same(change, _lines(f, 'change'), 'Next activity adjustment price')
    discounted = weight[:, :, None]/K.reshape(n, 16, 1)
    future0 = discounted.mean(1)
    future1 = (discounted*activity.reshape(n, 16, 3)).mean(1)
    raw = entry-(weight[:, :, None]*change.reshape(n, 16, 3)).mean(1)
    same(raw, entry-m.chi*(future1-a*future0), 'Activity moments')
    shaped = {k: v.reshape(n, 16, *v.shape[1:]) for k, v in f.items()}
    for scaled in (False, True):
        direct = m.conditions(x, z, shaped, scaled, m.prob).reshape(n, m.nu)[:, 21:24]
        stored = t.equations(x, z, compact, scaled)[:, 21:24]
        expected = raw/(m.marginal_scale if scaled else 1.)
        same(direct, expected, 'Signed original activity rows')
        same(stored, expected, 'Compact original activity rows')
        require(screen.peak(direct, stored, expected) <= TOL, 'Original activation Euler tolerance')
    return future0, future1


def cells(t, X, V, j, g):
    """Return one (8**j, 3) matrix per field, preserving unsupported rows.

    q and target are own volumes. The observed growth is applied to previous
    *total* output on each route before subtracting today's fixed toll lot.
    prev_q is previous aggregate production, repeated on all three routes.
    The two support indicators are repeated across columns. The original
    signed multipliers, including small numerical negatives, are retained.
    """
    require(t.mode == 'near' and t.ix == 1 and not t.extra and TOL == 1.e-8,
            'Original i1_near tree')
    growth = native.supply._real(np.asarray(g), (3,), 'three log growth rates')
    data = native.extract(t, X, V, j)
    m, p, x, n = t.m, t.m.p, X[j], 8**j
    z = t.allocation(x, V[j])
    prior = t.allocation(X[j-1], V[j-1])
    a, prev_a, K = _lines(z, 'a'), x[:, 20:23], _capacity(p, x)
    same(prev_a, np.repeat(_lines(prior, 'a'), 8, axis=0), 'Activity at opening')
    same(K[:, 0], z['capacity'], 'Original installed capacity')
    require(np.all((a > 0.) & (a < K)) and np.all(prev_a > 0.), 'Interior active capacity')
    q, toll = data['own'], data['toll']
    own, ded = m.other, m.ded*m.mix
    same(own+ded, m.shares, 'Own and dedicated shares')
    lam, psi = z['mult'][:, :3], z['mult'][:, 3:]
    same(z['mult'], V[j][:, 26:32]*m.c0.spot, 'Signed capacity multipliers')
    require(screen.stock.validity(z['space'], z['mult']) <= TOL, 'Original cell feasibility')
    r0 = m.c0.q/m.A
    mu = p.alpha_q*r0**m.b
    curve = mu*m.b/r0
    # The common material charge is linear in volume. It cancels from
    # the capacity derivative at fixed tonnage, unlike the two slot rents.
    def marginal(rate, slope, dual):
        return mu*r0/(1.+m.b)-mu*r0+.5*slope*(r0**2-rate**2)-m.usable*dual
    entry = _lines(z, 'entry')
    current = (own*marginal(q/(a*own), m.slopes, lam)
               +ded*marginal(toll/(a*ded), curve, psi))/m.shares
    current += m.cscale*(a/K)**(m.eta-1.)+m.chi*(a-prev_a)/K
    same(current, entry, 'Signed activity marginal cost')
    future0, future1 = _future(t, x, z, X[j+1], V[j+1], a, entry)
    with np.errstate(over='raise', invalid='raise'):
        goal = data['prev']*np.exp(growth)
    require((goal > 0.).all(), 'Positive target route totals')
    batch, tail = _support(data, goal, m, a, K)
    out = dict(q=q, target=goal-toll, toll=toll, a=a, prev_a=prev_a, K=K,
               own_share=own, ded=ded, weight=m.shares, slope=m.slopes, toll_slope=curve,
               u=m.usable, lambda_own=lam, lambda_toll=psi, scale=m.cscale, eta=m.eta,
               chi=m.chi, future0=future0, future1=future1, entry=entry, P=z['spot'][:, None],
               prev_q=x[:, 4, None], r0=r0, mu=mu, b=m.b, batch_ok=batch, tail_ok=tail)
    require(tuple(out) == FIELDS and all(np.isfinite(v).all() for v in out.values()),
            'Complete activity decomposition')
    return {k: np.broadcast_to(v, (n, 3)).copy() for k, v in out.items()}
