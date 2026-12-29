"""#728. Conditional premium accounting on signed, previously accepted BOTH trees."""
from pathlib import Path

import numpy as np

from . import dispatch_settlement_rows as rows
from .record import ROOT, read, require


REG = ROOT/'references/lc_evidence_dispatch_financing_ledger_20261229.json'
FILES = list(dict.fromkeys([*rows.FILES, REG, Path(__file__).resolve()]))
TOL = read(REG)['tol']
FLAGS = ('ordered', 'tied', 'I_short', 'D_long', 'F_interior', 'F_zero',
         'eligible_breach', 'credit_binding')
FIELDS = ('premium', 'position', 'reinvestment', 'valuation', 'bond_price', 'bond_quantity',
          'margin_I', 'margin_D', 'h_I', 'h_D', 'h_F', 'B', 'exposure_excess',
          'collateral_slack', 'credit_slack', 'credit_multiplier', *FLAGS)


def _check(name, *errors):
    require(all(np.isfinite(e).all() and np.max(np.abs(e)) <= TOL for e in errors), name)


def _center(a):
    return a-a.mean(axis=1, keepdims=True)


def _secant(c, current, beta, gamma):
    """Minus the conditional CRRA discount slope from mean consumption to each state."""
    center = c.mean(1, keepdims=True)
    at_mean = beta*(current[:, None]/center)**gamma
    diff = c-center
    # Avoid subtracting two nearly equal marginal utilities.
    change = -at_mean*np.expm1(-gamma*np.log1p(diff/center))
    slope = np.broadcast_to(gamma*at_mean/center, c.shape).copy()
    np.divide(change, diff, out=slope, where=diff != 0.)
    require(np.isfinite(slope).all() and slope.min() > 0., 'Positive financial SDF secant')
    return slope


def _ledger(m, state, z, f, limits):
    n = len(state)
    real = rows.real
    cap = real(np.asarray(limits), (3,))
    require(cap.min() > 0., 'Positive I, D and F limits')
    p = m.p
    P, F, q = (real(z[k], (n,)) for k in ('spot', 'forward', 'bond_price'))
    h = real(z['h'], (n, 3))
    c, b = (real(z[k], (n, 4)) for k in ('consumption', 'next_bonds'))
    price = real(f['spot'], (16*n,)).reshape(n, 16)
    later = real(f['consumption'], (16*n, 4)).reshape(n, 16, 4)
    q1 = real(f['bond_price'], (16*n,)).reshape(n, 16)
    b2 = real(f['next_bonds'], (16*n, 4)).reshape(n, 16, 4)
    kappa = real(z['collateral'], (n,))
    require(min(P.min(), F.min(), q.min(), c.min(), price.min(), later.min(),
                q1.min(), kappa.min(), p.beta, p.gamma[3]) > 0., 'Positive pricing inputs')
    room = q*b[:, 3]-kappa*P*abs(h[:, 2])
    require(room.min() > 0., 'E21 strict financial collateral slack')
    G = q1*b2[:, :, 3]
    _check('E33 financial budget and bond clearing', b.sum(1), b2.sum(2),
           later[:, :, 3]+G-b[:, 3, None]-h[:, 2, None]*(price-F[:, None]))

    # All signs and all owners. The D multiplier belongs in the bond Euler,
    # never in the denominator of the D valuation.
    values, _, weights = rows.risk.screen.risk.pricing(p, z, f)
    mass = weights.sum(1)
    require(np.isfinite(weights).all() and weights.min() > 0., 'Positive SDF weights')
    slack = b[:, 2]-p.debt_floors[2]
    eta = q-mass[:, 1]
    _check('E35 I/F Euler and D credit complementarity',
           q[:, None]-mass[:, [0, 2]], np.minimum(eta, slack))
    gap = values-F[:, None]
    _check('Three individual position KKT and clearing', h.sum(1),
           h-np.clip(h+gap, -cap, cap), cap*abs(gap)-h*gap)
    x, g = _center(price), _center(G)
    a = _secant(later[:, :, 3], c[:, 3], p.beta, p.gamma[3])
    _check('Centered E33 and SDF secant', _center(later[:, :, 3])-h[:, 2, None]*x+g,
           _center(16.*weights[:, :, 2])+_center(a*(later[:, :, 3]-
                                                   later[:, :, 3].mean(1, keepdims=True))))
    denom = mass[:, 2]*P
    premium = (price.mean(1)-F)/P
    position = h[:, 2]*(a*x*x).mean(1)/denom
    valuation = gap[:, 2]/P

    def contribution(change):
        return -(a*x*change).mean(1)/denom

    bonds = b2[:, :, 3]
    dq = _center(_center(q1)*(bonds+bonds.mean(1, keepdims=True))*.5)
    db = _center(_center(bonds)*(q1+q1.mean(1, keepdims=True))*.5)
    reinvestment = contribution(g)
    bond_price, bond_quantity = contribution(dq), contribution(db)
    _check('Financial premium and midpoint identities', dq+db-g,
           bond_price+bond_quantity-reinvestment, position+reinvestment+valuation-premium)

    due = (1.-m.late)*real(z['c'], (n,))+m.late*state[:, 5]
    _check('Next contractual due', due-real(z['due_next'], (n,)))
    B = (1.-m.e)*due
    require(B.min() >= 0., 'Nonnegative uninvoiced contractual quantity')
    excess = np.maximum(np.maximum(h[:, 1], 0.)-B, 0.)
    lower = (values[:, 2]-values[:, 0])/P
    upper = (values[:, 1]-values[:, 2])/P
    ordered = (lower > TOL) & (upper > TOL)
    tied = np.minimum.reduce([abs(lower), abs(upper), abs(lower+upper)]) <= TOL
    flags = (ordered, tied, abs(h[:, 0]+cap[0]) <= TOL, abs(h[:, 1]-cap[1]) <= TOL,
             abs(h[:, 2]) < cap[2]-TOL, abs(h[:, 2]) <= TOL, excess > TOL, slack <= TOL)
    data = (premium, position, reinvestment, valuation, bond_price, bond_quantity,
            lower, upper, *h.T, B, excess, room, slack, eta, *flags)
    return {k: real(np.asarray(v, float), (n,)).copy() for k, v in zip(FIELDS, data, strict=True)}


def extract(t, x, v, j, limits):
    """Return one vector per field, preserving target address order and model quantities.

    x and v are full layered states and controls. Limits apply to new positions
    only. The caller validates the complete solve, including inherited positions.
    """
    m = t.m
    require(type(j) is int and j in (1, 2) and len(x) == len(v) == 5 and TOL == 1.e-8
            and m.e == m.late == .25 and m.pickup_r == .09375 and m.flex_k == m.u
            and m.title_excluded == 0. and np.array_equal(m.eps, rows.sequence.contingent.SIGNS)
            and np.array_equal(m.prob, np.full(16, 1./16))
            and np.array_equal(t.prob, np.full(8, .125)), 'Signed BOTH dynamic targets')
    for d in (j, j+1):
        rows.real(x[d], (8**d, 27))
        rows.real(v[d], (8**d, 32))
    z = t.allocation(x[j], v[j])
    full, _ = rows._successors(t, x[j], z, x[j+1], v[j+1])
    _check('Saved holdings and inherited financial ledger',
           z['h'][:, :2]-v[j][:, 24:26],
           x[j+1][:, 11:14]-np.repeat(z['next_bonds'][:, :3], 8, axis=0),
           x[j+1][:, 14:16]-np.repeat(z['h'][:, :2], 8, axis=0),
           x[j+1][:, 16]-np.repeat(z['forward'], 8))
    return _ledger(m, x[j], z, full, limits)


def aggregate(months):
    """Summarize complete monthly panels, after concatenating all pairs for a month."""
    panels = list(months)
    require(len(panels) > 0, 'At least one complete month')
    for panel in panels:
        require(set(panel) == set(FIELDS), 'Complete financing fields')
        n = np.size(panel['premium'])
        require(n > 0, 'Nonempty month')
        for k in FIELDS:
            a = rows.real(panel[k], (n,))
            if k in FLAGS:
                require(np.isin(a, (0., 1.)).all(), 'Binary financing flags')
        _check('Monthly financial identities',
               panel['position']+panel['reinvestment']+panel['valuation']-panel['premium'],
               panel['bond_price']+panel['bond_quantity']-panel['reinvestment'])
    return dict(months=len(panels), addresses=sum(len(r['premium']) for r in panels),
                means={k: float(np.mean([r[k].mean() for r in panels])) for k in FIELDS},
                counts={k: sum(int(r[k].sum()) for r in panels) for k in FLAGS},
                minima={k: min(float(r[k].min()) for r in panels) for k in FIELDS},
                maxima={k: max(float(r[k].max()) for r in panels) for k in FIELDS})
