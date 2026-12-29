"""#819. Conditional one-step calendar book on an authenticated #816 D replay.

At levels 0..2 the old portfolio may allocate its absolute allowance to
either maturity. Close the second leg at next month's near quote before
new trades. Level 3 retains the near contract only. The caller checks the
complete original economic system, including the unchanged worker leaf.
"""
from pathlib import Path

import numpy as np

from . import dispatch_v2_strip as strip
from .record import ROOT, require

FILES = list(dict.fromkeys([*strip.FILES, Path(__file__).resolve(),
                            ROOT/'tests/test_lc_dispatch_v2_book_rows.py']))
TOL, EPS = 1.e-8, 1.e-10
OWNERS = strip.OWNERS
ERRORS = ('interior_near', 'interior_far', 'near_error', 'fold_error', 'kernel_error',
          'quote_error', 'position_error', 'payment_error', 'budget_error',
          'bound_error', 'vertex_error')
FLAGS = ('eligible_F', 'owner_out', 'support_out_I', 'support_out_D', 'support_out_F')
BOOK = ('layer', 'P', 'F', 'H', 'log_strip', 'limit', 'collateral_slack', 'child_slack',
        *ERRORS, *FLAGS, *(k+'_'+a for a in OWNERS for k in
                   ('near', 'far', 'd1', 'd2', 'mass', 'h', 'h_far', 'kkt', 'vertex')))
TARGET = ('P', 'F', 'H', 'log_strip', 'mean_P', 'mean_F', 'near_risk', 'expectation',
          'far_risk', 'decomp_error', 'mean_error')
rows, peak = strip.rows, strip._peak


def _positions(x):
    return np.column_stack((x, -x.sum(1)))


def _cash(t, x, v, z, far_payment):
    """Check the inherited near settlement and every security budget in levels."""
    m, p, n = t.m, t.m.p, len(x)
    inherited = _positions(x[:, 14:16])
    bonds = _positions(x[:, 11:14])
    near_payment = (z['spot']-x[:, 16])[:, None]*inherited
    payout = near_payment+far_payment
    due = (1.-m.late)*z['c']+m.late*x[:, 5]
    early = m.e*due/m.loss
    bill = z['spot']*z['ds']+(1.-m.e)*x[:, 19]*z['point_price']+early*z['advance_price']
    costs = sum(z[k] for k in ('cq','cj','extra','adjustment','storage'))
    inflow = np.column_stack((z['w']*z['nw'],
                              bill-p.storage_linear*early-costs-z['w']*z['q']/p.al,
                              z['pb']*z['yb']-z['nd']*z['w']-bill-z['ac']-z['dispatch_bill'],
                              np.zeros(n)))
    inflow[:, 1:] += payout
    cash = bonds+inflow-z['consumption']-z['bond_price'][:, None]*z['next_bonds']
    coeff = p.collateral_bar*np.exp(x[:, 3])
    slack = z['bond_price']*z['next_bonds'][:, 3]-coeff*z['spot']*abs(z['h'][:, 2])
    quote = m.positive_anchor[4:7]*np.exp(v[:, 4:7])
    require(min(quote.min(), x[:, 16].min(), z['consumption'].min(), coeff.min(), slack.min()) > 0.,
            'Positive old/new quotes, consumption and strict collateral slack')
    return dict(budget_error=peak(cash, z['next_bonds'].sum(1)),
                quote_error=peak(quote-np.column_stack((z['spot'],z['forward'],z['bond_price']))),
                position_error=peak(z['h']-_positions(v[:, 24:26]), z['h'].sum(1)),
                payment_error=peak(payout.sum(1), far_payment, payout-near_payment),
                bound_error=peak(z['collateral']-coeff, np.maximum(abs(inherited)-t.volume, 0.),
                                 np.maximum(abs(z['h'])-t.volume, 0.)),
                slack=slack, transfer=payout)


def _support(d1, d2, h, L):
    """Normalized best first variation, checked independently at all four vertices."""
    g = np.maximum(abs(d1), abs(d2))-h*d1/L
    vertices = L*np.array([[1.,0.], [-1.,0.], [0.,1.], [0.,-1.]])
    scores = ((vertices[:, 0]-h[:, :, None])*d1[:, :, None]+vertices[:, 1]*d2[:, :, None])
    best = scores.max(2)
    err = peak(best-L*g, best/L-g)
    require(err.max() <= EPS, 'Support function and all four feasible directions agree')
    return g, best, err


def _valuation(t, z, full, saved):
    """Value two native payoffs using 16 conditional SDF weights and eight direct sums."""
    original = rows.risk.risk(t, z, full)
    near, far, mass, fold = strip._prices(t, z, full, saved, original)
    p, n = t.m.p, len(z['spot'])
    # Independent CRRA weights on the actual signs, before conditioning on
    # the second leg. Use no bond-price substitution for the industrial buyer.
    now = z['consumption'][:, None, 1:]
    later = full['consumption'].reshape(n, 16, 4)[:, :, 1:]
    weight = p.beta*(now/later)**np.asarray(p.gamma[1:])/16.
    require(np.isfinite(weight).all() and weight.min() > 0., 'Positive pricing mass')
    prices, forwards = (full[k].reshape(n, 16) for k in ('spot', 'forward'))
    q = z['bond_price']
    F = z['forward']
    H = np.sum(weight[:, :, 2]*forwards, axis=1)/weight[:, :, 2].sum(1)
    require(H.min() > 0., 'Positive real marking price')
    d1, d2 = near-F[:, None], far-H[:, None]
    w = weight.sum(1)
    price_gap = (weight*(prices-F[:, None])[:, :, None]).sum(1)/w
    exit_gap = (weight*(forwards-H[:, None])[:, :, None]).sum(1)/w
    kernel = peak(w-mass, price_gap-d1, exit_gap-d2, H-far[:, 2])
    require(max(kernel.max(), fold.max()) <= EPS, 'Full/folded kernel and both quote identities')
    h, L = z['h'], t.volume
    eta = q-mass[:, 1]
    room = z['next_bonds'][:, 2]-p.debt_floors[2]
    old = peak(h-np.clip(h+d1, -L, L), L*abs(d1)-h*d1, h.sum(1),
               mass[:, [0, 2]]-q[:, None], np.minimum(room, eta))
    kkt, vertex, err = _support(d1, d2, h, L)
    outside = (abs(kkt) > TOL) | (abs(vertex) > TOL)
    result = dict(eligible_F=abs(h[:, 2]) < L-TOL, owner_out=outside.any(1),
                  **{'support_out_'+k:outside[:, i] for i,k in enumerate(OWNERS)},
                  P=z['spot'], F=F, H=H, log_strip=np.log(H/F), limit=np.full(n, L),
                  interior_near=abs(price_gap[:, 2]), interior_far=abs(exit_gap[:, 2]),
                  near_error=old, fold_error=fold, kernel_error=kernel, vertex_error=err)
    for k, a in dict(near=near, far=far, d1=d1, d2=d2, mass=mass, h=h,
                     h_far=np.zeros_like(h), kkt=kkt, vertex=vertex).items():
        result.update({k+'_'+owner:a[:, i] for i, owner in enumerate(OWNERS)})
    return result


def _edges(t, x, v, z, child, child_v, full, book):
    """Test incremental cash before trading, even on exits into the near-only date."""
    n, p = len(x), t.m.p
    y = t.m.successors(x, z)
    expected = x[:, 3, None]*p.shock_persistence[3]+p.shock_scales[3]*t.m.eps[:, 3]
    h2 = np.column_stack([book['h_far_'+i] for i in OWNERS])
    exit_price = full['forward'].reshape(n, 16)
    far_payment = h2[:, None, :]*(exit_price-book['H'][:, None])[:, :, None]
    near_payment = z['h'][:, None, :]*(full['spot'].reshape(n, 16)-z['forward'][:, None])[:, :, None]
    # No inherited second leg at the root. For all later nodes the zero
    # predecessor position gives the same budget with or without its mark.
    current = _cash(t, x, v, z, np.zeros_like(h2))
    future = _cash(t, y.reshape(-1, 27), np.repeat(child_v, 2, axis=0), full,
                   far_payment.reshape(-1, 3))
    extra = dict(
        position_error=peak(y[:, :, 14:16]-z['h'][:, None, :2], h2, h2.sum(1),
                            np.maximum(abs(z['h'])+abs(h2)-t.volume, 0.)),
        budget_error=peak(y[:, :, 11:14]-z['next_bonds'][:, None, :3]),
        payment_error=peak(far_payment, future['transfer'].reshape(n, 16, 3)-near_payment),
        quote_error=peak(y[:, :, 16]-z['forward'][:, None],
                         exit_price[:, 1::2]-child['forward'].reshape(n, 8)),
        bound_error=peak(y[:, :, 3]-expected,
                         full['collateral'].reshape(n, 16)-p.collateral_bar*np.exp(expected)))
    for k, a in extra.items():
        book[k] = peak(a, current[k], future[k].reshape(n, 16))
    book['collateral_slack'] = current['slack']
    book['child_slack'] = future['slack'].reshape(n, 16).min(1)
    require(max(book[k].max() for k in ('near_error', 'budget_error')) <= TOL
            and max(book[k].max() for k in ('position_error','quote_error',
                                            'bound_error','payment_error')) <= EPS,
            'Original securities and pricing conditions with a zero second position')


def _target(book, full, saved, j):
    """Use arithmetic expectations on each node, then take logs, never vice versa."""
    result = {k:book[k] for k in TARGET[:4]}
    for k, name in (('spot', 'mean_P'), ('forward', 'mean_F')):
        result[name] = full[k].reshape(-1, 16).mean(1)
    P1, F1, F, H = (result[k] for k in ('mean_P','mean_F','F','H'))
    n = len(F)
    result.update(near_risk=np.log(P1/F), expectation=np.log(F1/P1), far_risk=np.log(H/F1))
    result['mean_error'] = peak(P1-saved['spot'].reshape(n, 8).sum(1)/8.,
                                F1-saved['forward'].reshape(n, 8).sum(1)/8.)
    result['decomp_error'] = peak(result['log_strip']-result['near_risk']
                                  -result['expectation']-result['far_risk'])
    require(max(result[k].max() for k in ('mean_error', 'decomp_error')) <= EPS,
            'Arithmetic means and three-term log decomposition')
    mask = book['layer'] == j
    return {k:rows.real(result[k][mask], (8**j,)).copy() for k in TARGET}


def extract(t, X, V, j):
    """Return the 1+8+64 opening dates, then target-only rows, for one signed root.

    No far opening is permitted at date 3 and no terminal quote is used.
    Preserve new violations for the caller's registered full-panel gate.
    If eligible_F is false, H is only a candidate, not a pinned price.
    """
    m = t.m
    median = strip.live_interest.prior()['near']['median']
    require(type(j) is int and j in (1, 2) and len(X) == len(V) == 5
            and t.closure == 'worker' and t.lam == 1. and (m.e, m.late, m.loss) == (.25, .25, .99)
            and np.array_equal(m.eps, rows.sequence.contingent.SIGNS)
            and m.c0.q > 0. and abs(t.volume/m.c0.q-median) < 1.e-12 and t.volume > TOL,
            'Signed original D calendar tree and near median')
    for d in range(5):
        rows.real(X[d], (8**d, 27))
        rows.real(V[d], (8**d, 32))
    rows.same(rows.real(t.s, (27,))-X[0][0])
    require(m.p.shock_scales[3] > 0. and abs(abs(t.s[3])-m.p.shock_scales[3]) <= EPS,
            'Either original collateral root sign')
    x, v = np.concatenate(X[:3]), np.concatenate(V[:3])
    y, u = np.concatenate(X[1:4]), np.concatenate(V[1:4])
    z = t.allocation(x, v)
    full, saved = rows._successors(t, x, z, y, u)
    book = _valuation(t, z, full, saved)
    book['layer'] = np.repeat(np.arange(3), [1,8,64])
    _edges(t, x, v, z, saved, u, full, book)
    require(set(book) == set(BOOK), 'One book for all original addresses')
    data = {k:rows.real(np.asarray(book[k], dtype=float), (73,)).copy() for k in BOOK}
    return data, _target(data, full, saved, j)
