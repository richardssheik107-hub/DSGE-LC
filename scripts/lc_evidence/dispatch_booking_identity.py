"""#703. Buyer booking accounts at delivery and the preceding order condition."""
from pathlib import Path

import numpy as np

from .record import require


FILES = [Path(__file__).resolve()]


def _real(value, shape):
    a = np.asarray(value)
    require(a.shape == shape and a.dtype.kind in 'fiu' and np.isfinite(a).all(),
            'Finite real values at all booking addresses')
    return a.astype(float, copy=False)


def order(m, z, f, h, prob):
    """Signed derivative in price units and scaled by pref, without SDF normalization."""
    p = m.p
    n, k = len(h), len(prob)
    h = _real(h, (n,))
    prob = _real(prob, (k,))
    require(n > 0 and k in (8, 16) and np.array_equal(prob, np.full(k, 1./k))
            and m.pref > 0. and p.beta > 0., 'Equal 8- or 16-way booking kernel')

    def future(key, *tail):
        a = np.asarray(f[key])
        shape = (n, k, *tail)
        if a.shape == (n*k, *tail):
            a = a.reshape(shape)
        return _real(a, shape)

    today = _real(z['consumption'], (n, 4))[:, 2]
    later = future('consumption', 4)[:, :, 2]
    require(today.min() > 0. and later.min() > 0., 'Positive buyer consumption')
    weight = prob*p.beta*np.exp(p.gamma[2]*(np.log(today[:, None])-np.log(later)))
    raw = m.u*np.sum(weight*(h[:, None]-future('ds')), axis=1)
    require(np.isfinite(raw).all(), 'Finite booking derivative')
    return raw, raw/m.pref


def check(t, x, z, v, h):
    """Return the largest static or cash-account discrepancy in native units.

    The old allocation is evaluated at these same controls, so its raw bond
    residual need not vanish. Only the new allocation must clear. The two
    labor and price-index equilibrium rows remain in the dynamic verifier.
    """
    m, p, n = t.m, t.m.p, len(x)
    x, v, h = _real(x, (n, 27)), _real(v, (n, 32)), _real(h, (n,))
    original = t.allocation(x, v)
    extra = {'booked', 'booking_cost'}
    require(n > 0 and extra.isdisjoint(original) and set(z) == set(original) | extra,
            'Original BOTH accounts and the two delivery fields')
    row = {k: _real(value, original[k].shape if k in original else (n,))
           for k, value in z.items()}
    ds, spot, wage, bond = (original[k] for k in ('ds', 'spot', 'w', 'bond_price'))
    first, due = x[:, 5], x[:, 19]
    older = (due-(1.-m.late)*first)/m.late
    picked = (1.-m.late-m.pickup_r)*first+(m.late+m.loss*m.pickup_r)*older
    excess = np.maximum(ds-m.c0.flexible, 0.)
    price = spot+m.flex_k*excess+m.u*(ds-h)
    cost = .5*m.u*(ds-h)**2
    bill = p.storage_linear*m.pickup_r*first+.5*m.flex_k*excess**2+cost

    # Derive static labor and output from the changed marginal price. The
    # seller continues to receive spot for each flexible unit.
    revenue = ds*price/p.alpha_s
    nd = p.labor_share*revenue/wage
    yb = p.ab*p.fixed_factor**p.phi*nd**p.labor_share*ds**p.alpha_s*picked**p.alpha_c
    pb = revenue/yb
    omega = 1./(1.+(1.-p.omega_bar)/p.omega_bar*np.exp(-x[:, 0]))
    output = yb*pb**p.epsilon/omega
    y0 = (1.-omega)*output*(wage/p.a0)**(-p.epsilon)
    nw = nd+y0/p.a0+original['q']/p.al
    shadow = original['shadow_due']+p.beta*m.loss*m.pickup_r/m.late*p.alpha_c*revenue/picked

    worker = wage*(nw-original['nw'])
    buyer = (1.-p.labor_share)*(revenue-original['pb']*original['yb'])-cost
    shift = np.column_stack((worker, np.zeros(n), buyer, -worker-buyer))/bond[:, None]
    expected = dict(original, booked=h, booking_cost=cost, dispatch_bill=bill, flex_price=price,
                    picked=picked, nd=nd, yb=yb, pb=pb, output=output, y0=y0, n0=y0/p.a0,
                    nw=nw, queue_shadow=shadow, next_bonds=original['next_bonds']+shift,
                    raw_bond_sum=original['raw_bond_sum']+(worker+buyer)/bond)
    errors = [row[k]-value for k, value in expected.items()]

    # Reconstruct all four cash rows from invoices, inherited positions
    # and actual resources, independently of the difference calculation.
    point = spot+m.tau*row['charge']
    advance = point-m.share*row['U']+p.storage_linear
    prepared = m.e*((1.-m.late)*row['c']+m.late*first)/m.loss
    custody = p.storage_linear*prepared
    ac = .5*p.adjustment_c*(row['c']-first)**2
    invoice = spot*ds+(1.-m.e)*due*point+prepared*advance
    use = sum(row[k] for k in ('cq', 'cj', 'extra', 'adjustment', 'storage'))
    assets = np.column_stack((x[:, 11:14], -x[:, 11:14].sum(axis=1)))
    positions = np.column_stack((x[:, 14:16], -x[:, 14:16].sum(axis=1)))
    assets[:, 1:] += positions*(spot-x[:, 16])[:, None]
    assets[:, 0] += wage*row['nw']
    assets[:, 1] += invoice-custody-use-wage*row['q']/p.al
    assets[:, 2] += row['pb']*row['yb']-invoice-wage*row['nd']-ac-bill
    errors.extend((row['point_price']-point, row['advance_price']-advance, row['ac']-ac,
                   row['omega']-omega, row['p0']-wage/p.a0,
                   row['flex_price']*ds-p.alpha_s*row['pb']*row['yb'],
                   wage*row['nd']-p.labor_share*row['pb']*row['yb'],
                   assets-row['consumption']-bond[:, None]*row['next_bonds'],
                   row['output']-row['consumption'].sum(axis=1)-use-ac-custody-bill,
                   row['raw_bond_sum'], row['next_bonds'].sum(axis=1), row['h'].sum(axis=1)))
    peaks = [float(np.max(np.abs(e))) for e in errors]
    require(np.isfinite(peaks).all(), 'Finite booking and accounting residuals')
    return max(peaks)
