"""#790. Nonlinear checks on one candidate from the two-month physical screen.

Use the signed #789 fields in original model units. This module does not
import the LP or its order envelopes. Zero receipts only describe a limit
of the marginal formula. An accepted boundary is not an interior allocation.
"""
from pathlib import Path

import numpy as np

from .record import require


FILES = [Path(__file__).resolve()]
TOL = 1.e-8


def _vector(x):
    a = np.asarray(x)
    require(a.shape == (8,) and a.dtype.kind in 'fiu' and np.isfinite(a).all(),
            'One finite model-unit vector for the eight successors')
    return a.astype(float, copy=False)


def _carry(z, I, previous, urgency, P, children, next_urgency, next_P, kernel):
    """Evaluate the signed seller derivative, keeping the full pricing mass."""
    k, d = z['k_stock'], z['share']
    service = z['loss']*(next_P+(1.-d)*next_urgency)
    # The inventory adjustment derivative is taken at the changed current
    # and inherited quantities, including under unchanged future shipments.
    change = k*(children-np.expand_dims(I, -1))
    return (P+z['storage_linear']+z['storage_quadratic']*I+k*(I-previous)
            -d*urgency-np.sum(kernel*(service+change), axis=-1))


def _seller(z, stocks, gradients):
    """#760 uses the raw product and BOTH raw and scaled minimum maps."""
    raw = float(np.max(abs(np.minimum(stocks, gradients))))
    scaled = float(np.max(abs(np.minimum(stocks/z['qref'], gradients/z['pref']))))
    product = float(np.max(abs(stocks*gradients)))
    side = max(0., -float(stocks.min())/min(1., z['qref']),
               -float(gradients.min())/min(1., z['pref']))
    error = max(raw, scaled, product, side)
    return dict(g_error=float(error), owner_ok=bool(error <= TOL), g_raw=raw,
                g_scaled=scaled, g_product=product, g_side=float(side),
                g_parent=float(gradients[0]), g_first=gradients[1:].tolist())


def _buyer(z, f1, f2, u0, u1):
    """Back-substitute the two dynamic due shadows into the earlier order row."""
    late, a, e, r = z['late'], z['loss'], z['advance_share'], z['pickup_r']
    k, fee = z['adjustment_c'], z['storage_linear']
    m0 = z['prob']*z['M_D']
    m1 = z['prob1']*z['M_D1']

    def marginal(f, suffix):
        price = z['P'+suffix]+z['flex_k']*np.maximum(f-z['flex_star'], 0.)
        return z['alpha_c']*(price*f/z['alpha_s'])/z['picked'+suffix]

    def point(suffix):
        return z['P'+suffix]+z['tau']*z['charge'+suffix]

    def shadow(weights, current_point, urgency, future_point, future_value):
        advance = current_point-z['share']*urgency+fee
        income = (1.+a*r/late)*future_value-(1.-e)*future_point
        return np.sum(weights*income, axis=-1)-e*advance/a

    v1 = marginal(f1, '1')
    r0 = shadow(m0, point(''), u0, point('1'), v1)
    r1 = shadow(m1, point('1'), u1, point('2'), marginal(f2, '2'))
    # The second-month point price enters here. Its advance belongs to a
    # later order, so the second-month urgency enters only the carry screen.
    lag_value = -r*(1.+(1.-late)*a/late)
    forward = late*r1+k*(z['C1']-z['C'])+lag_value*v1-r*fee
    xi = k*(z['C']-z['Cprev'])-(1.-late)*r0-m0@forward
    eps5 = TOL*min(1., z['spotref'])
    eps20 = TOL*min(1., z['pref'])
    limit = eps5+((1.-late)+late*m0.sum())*eps20
    return dict(xi=float(xi), xi_tol=float(limit), buyer_ok=bool(abs(xi) <= limit))


def exact(z, s, q1, f1, q2, f2):
    """Check one #789 parent, all eight first children and 64 grandchildren.

    Only the second-date row below first child s may change output and
    receipts. Neither parent inventories nor calendar scales are reset.
    owner_ok and buyer_ok refer to their own equations. flow_ok checks
    nonnegativity and batch coverage only. The external LP still checks
    ore, protected descendants, observations, capacities and plans.
    """
    require(isinstance(s, (int, np.integer)) and not isinstance(s, (bool, np.bool_))
            and 0 <= s < 8, 'First child index 0 through 7')
    q, f, q_selected, f_selected = map(_vector, (q1, f1, q2, f2))
    future_q = np.array(z['Q2'], dtype=float, copy=True)
    future_f = np.array(z['flex2'], dtype=float, copy=True)
    require(future_q.shape == future_f.shape == (8, 8)
            and min(z['qref'], z['pref'], z['spotref'], z['late'], z['loss'], z['alpha_s']) > 0.
            and np.min(z['picked1']) > 0. and np.min(z['picked2']) > 0.,
            'Complete signed levels with positive price, quantity and pickup scales')
    future_q[s], future_f[s] = q_selected, f_selected
    with np.errstate(all='raise', under='ignore'):
        a, d, u = z['loss'], z['share'], z['u']
        I0 = z['free']
        I1 = a*I0+q-z['batch1']-f
        I2 = a*I1[:, None]+future_q-z['batch2']-future_f

        def urgency(receipt, suffix, inherited):
            return u*np.maximum(d*(receipt+z['q_point'+suffix])-a*inherited, 0.)

        U0 = urgency(z['flex'], '', z['free_prev'])
        U1 = urgency(f, '1', I0)
        U2 = urgency(future_f, '2', I1[:, None])
        g0 = _carry(z, I0, z['free_prev'], U0, z['P'], I1, U1, z['P1'], z['prob']*z['M_I'])
        g1 = _carry(z, I1, I0, U1, z['P1'], I2, U2, z['P2'], z['prob1']*z['M_I1'])
        require(np.isfinite(np.r_[I0, I1, I2.ravel(), g0, g1]).all(), 'Finite stock and carry')
        result = _seller(z, np.r_[I0, I1], np.r_[g0, g1])
        result.update(_buyer(z, f, future_f, U0, U1))
        # Do not silently project an LP witness back onto the nonnegative
        # orthant. A tiny negative value remains visible in this report.
        floor = float(min(f.min(), future_f.min()))
        error = max(0., -floor, -float(I0), -float(I1.min()), -float(I2.min()),
                    float(np.max(z['batch1']-q)), float(np.max(z['batch2']-future_q)))
        result.update(flow_error=error, flow_ok=bool(error <= TOL), min_flex=floor,
                      boundary=bool(floor <= TOL))
    require(np.isfinite([result[k] for k in ('xi', 'xi_tol', 'g_error', 'flow_error')]).all(),
            'Finite nonlinear residuals')
    return result
