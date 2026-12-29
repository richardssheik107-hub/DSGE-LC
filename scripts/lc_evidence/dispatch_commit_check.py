"""Independent two-date witness replay for the #791 shipment release.

Only #789 fields and actual, unscaled quantities are inputs. The result
does not certify the #758 ore and continuation buffers, production plans,
market observations or the existence of a new equilibrium.
"""
from pathlib import Path

import numpy as np

from .record import require


FILES = [Path(__file__).resolve()]
TOL = 1.e-8


def _array(value, shape):
    v = np.asarray(value)
    require(v.shape == shape and v.dtype.kind in 'fiu' and np.isfinite(v).all(),
            'Finite real successor quantities with the original axes')
    return v.astype(float, copy=False)


def _peak(*terms):
    maxima = [float(np.max(np.abs(v))) for v in terms]
    require(np.isfinite(maxima).all(), 'Finite witness residuals')
    return max(maxima)


def _balances(z, s, q, f, y, h):
    """Carry changes directly. Independently reconcile total and free stocks."""
    a = z['loss']
    first = (q-z['Q1'])-(f-z['flex1'])
    second = a*first[:, None]+(y-z['Q2'])-(h-z['flex2'])
    I = z['free1']+first
    J = z['free2']+second
    total1 = a*z['stock']+q-f-z['picked1']
    total2 = a*total1[:, None]+y-h-z['picked2']
    balance = _peak(I+z['held1']+z['reserve1']-total1,
                    J+z['held2']+z['reserve2']-total2,
                    I+z['batch1']+f-q-a*z['free'],
                    J+z['batch2']+h-y-a*I[:, None])
    unchanged = np.arange(8) != s
    off = _peak(y[unchanged]-z['Q2'][unchanged])
    minimum = float(min(f.min(), h.min()))
    room = float(min((q-z['batch1']).min(), (y-z['batch2']).min()))
    stock = float(min(I.min(), J.min()))
    flow = max(0., -minimum, -room, -stock)
    # In a later month at the original actions, a unit change in free
    # inventory survives as a instead of one. #758 stores a discounted floor
    # in units of parent Q. Compare required_floor2 with Q * free_floor.
    needed = np.maximum(-second, 0.)
    result = dict(min_flex=minimum, min_free=stock, min_batch_room=room,
                  boundary=bool(minimum <= TOL), flow_error=flow, flow_ok=bool(flow <= TOL),
                  off_q_error=off, off_q_ok=bool(off <= TOL),
                  balance_error=balance, balance_ok=bool(balance <= TOL),
                  free_shift2=second.tolist(), required_floor2=needed.tolist(),
                  next_required=(a*needed).tolist())
    return I, J, result


def _seller(z, I, J, U0, U1, U2):
    """Evaluate the nine local gradients as discounted sums over eight children."""
    k, a, d = z['k_stock'], z['loss'], z['share']

    def gradients(price, own, entering, inventory, child_price, child_u, child_stock, mass):
        holding = price+z['storage_linear']-d*own-k*entering
        holding = holding+(z['storage_quadratic']+k*(1.+mass.sum(axis=-1)))*inventory
        continuation = a*child_price+a*(1.-d)*child_u+k*child_stock
        return holding-(mass*continuation).sum(axis=-1)

    root = gradients(z['P'], U0, z['free_prev'], z['free'], z['P1'], U1, I,
                     z['prob']*z['M_I'])
    first = gradients(z['P1'], U1, z['free'], I, z['P2'], U2, J,
                      z['prob1']*z['M_I1'])
    g = np.r_[root, first]
    stock = np.r_[z['free'], I]
    scaled_stock, scaled_g = stock/z['qref'], g/z['pref']
    # A positive gradient at zero free stock is admissible.
    side = max(0., -float(min(stock.min(), g.min(), scaled_stock.min(), scaled_g.min())))
    raw = _peak(np.minimum(stock, g))
    scaled = _peak(np.minimum(scaled_stock, scaled_g))
    product = _peak(stock*g)
    error = max(side, raw, scaled, product)
    return dict(owner_ok=bool(error <= TOL), g_error=error, g_raw=raw, g_scaled=scaled,
                g_side=side, g_product=product, g_parent=float(root), g_first=first.tolist())


def _order(z, f, h, U0, U1):
    """Price one more signed unit through both actual pickup cohorts."""
    a, r, l = z['loss'], z['pickup_r'], z['late']
    e, d, k = z['advance_share'], z['share'], z['adjustment_c']
    storage = z['storage_linear']
    m, n = z['prob']*z['M_D'], z['prob1']*z['M_D1']
    spot, spot1, spot2 = (z['P'+s]+z['tau']*z['charge'+s] for s in ('', '1', '2'))

    def use(receipt, suffix):
        unit = z['P'+suffix]+z['flex_k']*np.maximum(receipt-z['flex_star'], 0.)
        return (z['alpha_c']/z['alpha_s'])*unit*receipt/z['picked'+suffix]

    # Dated cash flows after eliminating the two E20 shadows. Second-date
    # urgency reprices the next order and does not enter the parent's Xi.
    now = k*(z['C']-z['Cprev'])+(1.-l)*e/a*(spot-d*U0+storage)
    first = ((1.-l)*(1.-e)*spot1+l*e/a*(spot1-d*U1+storage)
             +r*storage-k*(z['C1']-z['C'])-(1.-l-r)*use(f, '1'))
    second = l*(1.-e)*spot2-(l+a*r)*use(h, '2')
    xi = float(now+np.dot(m, first)+np.sum(m[:, None]*n*second))
    tol = float(TOL*(min(1., z['spotref'])+min(1., z['pref'])*((1.-l)+l*m.sum())))
    require(np.isfinite(xi) and np.isfinite(tol) and tol > 0., 'Finite order test')
    return dict(xi=xi, xi_tol=tol, buyer_ok=bool(abs(xi) <= tol))


def direct(z, s, q1, f1, q2, f2):
    """Check a single signed parent, child index s and all contingent decisions.

    The local flag includes the 56 fixed output equalities. Near-zero receipts
    belong only to the closed relaxation. The caller must separately verify
    protected descendants, including each reported second-date stock change.
    """
    require(isinstance(s, (int, np.integer)) and not isinstance(s, (bool, np.bool_))
            and 0 <= s < 8, 'One first child 0 through 7')
    q, f = (_array(v, (8,)) for v in (q1, f1))
    y, h = (_array(v, (8, 8)) for v in (q2, f2))
    require(all(np.isfinite(z[k]) and z[k] > 0. for k in
                ('loss', 'qref', 'pref', 'spotref', 'alpha_s', 'alpha_c', 'Q'))
            and z['free'] >= -TOL and np.min(z['picked1']) > 0. and np.min(z['picked2']) > 0.,
            'Positive signed scales and contracted use')
    with np.errstate(all='raise', under='ignore'):
        I, J, result = _balances(z, s, q, f, y, h)
        d, a = z['share'], z['loss']

        def urgent(output, reserve, stock, entering):
            need = d*(output-reserve-stock)-(1.-d)*a*entering
            return z['u']*np.maximum(need, 0.)

        U0 = urgent(z['Q'], z['reserve'], z['free'], z['free_prev'])
        U1 = urgent(q, z['reserve1'], I, z['free'])
        U2 = urgent(y, z['reserve2'], J, I[:, None])
        result.update(_seller(z, I, J, U0, U1, U2))
        result.update(_order(z, f, h, U0, U1))
        result['local_ok'] = all(result[k] for k in (
            'flow_ok', 'off_q_ok', 'balance_ok', 'owner_ok', 'buyer_ok'))
    return result
