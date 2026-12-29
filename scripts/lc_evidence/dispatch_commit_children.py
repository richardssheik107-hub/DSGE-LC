"""Eight conditional purchase checks, one for each first-month history.

Use the #789 real units. The second month still has dynamic E20. The
following date can be a leaf: its spot, point charge, actual pickup,
flexible flow and the kernel into it are held fixed, not inferred from
an unchanged terminal control vector. No equation at that leaf is used.
"""
from pathlib import Path

import numpy as np

from .record import require


FILES = [Path(__file__).resolve()]
TOL = 1.e-8


def _array(x, shape, name):
    a = np.asarray(x)
    require(a.shape == shape and a.dtype.kind in 'fiu' and np.isfinite(a).all(), name)
    return a.astype(float, copy=False)


def _base(z):
    late, r = z['late'], z['pickup_r']
    a, e, d = z['loss'], z['advance_share'], z['share']
    require(0. < late < 1. and 0. <= r < 1.-late and 0. < a <= 1.
            and 0. < e < 1. and d >= 0., 'Order timing, survival and service shares')
    shape = (8, 8)
    prob = _array(z['prob1'], shape, 'First-month conditional probabilities')
    kernel = _array(z['M_D1'], shape, 'Downstream kernel into second month')
    require((prob > 0.).all() and (kernel > 0.).all()
            and np.max(abs(prob.sum(axis=1)-1.)) <= 1.e-12, 'Positive conditional pricing mass')
    e05 = _array(z['E051'], (8,), 'Eight original E05 residuals')
    e20 = _array(z['E201'], (8,), 'Eight original E20 residuals')
    return prob*kernel, e05, e20


def changes(z):
    """Signed coefficients of H for changes from the original #789 allocation.

    H = constant + U1*dU1 + sum_j(U2*dU2 + V2*dV2).
    H equals the new E05 + (1-late) E20 at date one, plus the discounted
    late share of the change in date-two E20 residuals. Both the original
    and the proposed date-two residual can use their own full tolerance.
    """
    w, e05, e20 = _base(z)
    late, r = z['late'], z['pickup_r']
    cost = z['advance_share']/z['loss']*z['share']
    require(min(z['spotref'], z['pref']) > 0., 'Positive original equation scales')
    t5 = TOL*min(1., z['spotref'])
    t20 = TOL*min(1., z['pref'])
    require(np.max(abs(e05)) <= t5 and np.max(abs(e20)) <= t20,
            'First-month original order and queue meet both raw and scaled limits')
    result = dict(U1=np.full(8, -(1.-late)*cost),
                  U2=-late*cost*w, V2=-(1.-late-r)*w,
                  constant=e05+(1.-late)*e20,
                  tol=t5+(1.-late)*t20+2.*late*t20*w.sum(axis=1))
    require(all(np.isfinite(v).all() for v in result.values()), 'Finite signed child rows')
    return result


def direct(z, f1, f2, I1):
    """Recompute H by moving the two queue shadows, without using changes().

    Inputs are actual first and second flexible receipts and first ending
    free stock levels, all unscaled. Do not clip a witness. The caller
    checks physical bounds, prices and the remaining equilibrium conditions.
    """
    w, e05, e20 = _base(z)
    f = _array(f1, (8,), 'First-month flexible receipts')
    g = _array(f2, (8, 8), 'Second-month flexible receipts')
    I = _array(I1, (8,), 'First ending free stocks')
    a, e, d = z['loss'], z['advance_share'], z['share']
    late, r = z['late'], z['pickup_r']
    picked = _array(z['picked2'], (8, 8), 'Second-month actual contract pickups')
    require((picked > 0.).all() and min(z['alpha_c'], z['alpha_s']) > 0.
            and min(z['u'], z['flex_k'], z['flex_star']) >= 0., 'Marginal use domain')

    def advance_change(suffix, receipt, entering):
        lots = _array(z['q_point'+suffix], receipt.shape, 'Newly invoiced point lots')
        original = _array(z['U'+suffix], receipt.shape, 'Original urgency')
        new = z['u']*np.maximum(0., d*(receipt+lots)-a*entering)
        return -d*(new-original)

    def revenue(receipt):
        price = _array(z['P2'], (8, 8), 'Second-month real spots')
        marginal = price+z['flex_k']*np.maximum(receipt-z['flex_star'], 0.)
        return marginal*receipt/z['alpha_s']

    entering = _array(z['free_prev1'], (8,), 'Original first opening free stock')
    da1 = advance_change('1', f, entering)
    da2 = advance_change('2', g, I[:, None])
    old = _array(z['flex2'], (8, 8), 'Original second-month flexible receipts')
    dv = z['alpha_c']*(revenue(g)-revenue(old))/picked

    # Preserve the old E20 residuals for this accounting reconstruction.
    # Future income in E20 at date two is fixed even if urgency at date
    # three changes, since that income uses the point price, not the advance.
    A = 1.+a*r/late
    B = -r-(1.-late)*a*r/late
    dr1 = (w*(A*dv)).sum(axis=1)-e/a*da1
    dr2 = -e/a*da2
    updated = e05-(1.-late)*dr1-(w*(late*dr2+B*dv)).sum(axis=1)
    return _array(updated+(1.-late)*e20, (8,), 'Eight finite child margins')
