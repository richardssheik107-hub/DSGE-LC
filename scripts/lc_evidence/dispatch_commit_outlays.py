"""#797. Conditional CES and resource margins for one child and its eight children."""
from pathlib import Path

import numpy as np

from .dispatch_commit_ces import unit_floor
from .record import ROOT, require

FILES = [Path(__file__).resolve(), Path(__file__).with_name('dispatch_commit_ces.py').resolve(),
         ROOT/'tests/test_lc_dispatch_commit_outlays.py']


def _static(r, Q, f, P, omega, picked, excess):
    """Invert the price index, then recover quantities from expenditure shares."""
    n, a, c = r['alpha_n'], r['alpha_s'], r['alpha_c']
    h = r['epsilon'] - 1.
    require(0. < n < 1. and 0. < a < 1.-n and c > 0. and h > 0.
            and r['chi'] == r['eta'] == r['gamma'][0] == r['costs_proved'] == 1.
            and min(r['a0'], r['A'], r['al']) > 0. and r['flex_k'] >= 0.
            and np.all((omega > 0.) & (omega < 1.) & (picked > 0.)),
            'Conditional CES supports and unit worker exponents')
    sales = (P + r['flex_k']*excess)*f/a
    # At unit wage the downstream good uses n*sales units of labour.
    log_price = ((1.-n)*np.log(sales) - n*np.log(n) - np.log(r['A'])
                 - a*np.log(f) - c*np.log(picked))
    log0 = np.log1p(-omega) + h*np.log(r['a0'])
    logb = np.log(omega) - h*log_price
    # In log wage the sum of the two expenditure shares decreases strictly
    # and is convex. Start below the root, with the larger share equal to one.
    t = np.maximum(log0, logb/n)/h
    for _ in range(16):
        basic = np.exp(log0 - h*t)
        battery = np.exp(logb - n*h*t)
        gap = basic + battery - 1.
        if np.max(np.abs(gap)) <= 2.e-14:
            break
        t = t + gap/(h*(basic + n*battery))
    else:
        raise ValueError('CES wage index failed to converge')
    wage = np.exp(t)
    output = sales/battery
    labor = (basic*output + n*sales)/wage + Q/r['al']
    return wage, output, wage/labor


def replay(r, s, Q, f, P, I, H):
    """Evaluate one #793 parent in original units, without a volume optimization.

    Order is child s and the eight grandchildren below s. I denotes ending
    free inventory. H contains the two incoming plans. Physical feasibility,
    price bands and plan consistency are checked separately by the caller.
    Margins omit the excess of actual manufacturing costs over unit_floor.
    Anchored additionally charges the original I, D and F consumptions.
    """
    require(isinstance(s, (int, np.integer)) and 0 <= s < 8, 'Child address')
    Q, f, P, I, H = map(np.asarray, (Q, f, P, I, H))
    require(all(x.shape == (9,) for x in (Q, f, P, I)) and H.shape == (2,)
            and all(np.isrealobj(x) and np.isfinite(x).all() for x in (Q, f, P, I, H))
            and np.all((f > 0.) & (P > 0.) & (Q >= 0.)), 'Finite dated CES inputs')

    Q, f, P, I, H = (x.astype(float, copy=False) for x in (Q, f, P, I, H))

    def path(key):
        return np.concatenate((r[key+'1'][s:s+1], r[key+'2'][s]), axis=0)

    excess = np.maximum(f - r['flex_star'], 0.)
    wage, output, worker = _static(r, Q, f, P, path('omega'), path('picked'), excess)
    unit = unit_floor(r['mu'], r['cell_b'], r['r0'], r['cell_slopes'])
    fixed = sum(path(key) for key in ('cj', 'ac', 'advance_custody', 'held_bill'))
    net = output - worker - (path('material')+unit)*Q - fixed - .5*r['flex_k']*excess**2

    previous_q = np.full(9, Q[0], dtype=float)
    previous_i = np.full(9, I[0], dtype=float)
    previous_q[0], previous_i[0] = r['parent_Q'], r['free_prev1'][s]
    plan = np.repeat(H, (1, 8))
    rush = np.maximum(r['share']*(path('q_point')+f) - r['loss']*previous_i, 0.)
    extra = r['storage_linear']*I + .5*(
        r['storage_quadratic']*I**2 + r['k_stock']*(I-previous_i)**2
        + r['adjustment_q']*(Q-previous_q)**2 + r['k_plan']*(Q-plan)**2
        + r['u']*rush**2 + r['xi']*(path('toll') - r['theta']*Q)**2)
    tight = net - extra
    anchored = tight - path('cons')[:, 1:].sum(axis=1)
    result = dict(wage=wage, output=output, worker=worker, net=net, tight=tight, anchored=anchored)
    require(all(v.shape == (9,) and np.isfinite(v).all() for v in result.values()),
            'Nine finite resource margins and static allocations')
    return result
