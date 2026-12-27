"""#605: paid first-lot pickup, spot receiving and the boundary of plant stocks.

A local installation on the #571 tree. Manufacturing, invoicing, discount
kernels and the old base factory are unchanged. No extra innovation or value
from a sale of previously paid material. Use the same observation at entry
and exit. This is a conditional experiment with an inherited terminal rule.
"""
from contextlib import contextmanager
from pathlib import Path
import numpy as np

from . import delivery_lag as lag
from .record import ROOT, read, require

REG = ROOT/'references/lc_evidence_dispatch_20261227.json'
PLAN = read(REG)
FILES = list(dict.fromkeys([*lag.FILES, REG, Path(__file__).resolve()]))


def cohorts(m, x):
    """The first and second lots in L are from distinct purchase orders."""
    prev = x[:, 5]
    prior = (x[:, 19] - (1.-m.late)*prev)/m.late
    return m.pickup_r*prev, m.pickup_r*prior


def adapt(m, x, z):
    """Update eliminated static choices before advancing wealth and prices."""
    p = m.p
    held, old = cohorts(m, x)
    picked = z['due'] - held + m.loss*old
    gap = z['ds'] - m.c0.flexible
    excess = np.where(gap.real > 0., gap, 0.)
    price = z['spot'] + m.flex_k*excess
    bill = p.storage_linear*held + .5*m.flex_k*excess**2
    if m.pickup_r or m.flex_k:
        # D's two FOCs imply pb*yb = flex_price*ds/alpha_s. Reconstruct
        # production and labor, but pay the producer only the spot quote.
        revenue = price*z['ds']/p.alpha_s
        nd = p.labor_share*revenue/z['w']
        yb = p.ab*p.fixed_factor**p.phi*nd**p.labor_share*z['ds']**p.alpha_s*picked**p.alpha_c
        pb = revenue/yb
        output = yb/(z['omega']*pb**-p.epsilon)
        y0 = (1.-z['omega'])*z['p0']**-p.epsilon*output
        n0 = y0/p.a0
        nw = nd+n0+z['q']/p.al
        worker = z['w']*(nw-z['nw'])
        downstream = revenue-z['pb']*z['yb']-z['w']*(nd-z['nd'])-bill
        bond = z['bond_price']
        z['next_bonds'][:, 0] += worker/bond
        z['next_bonds'][:, 2] += downstream/bond
        z['next_bonds'][:, 3] -= (worker+downstream)/bond
        z['raw_bond_sum'] += (worker+downstream)/bond
        z.update(nd=nd, nw=nw, yb=yb, pb=pb, output=output, y0=y0, n0=n0)
    # The offset compensates for the change of state coordinates in the
    # terminal shadow target. Inside the tree R is freely determined by FOCs.
    value = p.alpha_c*z['pb']*z['yb']/picked
    R = z['shadow_due'] + p.beta*m.loss*m.pickup_r/m.late*value
    z.update(held=held, held_old=old, picked=picked, flex_price=price,
             dispatch_bill=bill, queue_shadow=R, plant_stock=z['physical']+held,
             gate_out=z['ds']+picked)
    return z


def conditions(m, original, x, z, f, scaled, probabilities):
    out = original(x, z, f, scaled, probabilities)
    if m.pickup_r == 0.:
        return out
    eq = out.reshape(len(x), m.nu)
    p, r, l = m.p, m.pickup_r, m.late
    prob = m.prob if probabilities is None else probabilities
    disc = p.beta*prob*(f['consumption'][:, :, 2]/z['consumption'][:, None, 2])**-p.gamma[2]
    u = p.alpha_c*f['pb']*f['yb']/f['picked']
    A = 1. + m.loss*r/l
    B = -r - (1.-l)*m.loss*r/l
    income = A*u - (1.-m.e)*f['point_price']
    order = (l*f['queue_shadow']+p.adjustment_c*(f['c']-z['c'][:, None])
             + B*u-r*p.storage_linear)
    eq[:, 20] = (z['queue_shadow'] + m.e/m.loss*z['advance_price']
                 - (disc*income).sum(1))/(m.pref if scaled else 1.)
    eq[:, 5] = (p.adjustment_c*(z['c']-x[:, 5])-(1.-l)*z['queue_shadow']
                - (disc*order).sum(1))/(m.c0.spot if scaled else 1.)
    return eq.ravel()


def observed(m, z):
    return z['plant_stock']-m.title_excluded*(z['client']+z['held'])


def opening(m, state):
    x = state.copy()
    old = cohorts(m, x[None])[1][0]
    reserve = m.e*x[19]/m.loss
    # Existing #571 free opening was initialized net of the entire reserve.
    x[18] += m.title_excluded*m.tau*reserve - (1.-m.title_excluded)*old
    require(x[18] >= 0., 'Survey cover cannot fund the opening batch')
    return x


@contextmanager
def installed(t, arm, fraction=1.):
    m = t.m
    fields = ('recover','conditions','pickup_r','flex_k','title_excluded')
    require(not any(k in vars(m) for k in fields) and t.clock is m and
            m.late == m.e == .25 and m.tau == .5 and m.carry and m.storage and
            (m.ns, m.nu, t.nu)==(27,26,32) and t.lam==1. and fraction in (.5, 1.),
            'Intact #571 model, supported two-batch input, fixed continuation')
    h, k, title = PLAN['arms'][arm] if arm != 'identity' else (0., 0., 0.)
    require(0 <= h <= 1 and k >= 0. and title in (0,1),'Fixed shock-independent arm')
    previous = t.s
    recover, base = m.recover, m.conditions
    try:
        m.pickup_r = fraction*h*m.e*(1.-m.late)
        m.flex_k = fraction*k*m.u
        m.title_excluded = fraction*title
        def produce(x, y, holdings, *args, **kwargs):
            return adapt(m, x, recover(x, y, holdings, *args, **kwargs))
        def evaluate(x, a, f, scaled=True, probabilities=None):
            return conditions(m, base, x, a, f, scaled, probabilities)
        m.recover, m.conditions = produce, evaluate
        yield t
    finally:
        t.s = previous
        for name in fields:
            vars(m).pop(name, None)
