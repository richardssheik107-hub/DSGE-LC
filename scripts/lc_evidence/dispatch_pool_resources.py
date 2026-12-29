"""#798. Static CES allocation with fungible deliveries, positive flexible receipts only."""
from pathlib import Path

import numpy as np

from .record import ROOT, require

FILES = [Path(__file__).resolve(), ROOT/'tests/test_lc_dispatch_pool_resources.py']


def _wage(n, h, omega, a0, log_pb_at_one):
    """Solve for minus log of the basic good's expenditure share."""
    # With w = w0*exp(u/h), the two shares are exp(-u) and exp(b-n*u).
    # Their log sum decreases strictly and is convex. At the lower bound
    # the larger share is one, so a Newton step stays below the root.
    log_w0 = np.log(a0) + np.log1p(-omega)/h
    b = np.log(omega) - h*(log_pb_at_one + n*log_w0)
    u = np.maximum(0., b/n)
    for _ in range(20):
        gap = np.logaddexp(-u, b-n*u)
        if np.max(np.abs(gap)) <= 2.e-14:
            return np.exp(log_w0 + u/h)
        u += gap/(n + (1.-n)*np.exp(-u-gap))
    raise ValueError('Pooled CES wage index did not converge')


def resources(r, s, Q, f, P):
    """Return nine original-unit allocations for child s and its eight successors.

    V is the marginal product in value units of an eligible contract delivery.
    It equals marginal flexible acquisition cost at an interior optimum. It
    does not replace any contract settlement. Zero flexible receipts require
    a separate inequality. No budgets or production constraints are imposed.
    """
    require(isinstance(s, (int, np.integer)) and 0 <= s < 8, 'First child address')
    Q, f, P = map(np.asarray, (Q, f, P))
    require(all(v.shape == (9,) and np.isrealobj(v) and np.isfinite(v).all()
                and (v > 0.).all() for v in (Q, f, P)), 'Nine positive interior levels')
    Q, f, P = (v.astype(float, copy=False) for v in (Q, f, P))

    def path(key):
        first, second = np.asarray(r[key+'1']), np.asarray(r[key+'2'])
        require(first.shape == (8,) and second.shape == (8, 8), 'Single-parent layers')
        return np.concatenate((first[s:s+1], second[s]))

    omega, L = path('omega'), path('picked')
    n, spot, contract = r['alpha_n'], r['alpha_s'], r['alpha_c']
    a, h = spot+contract, r['epsilon']-1.
    chi, eta, gamma = r['chi'], r['eta'], r['gamma'][0]
    require(0. < n < 1. and min(spot, contract, h, r['A'], r['a0'], r['al'], chi, eta, gamma) > 0.
            and min(r['flex_k'], r['flex_star']) >= 0. and np.isfinite(L).all()
            and np.all((L > 0.) & (omega > 0.) & (omega < 1.)), 'CES and labor domain')

    G = f + L
    price = P + r['flex_k']*np.maximum(f-r['flex_star'], 0.)
    sales = price*G/a
    # Y_B = scale*N_B**n. The flexible FOC sets sales, labor demand sets
    # N_B = n*sales/w and hence p_B(w) = p_B(1)*w**n.
    scale = r['A']*(spot/a)**spot*(contract/a)**contract*G**a
    log_pb_at_one = (1.-n)*np.log(sales) - n*np.log(n) - np.log(scale)
    wage = _wage(n, h, omega, r['a0'], log_pb_at_one)
    nd = n*sales/wage
    yb = scale*nd**n
    pb = sales/yb
    output = yb*pb**r['epsilon']/omega
    basic = (1.-omega)*(wage/r['a0'])**(-r['epsilon'])*output
    labor = nd + basic/r['a0'] + Q/r['al']
    worker = (wage/(chi*labor**eta))**(1./gamma)
    result = dict(wage=wage, output=output, worker=worker, V=a*sales/G, sales=sales, yb=yb)
    require(all(v.shape == (9,) and np.isfinite(v).all() and np.all(v > 0.)
                for v in result.values()), 'Positive finite interior allocations')
    return result
