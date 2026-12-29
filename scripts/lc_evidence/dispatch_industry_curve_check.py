"""#868. Analytic derivatives of the two normalized #819/#828 marks."""
from pathlib import Path

import numpy as np

from .record import require


FILES = [Path(__file__).resolve()]
K = 8


def _mark(log_price, dlog_price, controls, direction, gamma, dgamma):
    """Return log value and tangent, normalizing at each physical parent."""
    c = controls[:, 10].reshape(-1, K)
    dc = direction[:, 10].reshape(-1, K)
    # The parent consumption, beta, equal probabilities and fixed anchors
    # cancel in the ratio. This cancellation also applies when gamma changes.
    log_weight = -gamma*c
    w = np.exp(log_weight-log_weight.max(axis=1, keepdims=True))
    pi = w/w.sum(axis=1, keepdims=True)
    score = -gamma*dc-dgamma*c
    dlog_pi = score-(pi*score).sum(axis=1, keepdims=True)

    price = log_price.reshape(-1, K)
    top = price.max(axis=1, keepdims=True)
    contribution = pi*np.exp(price-top)
    value = contribution.sum(axis=1)
    require(np.isfinite(value).all() and value.min() > 0., 'Positive normalized price')
    change = (contribution*(dlog_price.reshape(-1, K)+dlog_pi)).sum(axis=1)
    return top[:, 0]+np.log(value), change/value


def calc(t, x, v, j, dx, dv, name):
    """Derivatives of log(F'/H), log(H'/J), one row per #860 exit branch.

    The #735 directions are total derivatives of the solved controls. In D
    the near quote and financial consumption are fixed anchors times exp(v)
    at columns 5 and 10. States affect them through the supplied directions.
    Only gamma_F directly changes the functional of those controls.
    """
    require(j in (1, 2) and len(x) == len(v) == len(dx) == len(dv) == 5,
            'Original target layer and four-decision tree')
    require(np.array_equal(t.prob, np.full(K, 1./K)), 'Equal physical sign weights')
    for layer in (j, j+1):
        for a, width in ((x, 27), (v, 32), (dx, 27), (dv, 32)):
            z = a[layer]
            require(z.shape == (K**layer, width) and z.dtype.kind in 'fiu' and np.isfinite(z).all(),
                    'Finite real D states, controls and directions in original address order')
    gamma = float(t.m.p.gamma[3])
    require(np.isfinite(gamma) and gamma > 0., 'Positive financial risk aversion')
    dgamma = gamma if name == 'gamma_F' else 0.

    # The later mark H' uses the next dynamic near quote, never a terminal
    # quote. Its own derivative enters both the exit leg and the earlier J.
    child, delta = v[j+1], dv[j+1]
    far, dfar = _mark(child[:, 5], delta[:, 5], child, delta, gamma, dgamma)
    now, move = v[j], dv[j]
    legs = []
    for price, dprice in ((now[:, 5], move[:, 5]), (far, dfar)):
        _, dentry = _mark(price, dprice, now, move, gamma, dgamma)
        legs.append(dprice-np.repeat(dentry, K))
    out = np.column_stack(legs)
    require(out.shape == (K**j, 2) and np.isfinite(out).all(), 'Two real exit derivatives')
    return out
