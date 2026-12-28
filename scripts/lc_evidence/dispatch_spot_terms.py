"""#672. Level terms of the producer's raw production condition."""
from pathlib import Path

import numpy as np

from . import dispatch_model, live_tree
from .record import require


FILES = list(dict.fromkeys([*dispatch_model.FILES, *live_tree.FILES, Path(__file__).resolve()]))
TOL = 1.e-8
NAMES = ('wage', 'material', 'processing', 'order', 'congestion',
         'plan', 'adjust_current', 'adjust_next')


def _real(value, shape, label):
    a = np.asarray(value)
    require(a.shape == shape and a.dtype.kind in 'fiu' and np.isfinite(a).all(),
            f'Complete finite real {label}')
    return a.astype(float, copy=False)


def terms(m, x, z, f):
    """Resolve raw row 3 into its economic level terms on eight equal branches.

    This applies to the registered BOTH allocations with or without an option.
    When evaluating repayment, supply the original 27 state coordinates and
    the allocation already incorporating the physical backlog. Future rows
    are flat in parent-major order. The returned terms are in spot-price units.
    """
    state = np.asarray(x)
    require(state.ndim == 2 and len(state) > 0, 'Nonempty dynamic production states')
    n, k = len(state), live_tree.K
    state = _real(state, (n, 27), 'states')
    p = m.p
    prior = _real(z['consumption'], (n, 4), 'current consumption')[:, 1]
    future = _real(f['consumption'], (n*k, 4), 'future consumption')[:, 1].reshape(n, k)
    next_q = _real(f['q'], (n*k,), 'future production').reshape(n, k)
    q, spot, w, toll, rush, marginal = (
        _real(z[key], (n,), key) for key in ('q', 'spot', 'w', 'toll', 'U', 'delta_MC'))

    capacity = state[:, 6] + state[:, 9:11] @ p.ramp_weights
    require(min(prior.min(), future.min(), capacity.min(), p.al, p.beta) > 0.
            and (q > 0.).all() and (next_q > 0.).all(),
            'Positive producer consumption, capacity, productivity and production')
    with np.errstate(all='raise', under='ignore'):
        discount = p.beta*(future/prior[:, None])**(-p.gamma[1])
        result = dict(
            wage=w/p.al,
            material=p.m_bar*np.exp(state[:, 1]),
            processing=p.alpha_q*(q/capacity)**p.nu_q+marginal,
            # The invoice spread cancels from the Q derivative at fixed toll.
            order=-m.theta*m.xi*(toll-m.theta*q),
            congestion=m.share*rush,
            plan=m.k*(q-state[:, 17]),
            adjust_current=p.adjustment_q*(q-state[:, 4]),
            adjust_next=-(discount*(p.adjustment_q*(next_q-q[:, None]))).mean(1),
        )
        require(all(np.isfinite(a).all() for a in result.values())
                and np.max(np.abs(spot-sum(result.values()))) <= TOL,
                'Raw production price identity exceeds tolerance')
    return result
