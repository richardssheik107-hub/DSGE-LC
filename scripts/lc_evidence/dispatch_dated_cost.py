"""#699. One dated change to the reference output in the adjustment bill."""
from contextlib import contextmanager
from math import isfinite
from numbers import Real
from pathlib import Path

import numpy as np

from . import dispatch_model, live_cap
from .record import require


FILES = list(dict.fromkeys([*dispatch_model.FILES, *live_cap.FILES, Path(__file__).resolve()]))
_MARKER = '_dated_output_adjustment'


def _ratio(value):
    require(isinstance(value, Real) and not isinstance(value, (bool, np.bool_))
            and isfinite(value) and value > 0., 'Positive finite production reference ratio')
    return float(value)


def bill(t, x, z, ratio):
    """Increment to the target layer's real production adjustment cost."""
    r = _ratio(ratio)
    state, q = np.asarray(x), np.asarray(z['q'])
    require(state.ndim == 2 and state.shape == (q.size, 27) and q.ndim == 1
            and len(q) > 0, 'One original state and output per row')
    if r == 1.:
        return np.zeros_like(q, dtype=np.result_type(state, q, float))
    prior = state[:, 4]
    shift = (r-1.)*prior
    return .5*t.m.p.adjustment_q*shift*(shift-2.*(q-prior))


def schedule(ratio):
    """Return a per-layer context manager for an already installed BOTH tree.

    Use the child's layer for its allocation and the parent's layer for the
    parent conditions. The stock/wealth transition consumes the resulting
    allocation directly.
    """
    r = _ratio(ratio)

    @contextmanager
    def install(t, layer, j):
        require(type(layer) is int and layer >= 0 and type(j) is int and j >= 0,
                'Nonnegative integer evaluation and target layers')
        m = t.m
        methods = vars(m)
        require(_MARKER not in methods, 'Dated production cost contexts cannot nest')
        require(t.clock is m and (m.ns, m.nu, t.nu) == (27, 26, 32)
                and 'recover' in methods and 'conditions' in methods
                and m.pickup_r == .5*m.e*(1.-m.late)
                and m.flex_k == m.u and m.title_excluded == 0.,
                'Install the original BOTH arm first')
        if r == 1. or layer not in (j-1, j):
            yield t
            return

        recover, conditions = m.recover, m.conditions
        marginal = m.p.adjustment_q*(r-1.)

        def produce(x, *args, **kwargs):
            z = recover(x, *args, **kwargs)
            cost = bill(t, x, z, r)
            payment = cost/z['bond_price']
            z['cq'] += cost
            z['raw_bond_sum'] -= payment
            z['next_bonds'][:, 1] -= payment
            z['next_bonds'][:, 3] += payment
            return z

        def evaluate(x, a, f, scaled=True, probabilities=None):
            val = conditions(x, a, f, scaled, probabilities)
            if layer == j:
                change = marginal*x[:, 4]
            else:
                # The future cost derivative includes the ratio on the
                # inherited argument Q_t as well as inside its deviation.
                p = m.p
                prob = m.prob if probabilities is None else probabilities
                sdf = p.beta*(f['consumption'][:, :, 1]/a['consumption'][:, None, 1])**(-p.gamma[1])
                gap = f['q']-(r+1.)*a['q'][:, None]
                change = marginal*np.einsum('k,nk->n', prob, sdf*gap)
            val.reshape(len(x), m.nu)[:, 3] += change/(m.c0.spot if scaled else 1.)
            return val

        try:
            methods[_MARKER] = True
            if layer == j:
                m.recover = produce
            m.conditions = evaluate
            yield t
        finally:
            m.recover, m.conditions = recover, conditions
            methods.pop(_MARKER)

    return install
