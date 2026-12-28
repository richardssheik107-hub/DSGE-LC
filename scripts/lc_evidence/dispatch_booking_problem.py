"""#703. Book one month's flexible pickup quantity at its parent node."""

from itertools import product
from pathlib import Path

import numpy as np

from . import live_tree, live_continuation
from . import dispatch_model, dispatch_booking_cost, dispatch_booking_schur
from .record import require


FILES = list(dict.fromkeys([*dispatch_model.FILES, *live_continuation.FILES,
                            *dispatch_booking_cost.FILES, *dispatch_booking_schur.FILES,
                            Path(__file__).resolve()]))
K, DEPTH = live_tree.K, 4
SIGNS = np.array(list(product((-1., 1.), repeat=4)))


def _real(a, shape):
    return (isinstance(a, np.ndarray) and a.shape == shape and a.dtype.kind in 'fiu'
            and np.isfinite(a).all())


def _positive(a):
    return np.isfinite(a).all() and (np.asarray(a).real > 0.).all()


class Booking:
    """The signed D tree with one extra posting control and one inherited state."""

    measure = live_continuation.Continuation.measure
    eliminate = dispatch_booking_schur.eliminate
    trial = dispatch_booking_schur.trial

    def __init__(self, t, x, v, j):
        require(type(j) is int and j in (1, 2) and len(x) == len(v) == DEPTH+1,
                'Complete original four-step tree and a registered target layer')
        for layer, (state, control) in enumerate(zip(x, v, strict=True)):
            require(_real(state, (K**layer, 27)) and _real(control, (K**layer, 32)),
                    'Original finite state and control layers')
        m = t.m
        require((t.ns, t.nu, t.lam) == (27, 32, 1.) and t.clock is m and not t.extra
                and m.e == m.late == .25 and m.carry and m.storage
                and m.pickup_r == .09375 and m.flex_k == m.u and m.title_excluded == 0.
                and _positive([m.qref, m.pref, m.u]), 'Original full BOTH dispatch context')
        require(np.array_equal(m.eps, SIGNS) and np.array_equal(m.prob, np.full(2*K, 1./(2*K)))
                and np.array_equal(t.prob, np.full(K, 1./K)), 'Original ordered signed shocks')

        self.inner, self.m, self.j = t, m, j
        self.adjust, self.id, self.lam = t.adjust, t.id, t.lam
        self.start = x[0].copy()
        self.seed = [u.copy() for u in v]
        original = t.allocation(x[j], v[j])['ds']
        require(_real(original, (K**j,)) and _positive(original), 'Positive original target pickups')
        booked = original.reshape(-1, K).mean(axis=1)
        self.seed[j-1] = np.column_stack((self.seed[j-1], booked/m.qref))
        self.residual = t.residual
        self.trace = []

    def allocation(self, x, v):
        n = len(x)
        require((x.shape, v.shape) in (((n, 27), (n, 32)), ((n, 27), (n, 33)), ((n, 28), (n, 32))),
                'Original, posting, or delivery coordinates')
        if x.shape[1] == 28:
            booking = x[:, 27]
            require(_positive(booking), 'Strictly positive inherited booking')
            with dispatch_booking_cost.installed(self.inner, booking):
                z = self.inner.allocation(x[:, :27], v)
            require(_positive(z['flex_price']), 'Strictly positive delivery flex price')
            return z
        z = self.inner.allocation(x, v[:, :32])
        if v.shape[1] == 33:
            booking = self.m.qref*v[:, 32]
            require(_positive(booking), 'Strictly positive posted booking')
            return dict(z, booking=booking)
        return z

    def move(self, x, z):
        state = x[:, :27].astype(np.result_type(x, z['ds']), copy=False)
        y = self.inner.move(state, z)
        if 'booking' in z:
            booking = np.broadcast_to(z['booking'][:, None, None], (len(x), K, 1))
            return np.concatenate((y, booking), axis=2)
        return y

    def equations(self, x, z, children, scaled):
        base = self.inner.equations(x[:, :27], z, children, scaled)
        if 'booking' not in z:
            return base
        p = self.m.p
        current = z['consumption'][:, 2]
        future = children['consumption'][:, 2].reshape(len(x), K)
        require(_positive(current) and _positive(future), 'Positive downstream consumption for booking')
        discount = p.beta*(future/current[:, None])**(-p.gamma[2])
        gap = z['booking'][:, None] - children['ds'].reshape(len(x), K)
        raw = (discount*(self.m.u*gap)) @ self.inner.prob
        return np.column_stack((base, raw/(self.m.pref if scaled else 1.)))

    def init(self, depth, prior):
        require(depth == DEPTH and len(prior) == DEPTH+1, 'Rebuild the full original horizon')
        x, v = [self.start.copy()], list(prior)
        for layer, control in enumerate(v):
            n = K**layer
            require(_real(control, (n, 32+int(layer == self.j-1))), 'Only the target parent posts a booking')
            if layer < depth:
                y = self.move(x[layer], self.allocation(x[layer], control))
                width = 27+int(layer+1 == self.j)
                require(_real(y, (n, K, width)), 'Complete finite successors')
                x.append(y.reshape(-1, width))
        return x, v

    def correct(self):
        """Correct the original four-step seed and retain the standard trace."""
        return live_continuation.Continuation.correct(self, DEPTH, self.seed)
