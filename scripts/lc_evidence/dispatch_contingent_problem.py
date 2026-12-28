"""#689. Precommit a pair of production targets before the selected sign."""
from itertools import product
from pathlib import Path

import numpy as np

from . import dispatch_model, live_continuation, live_tree
from .record import ROOT, read, require


REG = ROOT/'references/lc_evidence_dispatch_contingent_20261228.json'
PLAN = read(REG)
K, DEPTH = live_tree.K, 4
FILES = list(dict.fromkeys([*dispatch_model.FILES, *live_continuation.FILES,
                            REG, Path(__file__).with_name('dispatch_contingent_schur.py').resolve(),
                            Path(__file__).resolve()]))
SIGNS = np.array(list(product((-1., 1.), repeat=4)))


def _real(a, shape):
    return (isinstance(a, np.ndarray) and a.shape == shape and a.dtype.kind in 'fiu'
            and np.isfinite(a).all())


class Contingent:
    """Use a single midpoint and signed half-difference on layer j-1."""

    correct = live_continuation.Continuation.correct
    measure = live_continuation.Continuation.measure

    def __init__(self, t, x, v, j, arm):
        require(PLAN['id'] == 689 and PLAN['depth'] == DEPTH and PLAN['rule'] == 'i1_near'
                and PLAN['arm'] == 'both' and PLAN['arms'] == {'demand': 0, 'material': 1}
                and arm in PLAN['arms'] and type(j) is int and j in (1, 2),
                'Registered contingent sign and target clock')
        require(len(x) == len(v) == DEPTH+1, 'Complete original four-step tree')
        for layer, (state, policy) in enumerate(zip(x, v, strict=True)):
            require(_real(state, (K**layer, 27)) and _real(policy, (K**layer, 32)),
                    'Complete original state and control layers')

        m = t.m
        sigma = m.p.shock_scales[3]
        require((t.ix, t.mode, t.ns, t.nu, t.lam) == (1, 'near', 27, 32, 1.)
                and t.clock is m and not t.extra and m.e == m.late == .25
                and m.pickup_r == .09375 and m.flex_k == m.u and m.title_excluded == 0.
                and not hasattr(m, 'guard_rho') and np.isfinite([sigma, m.qref]).all()
                and min(sigma, m.qref) > 0., 'Original full BOTH dispatch context')
        require(np.array_equal(m.eps, SIGNS) and np.array_equal(m.prob, np.full(2*K, 1./(2*K)))
                and np.array_equal(t.prob, np.full(K, 1./K)), 'Original ordered signed shocks')

        self.inner, self.m = t, m
        self.j, self.arm, self.axis = j, arm, PLAN['arms'][arm]
        self.adjust, self.id, self.lam = t.adjust, t.id, t.lam
        self.start, self.lower = x[0].copy(), x[0].copy()
        self.lower[:, 3] -= 2.*sigma
        self.seed = [layer.copy() for layer in v]
        self.seed[j-1] = np.column_stack((v[j-1], np.zeros(len(v[j-1]))))
        self.residual = t.residual
        self.trace = []

    def allocation(self, x, v):
        n = len(x)
        require(x.shape == (n, 27) and v.shape in ((n, 32), (n, 33)),
                'Original state and only one optional control')
        z = self.inner.allocation(x, v[:, :32])
        if v.shape[1] == 32:
            return z
        menu = self.m.qref*v[:, 32]
        planned = z['planned']
        require(np.isfinite(menu).all() and np.isfinite(planned).all()
                and (planned.real > np.abs(menu.real)).all(), 'Two strictly positive plan targets')
        return dict(z, menu=menu)

    def move(self, x, z):
        if 'menu' not in z:
            return self.inner.move(x, z)
        menu = z['menu']
        # The original transition allocates its output from the input state dtype.
        state = x.astype(np.result_type(x, menu), copy=False)
        shifted = self.inner.move(state, z).copy()
        shifted[:, :, 17] = z['planned'][:, None] + menu[:, None]*SIGNS[1::2, self.axis]
        return shifted

    def equations(self, x, z, future, scaled, full=False):
        current = {k: v for k, v in z.items() if k != 'menu'} if 'menu' in z else z
        later = {k: v for k, v in future.items() if k != 'menu'} if 'menu' in future else future
        if full:
            halves = ({k: v[i::2] for k, v in later.items()} for i in (0, 1))
            low, high = (self.inner.equations(x, current, f, scaled) for f in halves)
            base = .5*(low+high)
        else:
            base = self.inner.equations(x, current, later, scaled)
        if 'menu' not in z:
            return base

        signs = SIGNS[:, self.axis] if full else SIGNS[1::2, self.axis]
        prob = self.m.prob if full else self.inner.prob
        n, width = len(x), len(signs)
        p = self.m.p
        consumption = later['consumption'][:, 1].reshape(n, width)
        discount = p.beta*(consumption/z['consumption'][:, None, 1])**(-p.gamma[1])
        target = z['planned'][:, None] + z['menu'][:, None]*signs
        gap = discount*(target-later['q'].reshape(n, width))
        negative, positive = (gap[:, use] @ (prob[use]/prob[use].sum())
                              for use in (signs < 0., signs > 0.))
        scale = self.m.qref if scaled else 1.
        output = np.column_stack((base, positive/scale))
        output[:, 18] = negative/scale
        return output

    def init(self, depth, prior):
        require(depth == DEPTH and len(prior) == DEPTH+1, 'Rebuild the full original horizon')
        x, v = [self.start.copy()], list(prior)
        for layer, policy in enumerate(v):
            n = K**layer
            require(_real(policy, (n, 33 if layer == self.j-1 else 32)),
                    'Only the registered parent posts a menu')
            if layer < depth:
                y = self.move(x[layer], self.allocation(x[layer], policy))
                require(_real(y, (n, K, 27)), 'Original finite successors')
                x.append(y.reshape(-1, 27))
        return x, v

    def eliminate(self, x, v):
        from . import dispatch_contingent_schur

        return dispatch_contingent_schur.eliminate(self, x, v)

    def trial(self, x, v, update, alpha):
        from . import dispatch_contingent_schur

        return dispatch_contingent_schur.trial(self, x, v, update, alpha)
