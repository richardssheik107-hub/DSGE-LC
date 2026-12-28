"""#666. Restore the original #607 problem at a frozen announced target."""
from pathlib import Path

from . import dispatch_advance_schur as advance, dispatch_model, live_continuation
from .record import require


FILES = list(dict.fromkeys([*advance.FILES, *dispatch_model.FILES, *live_continuation.FILES,
                            Path(__file__).resolve()]))


class Revoke:
    """Re-solve the original continuation at every inherited #664 target state."""

    correct = live_continuation.Continuation.correct

    def __init__(self, t, X, V, j, lower):
        self.j = j
        advance._layout(self, X, V)
        require((t.ns, t.nu, t.lam) == (27, 32, 1.)
                and t.clock is t.m and t.m.pickup_r == .09375
                and t.m.e == t.m.late == .25, 'Original BOTH continuation')
        require(advance.rect._array(lower, X[j].shape), 'One signed lower state per target root')

        self.inner, self.m = t, t.m
        self.id, self.lam = t.id, t.lam
        self.start, self.lower = X[j].copy(), lower.copy()
        self.seed = [V[j][:, :32].copy(), *(v.copy() for v in V[j+1:])]
        self.trace = []

        self.allocation, self.move = t.allocation, t.move
        self.equations, self.residual = t.equations, t.residual
        self.measure, self.eliminate, self.trial = t.measure, t.eliminate, t.trial

    def init(self, depth, prior):
        """Rebuild states from the target, preserving the original terminal date."""
        require(depth == advance.DEPTH-self.j and len(prior) == depth+1,
                'Hold the original terminal date fixed')
        x, v = [self.start.copy()], list(prior)
        for i, control in enumerate(v):
            n = 8**(self.j+i)
            require(advance.rect._array(control, (n, 32)), f'Complete original controls at layer {i}')
            if i < depth:
                state = self.move(x[i], self.allocation(x[i], control))
                require(advance.rect._array(state, (n, 8, 27)), f'Original successors at layer {i}')
                x.append(state.reshape(8*n, 27))
        return x, v
