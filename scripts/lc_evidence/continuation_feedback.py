"""Check a simultaneous parent step on a frozen active set.

This is a diagnostic of the direction only. The model-specific original
rows, eligibility constraints and all descendant controls must be replayed
after changing any inherited quantity. Input arrays carry no probabilities;
the supplied parent equation evaluator is responsible for expectations.
"""

import numpy as np


def _array(x):
    a = np.asarray(x, dtype=float)
    if not np.isfinite(a).all():
        raise ValueError("non-finite block")
    return a


def propagate(control, affine, feedback, old_state, new_state, alpha):
    """Transfer a subtree correction, using actual nonlinear state changes."""
    u, g, H, x, y = map(_array, (control, affine, feedback, old_state, new_state))
    if (
        not 0 < alpha <= 1
        or u.ndim != 2
        or u.shape != g.shape
        or x.ndim != 2
        or x.shape != y.shape
        or x.shape[0] != u.shape[0]
        or H.shape != (*u.shape, x.shape[1])
    ):
        raise ValueError("incompatible controls, states or feedback")
    return u + alpha * g + np.einsum("ijk,ik->ij", H, y - x)


def parent_direction(parent, children, affine, feedback, advance, rows):
    """Differentiate active-equation rows allowing all child decisions to move.

    advance takes a batch of parent controls and returns [batch,child,state].
    rows takes that batch, those child states and a batch of child controls,
    and returns [batch,n_controls]. Both callbacks must be complex-step safe
    on the chosen active set. Do not apply this to a nonsmooth projection.
    """
    v, u, g, H = map(_array, (parent, children, affine, feedback))
    if (
        v.ndim != 1
        or u.ndim != 2
        or u.shape != g.shape
        or H.ndim != 3
        or H.shape[:2] != u.shape
    ):
        raise ValueError("incompatible response block")
    n = len(v)
    eps = 1e-25
    V = v + 1j * eps * np.eye(n + 1, n)
    X = advance(V)
    if X.shape != (n + 1, len(u), H.shape[2]) or not np.iscomplexobj(X):
        raise ValueError("state response lost")
    x = advance(v[None, :])[0]
    W = u + np.einsum("ijk,bik->bij", H, X - x)
    W[-1] += 1j * eps * g
    r = rows(V, X, W)
    if r.shape != (n + 1, n) or not np.iscomplexobj(r) or not np.isfinite(r).all():
        raise ValueError("invalid equation block")
    A = r[:n].imag.T / eps
    b = r[-1].real + r[-1].imag / eps
    step = np.linalg.solve(A, -b)
    if not np.isfinite(step).all() or np.max(abs(A @ step + b)) > 1e-10:
        raise ArithmeticError("unverified direction")
    return step, A, b
