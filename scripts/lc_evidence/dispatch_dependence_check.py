"""#811. Independent Euclidean score components from two dated distance blocks."""
import numpy as np


# Four upper-triangle parent pairs need at most 4 * 64**3 float64 distances.
_PAIR_BLOCK = 4


def _squared(a, b):
    delta = a - b
    return np.einsum("...d,...d->...", delta, delta)


def _combine(first, last, independent):
    """Squared distances, paired by branch or crossed within each parent."""
    if independent:
        return first.reshape(-1, 64, 1, 1) + last[:, None, :, :]
    # The last innovation varies fastest in both endpoint indices.
    return first[:, :, None, :, None] + last.reshape(-1, 8, 8, 8, 8)


def verify_energy(x, y, independent):
    """Return E||X-y|| and E||X-X'||/2 for a single equally weighted window.

    Each X independently selects a parent. In the product comparator only,
    its two dated blocks are conditionally independent given that same parent.
    The endpoint is already on the common base; do not difference it again.
    """
    x, y = np.asarray(x), np.asarray(y)
    if (x.ndim != 5 or not 1 <= len(x) <= 64 or x.shape[1:4] != (8, 8, 2)
            or x.shape[4] not in (1, 2, 4) or y.shape != x.shape[3:]):
        raise ValueError("Expected (parents,8,8,2,d) and (2,d) with d=1,2,4")
    if not isinstance(independent, (bool, np.bool_)):
        raise TypeError("independent must be boolean")
    if any(a.dtype.kind not in "fiu" or not np.isfinite(a).all() for a in (x, y)):
        raise ValueError("Expected finite real inputs")
    if not np.all(x[:, :, :, 0] == x[:, :, :1, 0]):
        raise ValueError("First outcome depends on the second innovation")

    x, y = x.astype(np.float64, copy=False), y.astype(np.float64, copy=False)
    n, d = len(x), x.shape[-1]
    first = x[:, :, 0, 0, :]
    last = x[:, :, :, 1, :].reshape(n, 64, d)
    with np.errstate(over="raise", invalid="raise"):
        a, b = _squared(first, y[0]), _squared(last, y[1])
        observed = a[:, :, None] + (b[:, None, :] if independent else b.reshape(n, 8, 8))
        distance = np.sqrt(observed).mean()

        # The diagonal includes repetitions. Distinct parent pairs contribute
        # twice, once for each order of the independent copies X and X'.
        left, right = np.triu_indices(n)
        sums = np.empty(len(left))
        for start in range(0, len(left), _PAIR_BLOCK):
            s = slice(start, start + _PAIR_BLOCK)
            i, j = left[s], right[s]
            f = _squared(first[i, :, None], first[j, None, :])
            g = _squared(last[i, :, None], last[j, None, :])
            block = _combine(f, g, independent)
            np.sqrt(block, out=block)
            sums[s] = block.reshape(len(i), -1).mean(axis=1)
            del block
        half = np.sum(sums * np.where(left == right, 0.5, 1.0)) / (n * n)
    return np.array([distance, half])
