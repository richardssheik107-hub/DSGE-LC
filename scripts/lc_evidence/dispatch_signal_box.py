"""#695. Minimum-length unit-box control for one scalar linear signal."""
from pathlib import Path

import numpy as np

from . import delivery_memory_box as box
from .record import require


FILES = [*box.FILES, Path(__file__).resolve()]


def choose(row, target):
    """Minimize the absolute signal error, then the Euclidean control norm."""
    values = np.asarray(row, dtype=object)
    require(values.shape == (2,), 'Expected exactly two real signal coefficients')
    a = tuple(box.real(value) for value in values)
    gap = box.real(target)
    reach = sum(map(abs, a))
    if not reach:
        return np.zeros(2)

    # The reachable signal is an interval. First solve on its nearest level
    # line, then intersect that line with the box if the projection is outside.
    level = min(reach, max(-reach, gap))
    norm2 = box.dot(a, a)
    u = [level*x/norm2 for x in a]
    i = 0 if abs(a[0]) >= abs(a[1]) else 1
    if abs(u[i]) > 1:
        j = 1-i
        u[i] = box.clip(u[i])
        u[j] = (level-a[i]*u[i])/a[j]
    return np.array(u, dtype=float)
