"""Finite multivariate Taylor algebra in ordinary monomials, with no numerical differencing."""

from functools import lru_cache
from itertools import combinations_with_replacement
from math import comb, factorial

import numpy as np
from scipy.sparse import csr_matrix

DIM = 14  # thirteen economic coordinates, one common risk amplitude

# Coefficients are in increasing degree and lexicographic combinations with
# replacement within a degree. There are no derivative factorials in Series.
# Every multiplication discards higher orders only, retaining cross terms.


@lru_cache(None)
def count(order):
    return comb(DIM + order, order)


@lru_cache(None)
def indices(order):
    if order == 0:
        return np.zeros((1, 0), dtype=int)
    return np.array(list(combinations_with_replacement(range(DIM), order)), dtype=int)


@lru_cache(None)
def digits(order):
    # One base-16 digit per coordinate. Only sums with total degree <= order are used.
    if not (0 <= order <= 10):
        raise ValueError(order)
    return np.sum(1 << (4 * indices(order)), axis=1)


def locate(table, keys):
    ii = table.argsort()
    at = ii[table[ii].searchsorted(keys)]
    if not np.array_equal(table[at], keys):
        raise ValueError("inexact polynomial addressing")
    return at.astype(np.int32)


@lru_cache(None)
def addresses(a, b):
    if a > b:
        return addresses(b, a).T
    return locate(digits(a + b), digits(a)[:, None] + digits(b))


@lru_cache(None)
def block(degree):
    return slice(count(degree - 1) if degree else 0, count(degree))


@lru_cache(None)
def stubs(degree):
    keys = indices(degree + 1)
    last = keys[:, -1]
    parent = locate(digits(degree), digits(degree + 1) - (1 << (4 * last)))
    return tuple((parent[last == j], np.flatnonzero(last == j)) for j in range(DIM))


class Series:
    __array_priority__ = 1000

    def __init__(self, order, values):
        self.order = order
        self.v = values

    @classmethod
    def constant(cls, n, c):
        a = np.zeros(count(n))
        a[0] = c
        return cls(n, a)

    def resize(self, n):
        if n <= self.order:
            return Series(n, self.v[: count(n)])
        a = Series.constant(n, 0.0)
        a.v[: len(self.v)] = self.v
        return a

    def __add__(self, x):
        if isinstance(x, Series):
            return Series(self.order, self.v + x.v)
        z = self.v.copy()
        z[0] += x
        return Series(self.order, z)

    __radd__ = __add__

    def __neg__(self):
        return Series(self.order, -self.v)

    def __sub__(self, x):
        return self + (-x)

    def __rsub__(self, x):
        return (-self) + x

    def __mul__(self, x):
        if not isinstance(x, Series):
            return Series(self.order, self.v * x)
        n = self.order
        if n != x.order:
            raise ValueError("truncation order mismatch")
        out = self.v * x.v[0] + x.v * self.v[0]
        out[0] = self.v[0] * x.v[0]
        same = self is x
        aa = [self.v[block(i)] for i in range(n + 1)]
        bb = aa if same else [x.v[block(i)] for i in range(n + 1)]
        for i, u in enumerate(aa[1:], 1):
            if not u.any():
                continue
            for j in range(i if same else 1, n + 1 - i):
                v = bb[j]
                if not v.any():
                    continue
                if i <= j:
                    prod = u[:, None] * v
                    address = addresses(i, j)
                else:
                    prod = v[:, None] * u
                    address = addresses(j, i)
                term = np.bincount(address.ravel(), prod.ravel())
                out[block(i + j)] += term * (2 if same and i != j else 1)
        return Series(n, out)

    __rmul__ = __mul__

    def compose_scalar(self, coeff):
        a = Series.constant(self.order, coeff[-1])
        x = self - self.v[0]
        for c in reversed(coeff[:-1]):
            a = a * x + c
        return a

    def __pow__(self, power):
        if power in (0, 1, 2, 3):
            return (
                Series.constant(self.order, 1.0)
                if power == 0
                else self
                if power == 1
                else self * self
                if power == 2
                else self * self * self
            )
        base = self.v[0]
        if base <= 0:
            raise ValueError("power requires interior expansion point")
        c = [base**power]
        for i in range(1, self.order + 1):
            c.append(c[-1] * (power + 1 - i) / (i * base))
        return self.compose_scalar(c)

    def __truediv__(self, x):
        return self * (x**-1 if isinstance(x, Series) else 1.0 / x)

    def __rtruediv__(self, x):
        return (self**-1) * x

    def exp(self):
        return self.compose_scalar([np.exp(self.v[0]) / factorial(i) for i in range(self.order + 1)])


def variables(n):
    return [Series(n, v) for v in np.eye(DIM + 1, count(n))[1:]]


def multiply_by(z, n):
    """Rectangular matrix taking order n-1 to n. z has zero constant."""
    rows, cols, values = [], [], []
    for j in range(1, n + 1):
        v = z[block(j)]
        nz = np.flatnonzero(v)
        if not len(nz):
            continue
        for i in range(n + 1 - j):
            dest = addresses(j, i)[nz]
            rows.append(dest.ravel() + block(i + j).start)
            cols.append(np.tile(np.arange(block(i).start, count(i), dtype=np.int32), len(nz)))
            values.append(np.repeat(v[nz], dest.shape[1]))
    shape = (count(n), count(n - 1))
    if not rows:
        return csr_matrix(shape)
    return csr_matrix((np.concatenate(values), (np.concatenate(rows), np.concatenate(cols))), shape=shape)


def compose(coefs, z, n):
    """Horner substitution into vector-valued polynomials with no constant.

    At prefix length k only degrees <= n-k can contribute. Multiplication by the
    final symbol of each prefix is a shared sparse linear operation on its suffix.
    """
    if len(z) != DIM or any(abs(v.v[0]) > 1e-11 for v in z):
        raise ValueError("composition requires centered arguments")
    width = len(coefs[0])
    prev = None
    for k in range(min(len(coefs), n), -1, -1):
        shape = (count(n - k), len(indices(k)), width)
        cur = np.zeros(shape)
        if k:
            cur[0] = coefs[k - 1].T
        if prev is not None:
            for i, (parent, child) in enumerate(stubs(k)):
                matrix = multiply_by(z[i].v, n - k)
                a = prev[:, child, :].reshape(prev.shape[0], -1)
                cur[:, parent, :] += (matrix @ a).reshape(shape[0], -1, width)
        prev = cur
    return [Series(n, np.ascontiguousarray(v)) for v in prev[:, 0, :].T]


@lru_cache(None)
def weight(n):
    return np.array(
        [factorial(n) / np.prod([factorial(j) for j in np.bincount(k) if j > 1]) for k in indices(n)]
    )


@lru_cache(None)
def rolling(order):
    # After a contraction the left indices are output variables and the right
    # indices are still input variables. Keep only sorted lists on each side.
    left = indices(order)
    return locate(digits(order - 1), digits(order) - (1 << (4 * left[:, -1]))), left[:, -1]


def transform(a, t, n):
    """Substitute linear t without allocating a full rank-n tensor."""
    b = (a / weight(n)).reshape(len(a), 1, -1)
    for step in range(n):
        k = n - step
        stack = addresses(1, k - 1)
        parent, axis = rolling(step + 1)
        # Work on contiguous small blocks to bound peak memory.
        out = np.empty((len(a), len(parent), stack.shape[1]))
        block_size = max(1, 3000000 // (len(a) * stack.size))
        for start in range(0, len(parent), block_size):
            section = slice(start, start + block_size)
            inputs = b[:, parent[section], :]
            coeff = t[:, axis[section]]
            out[:, section, :] = np.einsum("axij,ix->axj", inputs[:, :, stack], coeff, optimize=False)
        b = out
    return b[:, :, 0] * weight(n)


@lru_cache(None)
def shock_terms(n):
    terms = []
    for e in (2, 4, 6, 8):
        if e > n:
            break
        even = [j for j, key in enumerate(indices(e)) if max(key) < 3 and not (np.bincount(key) % 2).any()]
        target = addresses(e, n - e)[-1]
        columns = addresses(e, n - e)[even]
        terms.append((e, even, columns, target))
    return terms


def expected_extra(a, t, shock, n):
    """Average the innovation column analytically under independent symmetric signs."""
    q = np.zeros_like(a)
    for e, even, cols, dest in shock_terms(n):
        fac = weight(e)[even] * np.prod(shock[indices(e)[even]], axis=1)
        cross = (a / weight(n))[:, cols]
        low = np.einsum("aij,i->aj", cross, fac) * weight(n - e) * comb(n, e)
        q[:, dest] += transform(low, t, n - e)
    return q


def inverse(rhs, left, t, n):
    z = rhs.copy()
    for i in range(16):
        delta = transform(left @ z, t, n)
        z += delta
        if np.max(abs(delta)) < 1.0e-18:
            return z
        left = left @ left
        t = t @ t
    raise ArithmeticError("series failed to converge")


def solve(rhs, b, d, t, shock, n):
    """Solve by powers of the common shock scale.

    The centered transition preserves each power of the last coordinate.
    Innovations add only even powers. Factoring out s^k before the linear
    substitution greatly reduces storage for all positive k.
    """
    if not (np.array_equal(t[-1], np.eye(DIM)[-1]) and np.array_equal(t[:, -1], t[-1])):
        raise ValueError("common scale must be a separate identity coordinate")
    left = -np.linalg.solve(b, d)
    value = -np.linalg.solve(b, rhs)
    y = np.zeros_like(value)
    source = value.copy()
    for k in range(0, n + 1, 2):
        # At step k only terms divisible by s^k remain in source.
        cols = addresses(k, n - k)[-1]
        v = inverse(source[:, cols], left, t, n - k)
        y[:, cols] += v
        if k + 2 <= n:
            source = np.zeros_like(value)
            source[:, cols] = left @ expected_extra(v, t, shock, n - k)
    err = y - value - left @ (transform(y, t, n) + expected_extra(y, t, shock, n))
    return y, float(np.max(abs(err)))
