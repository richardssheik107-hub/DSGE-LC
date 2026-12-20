"""Re-express the solved operating Taylor polynomial in consumption ratios.

Adapted from batch_ratios.py with a separate algebra instance, four additional state
coordinates and no fitted corrections. Apply three settlement substitutions
to all states identically. No sample information enters this rule.
"""
import numpy as np

from . import operating_jets as jets
from .record import require

js = jets.js
INDEX = js.DIM-1
BLOCKS = (0,2,4,6)
POWERS = (1,3,5)
OWNERS = (8,9,10)


def coefficient(stack, row, n, k):
    """Extract the coefficient of risk power k as a state polynomial through degree n."""
    out = js.Series.constant(n, 0.0)
    for h in range(n + 1):
        degree = h + k
        if not 0 < degree <= len(stack):
            continue
        cols = np.flatnonzero((js.indices(h) != INDEX).all(axis=1))
        loc = js.addresses(h, k)[cols, -1] if k else cols
        out.v[js.block(h)][cols] = stack[degree - 1][row, loc]
    return out


def pack(arr, n):
    """Homogenize lower state degrees with a dummy final coordinate evaluated at one."""
    y = np.zeros(len(js.indices(n)))
    for h in range(arr.order + 1):
        y[js.addresses(h, n - h)[:, -1]] += arr.v[js.block(h)]
    return y


def denominator(m, n, k):
    value = js.Series.constant(n, 1.0)
    if k:
        for row in OWNERS:
            value = value * (1 + coefficient(m.real, row, n, 0))
        value = value ** POWERS[k // 2 - 1]
    return value


def numerators(m):
    require(len(m.real) == 7 and len(m.hedges) == 6 and INDEX == 17, "Only the declared S7 format")
    tables = []
    check = 0.0
    parity = 0.0
    for k in BLOCKS:
        rows = []
        for stack in (m.real, m.hedges):
            n = len(stack) - k
            D = denominator(m, n, k)
            inv = D ** (-1)
            for i in range(stack[0].shape[0]):
                u = coefficient(stack, i, n, k)
                b = u * D
                check = max(check, float(np.max(abs((b * inv - u).v))))
                rows.append(pack(b, len(m.real) - k))
        tables.append(np.array(rows))
    for stack in (m.real, m.hedges):
        for d, a in enumerate(stack, 1):
            mask = (js.indices(d) == INDEX).sum(axis=1) % 2 == 1
            parity = max(parity, float(np.max(abs(a[:, mask]))))
    require(check < 1e-13 and parity < 1e-13, "Series mismatch or material odd risk term")
    return tables, {"coefficient_gap": check, "odd_risk_max": parity}


def evaluate_table(z, matrix, n):
    return jets.eval_matrix(z, matrix, n) if n >= 2 else z @ matrix.T


class Frozen:
    def __init__(self, m, rational):
        self.m = m
        self.rational = rational
        if rational:
            self.tables, self.meta = numerators(m)
            self.price_only = self.tables[0][[4,*OWNERS]]
            for a in self.tables:
                a.setflags(write=False)
        else:
            self.meta = {}
        self.dim = m.dim
        self.base = m.base
        self.widths = m.widths
        self.k0 = m.k0
        self.p = m.p
        self.hslice, self.findex = m.hslice, m.findex
        self.positive_anchor = m.positive_anchor
        self.npositive = m.npositive
        self.c0 = m.c0

    def evaluate(self, z, only_price=False):
        if not self.rational:
            obj = self.m.prepared[4:5] if only_price else self.m.prepared
            return evaluate_table(z, obj, len(self.m.real))
        det = evaluate_table(z, self.price_only if only_price else self.tables[0], 7)
        levels = 1 + (det[:, 1:] if only_price else det[:, OWNERS])
        require(np.min(levels) > 0, "Nonpositive denominator consumption")
        d = levels.prod(axis=1, keepdims=True)
        idx = slice(4, 5) if only_price else slice(None)
        output = det[:, :1].copy() if only_price else det
        for j, u in enumerate(POWERS, 1):
            output += evaluate_table(z, self.tables[j][idx], 7 - 2 * j) / d**u
        return output

    def __call__(self, x):
        # Slack collateral is irrelevant to the compressed polynomial only.
        # Recover each of the 16 actual states and audit the actual constraints.
        x = np.atleast_2d(x)
        step = 2 if (len(x)%2==0 and np.array_equal(x[::2,:3],x[1::2,:3]) and
                     np.array_equal(x[::2,4:],x[1::2,4:])) else 1
        pieces = [self.adjusted(x[j:j+32*step:step]) for j in range(0,len(x),32*step)]
        y,h,err = [np.repeat(np.vstack(v),step,axis=0) for v in zip(*pieces,strict=True)]
        a = self.m.recover(x,y,h)
        a['settlement_error'] = abs(err).max(axis=1)
        return a

    def adjusted(self, x):
        z = np.ones((len(x), self.dim), dtype=x.dtype)
        z[:, :-1] = ((x - self.base) / self.widths)[:, jets.KEEP]
        ke = x[:, 6] + x[:, 9:11] @ self.p.ramp_weights
        z[:, 5] = self.k0 * (1 - self.k0 / ke) / self.widths[6]
        w = self.widths[12:14]
        orig = z[:, 11:13] + self.base[self.hslice] * (self.base[self.findex] - x[:, self.findex, None]) / w
        extra = (x[:, self.hslice] - self.base[self.hslice]) / w
        z[:, 11:13] = orig
        # Three settlement substitutions at each date.
        if np.any(extra):
            for _ in range(3):
                pr = self.c0.spot * (1 + self.evaluate(z, True)[:, 0])
                z[:, 11:13] = orig + extra * (pr - x[:, self.findex])[:, None]
        vals = self.evaluate(z)
        levels = self.positive_anchor * (1 + vals[:, : self.npositive])
        err = (z[:, 11:13] - orig - extra * (levels[:, 4] - x[:, self.findex])[:, None]) * w
        h2 = vals[:, self.npositive :] + self.base[self.hslice]
        return levels, np.column_stack([h2, -h2.sum(axis=1)]), err
