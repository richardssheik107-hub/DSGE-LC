"""The price-dependent settlement change is part of this rule at every date."""

from functools import lru_cache

import numpy as np
import taylor_algebra as js
from higher_order import params, require

from model.dsge.local_projection import LocalProjection

KEEP = np.r_[0:3, 4:14]


@lru_cache(None)
def joined(n):
    left = n // 2
    keys = js.indices(n)

    def group(k, part):
        sub = js.indices(k)
        return sub, js.locate(js.digits(k), np.sum(1 << (4 * part), axis=1))

    return group(left, keys[:, :left]), group(n - left, keys[:, left:])


def monomial(z, keys):
    a = z[:, keys[:, 0]]
    for i in range(1, keys.shape[1]):
        a *= z[:, keys[:, i]]
    return a


def eval_matrix(z, table, n):
    (u, ix), (v, iy) = joined(n)
    f = monomial(z, u)
    g = monomial(z, v)
    terms = f[:, ix]
    terms *= g[:, iy]
    return terms @ table.T


class Settled(LocalProjection):
    """Full state used for all budgets, production, domain and collateral tests.

    In the local slack regime the collateral shock has no direct control effect.
    The compressed input is (three other shocks, Q-, C-, inverse effective
    capacity, two construction stocks, two ramps, three adjusted bonds, scale).
    No price or wealth is fixed to the deterministic center in the accounts.
    """

    def __init__(self, scale, base, widths, real, hedges):
        super().__init__(params(scale))
        self.base, self.widths = base, widths
        self.real, self.hedges = real, hedges
        self.dim = js.DIM
        self.k0 = self.base[6] + self.base[9:11] @ self.p.ramp_weights
        self.prepared = None

    def prepare(self):
        n = len(self.real)
        mat = np.zeros((self.nu, len(js.indices(n))))
        for stack, i in ((self.real, 0), (self.hedges, self.npositive)):
            for k, b in enumerate(stack, 1):
                # s=1 on evaluation; multiplying by s^(n-k) preserves every term.
                cols = js.addresses(k, n - k)[:, -1]
                mat[i : i + len(b), cols] += b
        mat.setflags(write=False)
        self.prepared = mat

    def export(self, path):
        fields = {f"y{j}": v for j, v in enumerate(self.real, 1)}
        fields.update({f"h{j}": v for j, v in enumerate(self.hedges, 1)})
        with path.open("xb") as file:
            np.savez_compressed(file, scale=self.risk_scale, base=self.base, widths=self.widths, **fields)

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as f:

            def stack(k):
                return [f[k + str(i)] for i in range(1, 10) if k + str(i) in f]

            m = cls(float(f["scale"]), f["base"], f["widths"], stack("y"), stack("h"))
        require(len(m.hedges) == len(m.real) - 1 and len(m.real) >= 2, "missing portfolio or controls")
        require(m.widths.shape == m.base.shape == (m.ns,) and np.all(m.widths > 0.0), "state scaling")
        for mats, k in ((m.real, m.npositive), (m.hedges, 2)):
            for j, a in enumerate(mats, 1):
                require(a.shape == (k, len(js.indices(j))), "coefficient dimensions")
        for a in [m.base, m.widths, *m.real, *m.hedges]:
            require(np.isfinite(a).all(), "invalid coefficient")
            a.setflags(write=False)
        m.prepare()
        return m

    def adjusted(self, x):
        if self.prepared is None:
            self.prepare()
        n = len(self.real)
        z = np.ones((len(x), self.dim), dtype=x.dtype)
        z[:, :-1] = ((x - self.base) / self.widths)[:, KEEP]
        ke = x[:, 6] + x[:, 9:11] @ self.p.ramp_weights
        z[:, 5] = self.k0 * (1 - self.k0 / ke) / self.widths[6]
        # Replace the old positions by H and old F by F0 only in policy coordinates.
        # b* + H(P-F0) = b + h_old(P-F_old) for each owner, including the clearing F.
        w = self.widths[12:14]
        orig = z[:, 11:13] + self.base[self.hslice] * (self.base[self.findex] - x[:, self.findex, None]) / w
        extra = (x[:, self.hslice] - self.base[self.hslice]) / w
        z[:, 11:13] = orig
        if np.any(extra):
            for _ in range(2):
                p = self.c0.spot * (1 + eval_matrix(z, self.prepared[4:5], n)[:, 0])
                z[:, 11:13] = orig + extra * (p - x[:, self.findex])[:, None]
        vals = eval_matrix(z, self.prepared, n)
        levels = self.positive_anchor * (1 + vals[:, : self.npositive])
        err = (z[:, 11:13] - orig - extra * (levels[:, 4] - x[:, self.findex])[:, None]) * w
        h2 = vals[:, self.npositive :] + self.base[self.hslice]
        h = np.column_stack([h2, -h2.sum(axis=1)])
        return levels, h, err

    def controls(self, flat, states):
        x = np.atleast_2d(states)
        levels, h, err = self.adjusted(x)
        out = self.recover(x, levels, h)
        out["settlement_error"] = np.max(abs(err), axis=1)
        return out
