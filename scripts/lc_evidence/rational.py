"""A local rational re-expansion of the existing S7 Taylor coefficients.

At fixed non-risk state x, group each polynomial by the formal common shock
amplitude s^(2j). Let D be the product of deterministic relative consumption
polynomials for I, D and F. Replace each risk coefficient U_j by

    trunc_{N-2j}( D^(2j-1) U_j ) / D^(2j-1),  j=1,2,3.

The order is N=7 for real controls, 6 for positions. D(0)=1, so this changes
no coefficient through the previously solved total order. The odd exponents
are a numerical ansatz suggested by the inverse power in the consumption SDF.
They do not follow as restrictions from the economic equations. Denominators
must be positive. No clipping or point-specific policy adjustment is used.
"""

from importlib import import_module
from pathlib import Path

import numpy as np

from .disk import PROVENANCE, frozen, load_policy
from .record import (
    HERE,
    digest,
    fingerprints,
    private_directory,
    read,
    require,
    write_json,
)

js = import_module("taylor_algebra")
st = import_module("settled_policy")
INDEX = js.DIM - 1
BLOCKS = (0, 2, 4, 6)
POWERS = (1, 3, 5)
OWNERS = (8, 9, 10)
SOURCES = [Path(__file__).resolve(), HERE / "disk.py", *PROVENANCE]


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
    require(len(m.real) == 7 and len(m.hedges) == 6 and INDEX == 13, "Only the declared S7 format")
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
    return st.eval_matrix(z, matrix, n) if n >= 2 else z @ matrix.T


class Rational(frozen.Settled):
    def __init__(self, source, tables, offset=None):
        super().__init__(source.risk_scale, source.base, source.widths, source.real, source.hedges)
        self.tables = tables
        self.offset = np.zeros(self.nu) if offset is None else np.array(offset)
        require(self.offset.shape == (self.nu,) and np.isfinite(self.offset).all(), "Constant correction")
        self.offset.setflags(write=False)
        require(
            self.p == source.p and np.array_equal(self.positive_anchor, source.positive_anchor),
            "Unexpected anchor",
        )
        for k, b in zip(BLOCKS, tables, strict=True):
            require(b.shape == (self.nu, len(js.indices(7 - k))) and np.isfinite(b).all(), "Numerators")
            b.setflags(write=False)
        self.price_only = tables[0][[4, *OWNERS]]
        self.price_only.setflags(write=False)

    def evaluate(self, z, only_price=False):
        """All current and future decisions use the same map. No residual data enter here."""
        det = evaluate_table(z, self.price_only if only_price else self.tables[0], 7)
        levels = 1 + (det[:, 1:] if only_price else det[:, OWNERS])
        require(np.min(levels) > 0, "Nonpositive consumption in rational denominator")
        d = levels.prod(axis=1, keepdims=True)
        idx = slice(4, 5) if only_price else slice(None)
        output = det[:, :1].copy() if only_price else det
        for j, u in enumerate(POWERS, 1):
            output += evaluate_table(z, self.tables[j][idx], 7 - 2 * j) / d**u
        # An optional term of formal order eight at s=1. Its single vector is
        # fixed before simulation. No path, date or residual enters its evaluation.
        return output + self.offset[idx] / d**7

    def controls(self, flat, states):
        """Kappa changes slack but drops out of the projection on this branch.

        When a full kernel is presented, evaluate each distinct polynomial once,
        then recover budgets and collateral for the actual sixteen states. The
        independent scalar audit bypasses this common subexpression.
        """
        x = np.atleast_2d(states)
        if (
            len(x) == 16
            and np.array_equal(x[::2, :3], x[1::2, :3])
            and np.array_equal(x[::2, 4:], x[1::2, 4:])
        ):
            levels, h, err = self.adjusted(x[::2])
            out = self.recover(x, np.repeat(levels, 2, axis=0), np.repeat(h, 2, axis=0))
            out["settlement_error"] = np.repeat(np.max(abs(err), axis=1), 2)
            return out
        return super().controls(flat, x)

    def adjusted(self, x):
        z = np.ones((len(x), self.dim), dtype=x.dtype)
        z[:, :-1] = ((x - self.base) / self.widths)[:, st.KEEP]
        ke = x[:, 6] + x[:, 9:11] @ self.p.ramp_weights
        z[:, 5] = self.k0 * (1 - self.k0 / ke) / self.widths[6]
        w = self.widths[12:14]
        orig = z[:, 11:13] + self.base[self.hslice] * (self.base[self.findex] - x[:, self.findex, None]) / w
        extra = (x[:, self.hslice] - self.base[self.hslice]) / w
        z[:, 11:13] = orig
        # Identical two settlement substitutions at each date as S7.
        if np.any(extra):
            for _ in range(2):
                pr = self.c0.spot * (1 + self.evaluate(z, True)[:, 0])
                z[:, 11:13] = orig + extra * (pr - x[:, self.findex])[:, None]
        vals = self.evaluate(z)
        levels = self.positive_anchor * (1 + vals[:, : self.npositive])
        err = (z[:, 11:13] - orig - extra * (levels[:, 4] - x[:, self.findex])[:, None]) * w
        h2 = vals[:, self.npositive :] + self.base[self.hslice]
        return levels, np.column_stack([h2, -h2.sum(axis=1)]), err


def freeze(source, directory):
    out = private_directory(directory)
    m, origin = load_policy(source)
    tables, validation = numerators(m)
    with (out / "rational.npz").open("xb") as f:
        np.savez_compressed(f, **{f"coef{k}": v for k, v in zip(BLOCKS, tables, strict=True)})
    info = {
        "sha256_lf": fingerprints(SOURCES),
        "original": origin["policy_sha256"],
        "rational": digest(out / "rational.npz"),
        "orders": [7, 6],
        "consumption_rows": list(OWNERS),
        "powers": list(POWERS),
        "settlement_steps": 2,
        "expanded_at_positive_scale": m.risk_scale,
        "training": False,
        "changed_economic_inputs": False,
        **validation,
    }
    write_json(out / "rational.json", info)
    return info


def load_frozen(source, directory):
    m, origin = load_policy(source)
    record = read(directory / "rational.json")
    require(
        record["sha256_lf"] == fingerprints(SOURCES)
        and record["original"] == origin["policy_sha256"]
        and record["rational"] == digest(directory / "rational.npz"),
        "Policy mismatch",
    )
    with np.load(directory / "rational.npz", allow_pickle=False) as f:
        tables = [f[f"coef{k}"] for k in BLOCKS]
    return Rational(m, tables), record


if __name__ == "__main__":
    import argparse

    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--frozen", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    a = cli.parse_args()
    print(freeze(a.frozen, a.out)["rational"])
