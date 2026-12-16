"""Arithmetic diagnostics at fixed states; never a substitute for a decision."""

from decimal import Decimal, localcontext
from functools import lru_cache
from math import expm1, fsum, log

import numpy as np

from . import rational
from .record import close, require

WHO = ("W", "I", "D", "F")
E35 = ("E35.bond_euler_WID[0]", "E35.bond_euler_WID[1]", "E35.bond_euler_WID[2]", "E35.bond_euler_F")
REAL = (4, 6, 7, 8, 9, 10)


def dec(v):
    return Decimal.from_float(float(v))


def discount(q, beta, c, cp, gamma):
    n = len(cp)
    em = beta * sum((c / x) ** gamma for x in cp) / n
    return q - em


def diagnostics(current, future, p, raw, prec):
    """Conditioning check with frozen next controls. No component is changed."""
    q = 1.0 / current.gross_rate
    require(
        np.max(abs(current.debt_multipliers)) == 0 and current.collateral_multiplier == 0, "Multipliers"
    )
    result = []
    for i, who in enumerate(WHO):
        c = float(current.consumption[i])
        cp = future["consumption"][:, i]
        g = p.gamma[i]
        require(int(g) == g and len(cp) == 16, "Curvature or weights")
        with localcontext() as ctx:
            ctx.prec = prec
            gap = float(discount(dec(q), dec(p.beta), dec(c), list(map(dec, cp)), int(g)))
        base = float(raw[E35[i]])
        close(gap, base, 2e-14)
        change = cp / c - 1
        premium = (1 + change) ** (-g) - 1 + g * change
        mean_drift = p.beta * g * fsum(change) / len(cp)
        convexity = -p.beta * fsum(premium) / len(cp)
        close(gap, q - p.beta + mean_drift + convexity, 2e-14)
        # Exact scalar sensitivity holding q and all future consumptions fixed.
        em = q - gap
        rel = expm1(log(q / em) / g)
        close(q, em * (1 + rel) ** g, 2e-14)
        result.append(
            {
                "owner": who,
                "gap": base,
                "decimal": gap,
                "diff": abs(gap - base),
                "consumption": c,
                "bond": q - p.beta,
                "drift": mean_drift,
                "convexity": convexity,
                "elasticity": -g * em,
                "partial_slope": -g * em / c,
                "isolated_relative_change": rel,
                "isolated_level_change": c * rel,
            }
        )
    return result


@lru_cache(None)
def split(n):
    require(n > 1, "Use coordinates directly at degree 1")
    (a, i), (b, j) = rational.st.joined(n)
    return a.tolist(), i.tolist(), b.tolist(), j.tolist()


def terms(z, n):
    if n == 1:
        return z
    a, i, b, j = split(n)

    def factor(keys):
        prod = []
        for pattern in keys:
            v = z[pattern[0]]
            for k in pattern[1:]:
                v *= z[k]
            prod.append(v)
        return prod

    left = factor(a)
    right = factor(b)
    return [left[l] * right[r] for l, r in zip(i, j, strict=True)]


class PriceConsumption:
    """Decimal projection of P,q and four consumptions only, with both substitutions."""

    def __init__(self, m, prec):
        self.prec = prec
        self.m = m
        self.tables = {k: {i: list(map(dec, m.tables[k][i])) for i in REAL} for k in range(4)}
        self.x0 = list(map(dec, m.base))
        self.w = list(map(dec, m.widths))

    def raw(self, z, price=False):
        indices = (4, 8, 9, 10) if price else REAL
        trial = {}
        for k, n in enumerate([7, 5, 3, 1]):
            terms_n = terms(z, n)
            values = {
                r: sum(v * w for v, w in zip(self.tables[k][r], terms_n, strict=True)) for r in indices
            }
            if k == 0:
                d = (1 + values[8]) * (1 + values[9]) * (1 + values[10])
                require(d > 0, "Invalid denominator")
                trial = values
                if price:
                    trial = {4: values[4]}
                indices = tuple(trial)
            else:
                for r in indices:
                    trial[r] += values[r] / d ** (2 * k - 1)
        return {
            r: dec(self.m.positive_anchor[r]) * (1 + v + dec(self.m.offset[r]) / d**7)
            for r, v in trial.items()
        }

    def values(self, state):
        with localcontext() as ctx:
            ctx.prec = self.prec
            x = list(map(dec, state))
            x0, w = self.x0, self.w
            z = [(x[i] - x0[i]) / w[i] for i in rational.st.KEEP] + [Decimal(1)]
            k = dec(self.m.k0)
            eff = x[6] + x[9] * dec(self.m.p.ramp_weights[0]) + x[10] * dec(self.m.p.ramp_weights[1])
            z[5] = k * (1 - k / eff) / w[6]
            old = [z[11 + i] + x0[14 + i] * (x0[16] - x[16]) / w[12 + i] for i in range(2)]
            z[11:13] = old
            for _ in range(2):
                price = self.raw(z, True)[4]
                z[11:13] = [
                    old[i] + (x[14 + i] - x0[14 + i]) * (price - x[16]) / w[12 + i] for i in range(2)
                ]
            return self.raw(z)

    def check(self, x, xp, current, future, raw):
        require(np.all(xp[::2, :3] == xp[1::2, :3]) and np.all(xp[::2, 4:] == xp[1::2, 4:]), "Paired")
        a = self.values(x)
        b = [self.values(row) for row in xp[::2]]
        high = 0.0
        for i, item in enumerate([a, *b]):
            price = current.spot if i == 0 else future["spot"][2 * (i - 1)]
            c = current.consumption if i == 0 else future["consumption"][2 * (i - 1)]
            high = max(
                high, abs(float(item[4]) - price), max(abs(float(item[7 + j]) - v) for j, v in enumerate(c))
            )
        require(high < 2e-12, "High precision levels")
        checks = []
        with localcontext() as ctx:
            ctx.prec = self.prec
            for i, g in enumerate(self.m.p.gamma):
                gap = float(discount(a[6], dec(self.m.p.beta), a[7 + i], [v[7 + i] for v in b], int(g)))
                checks.append(
                    {
                        "owner": WHO[i],
                        "binary": float(raw[E35[i]]),
                        "precise": gap,
                        "difference": abs(gap - float(raw[E35[i]])),
                        "maximum_price_or_consumption_difference": high,
                    }
                )
        return checks
