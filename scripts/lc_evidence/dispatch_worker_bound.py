"""A necessary E22/E35 compatibility test for D's interior downstream technology.

The pricing weights belong to the financial account, not to workers. Physical
states have equal probabilities. Each row can also be split into two identical
collateral signs. No real data or fitted parameters are embedded.
"""

from dataclasses import dataclass
from fractions import Fraction as R
from math import inf, isfinite, nextafter


@dataclass(frozen=True)
class Certificate:
    # E_worker[M] >= beta*c_now*(intercept + slope*minimum_valuation)
    slope: R
    intercept: R
    mass_floor: R
    gap: R
    quote_ceiling: R
    contacts: tuple[float, ...]


def _number(x):
    if not isfinite(x):
        raise ValueError("finite inputs required")
    return R(x if isinstance(x, R) else float(x))


def _upper_eighth(x):
    # Verify with rationals rather than trusting rounding of the floating root.
    y = float(x) ** 0.125
    if not 0 < y < inf:
        raise ValueError("scale out of range")
    for _ in range(32):
        if R(y) ** 8 >= x:
            return R(y)
        y = nextafter(y, inf)
    raise ValueError("cannot bound technology factor")


def _branch(f, x, omega, tol):
    if min(f, x, omega, 1 - omega) <= 0:
        raise ValueError("positive inputs and interior CES share required")
    a2 = R(3, 2) * (1 - omega) ** 2
    k8 = (R(9, 5) * omega**2) ** 20 * R(3, 5) ** 12 * f**3 * x**2 / a2**12
    k = _upper_eighth(k8)
    v = f / R(3, 20)
    low = 1 - tol
    p0 = k / (v * low**2)
    g0 = k * low**2 / (a2**2 * (1 + tol * (1 + tol) ** 2 / a2))
    return p0, g0


def _factor(t):
    return (t / (1 + t)) ** 4 * (6 * t * t + 11 * t + R(21, 5)) / (3 + 5 * t)


def _bisect(fun, target):
    left, right = 0.0, 1.0
    for _ in range(64):
        if fun(right) >= target:
            break
        right *= 2
    else:
        raise ValueError("no finite search bracket")
    for _ in range(60):
        mid = (left + right) / 2
        if fun(mid) >= target:
            right = mid
        else:
            left = mid
    return right


def _contacts(coefs, target):
    # A numerical search for tight tangents only. No root accuracy is assumed
    # by the proof. The certificate also works for arbitrary positive contacts.
    def choose(lam):
        result = []
        for a, b in coefs:
            t = _bisect(
                lambda t: (t / (1 + t)) ** 4 * (6 * t * t + 11 * t + 4.2) / (3 + 5 * t),
                b * lam,
            )
            result.append((t, a * t**3 * (1 + t) ** 2))
        return result

    lam = _bisect(lambda s: sum(p for _, p in choose(s)), target)
    return tuple(t for t, _ in choose(lam))


def certify(
    flexible,
    picked,
    omega,
    financial,
    worker_now,
    bond,
    forward,
    *,
    tol=1e-8,
    quote_slack=1e-6,
    contacts=None,
):
    """Give a lower bound on the worker pricing mass and its excess over q.

    D technology, beta=.99, unit worker curvature, positive spot, marginal
    input cost >= spot. E22 must imply finance valuation >= F - quote_slack.
    Financial weights are relative masses. A positive gap excludes this menu.
    A nonpositive gap has no sufficiency interpretation. tol separately relaxes
    CES, w - N*C, and worker E35. See the derivation in #1036.
    """
    c, q, F, e, s = map(_number, (worker_now, bond, forward, tol, quote_slack))
    rows = [
        tuple(map(_number, row))
        for row in zip(flexible, picked, omega, financial, strict=True)
    ]
    n = len(rows)
    if (
        not n
        or not 0 <= e < 1
        or not 0 <= s < F
        or min(c, q) <= 0
        or any(weight <= 0 for *_, weight in rows)
    ):
        raise ValueError("invalid support, prices or tolerances")
    total = sum(row[3] for row in rows)
    coeff = [(*_branch(f, x, o, e), weight / total) for f, x, o, weight in rows]
    if contacts is None:
        contacts = _contacts(
            [(float(p * a), float(p * n * a / g)) for p, g, a in coeff], float(F - s)
        )
    ts = tuple(float(t) for t in contacts)
    if len(ts) != n or not all(isfinite(t) and t > 0 for t in ts):
        raise ValueError("one positive contact per row required")
    slopes = []
    intercept = R(0)
    for (p, g, a), arg in zip(coeff, ts, strict=True):
        t = R(arg)
        dg = g / p * _factor(t)
        h = g * t**7 * (t + R(3, 5)) / (1 + t) ** 2 - dg * p * t**3 * (1 + t) ** 2
        if h >= 0:
            raise ArithmeticError("expected a negative tangent intercept")
        intercept += h / n
        slopes.append(dg / (n * a))
    lam = min(slopes)
    discount = R(99, 100) * c
    floor = discount * (intercept + lam * (F - s))
    ceiling = ((q + e) / discount - intercept) / lam + s
    return Certificate(lam, intercept, floor, floor - q - e, ceiling, ts)
