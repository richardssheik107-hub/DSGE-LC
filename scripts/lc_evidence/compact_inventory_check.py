"""Run the inventory counterexample and rolling checks; never export market rows."""

import argparse
import json

import numpy as np

from .compact_bounds import stock_test
from .compact_carry import check_pair
from .compact_market import SIGNS, Policy, Specification
from .compact_obstacle import InventoryTree
from .compact_replay import calendar_data, calibrate, observations, score
from .compact_rolling import RollingStock


def exercise(s, load):
    z = RollingStock(s, load)
    x = np.zeros((1, 7))
    path = []
    for code in [14] * 7 + [15] * 9 + [13]:
        _, control, _ = z.physical(x)
        x = z.advance(x, control, SIGNS[code])
        path.append(x[0])
    path = np.stack(path)
    checks, levels, details = z.verify(path)
    if (
        max(abs(checks).max() / s.target, 0.0) > 1e-8
        or abs(checks[:, 7:]).max() > 1e-10
    ):
        raise ArithmeticError("rolling checks")
    y = z.physical(path)[0]
    if abs(y - levels[:, :5]).max() > 1e-11:
        raise ArithmeticError("policy mismatch")
    return {
        "transitions": len(path),
        "peak": float(abs(checks).max()),
        "contacts": int((details[:, 0] > 0).sum()),
    }


def compare(s, load, history, curves):
    """Fully blind monthly paths. No observed price or plan enters a control."""
    t, win, y, _b = calendar_data(history, curves)
    rule = RollingStock(s, load)
    rng = np.random.default_rng(270102)
    eps = SIGNS[rng.integers(0, 16, (144, 512))]
    x = np.zeros((512, 7))
    v = np.zeros((512, 3))
    obs = []
    for j, e in enumerate(eps):
        x = rule.advance(x, v, e)
        if j < 120:
            _, v, _ = rule.physical(x)
        else:
            u, v, _, _ = rule.quote(x)
            obs.append(u)
    u = np.stack(obs)
    if np.min(u[:, :, :8]) <= 0:
        raise ArithmeticError(
            "zero or invalid level: the original logarithmic score is not defined"
        )
    draws = observations(u[t - 1], u[t])
    paired = np.stack([draws[win], draws[win + 1]], axis=2)
    result = {}
    for mark, name in enumerate(("close", "settlement")):
        target = y[:, mark]
        both = np.stack([target[win], target[win + 1]], axis=1)
        result[name] = {
            "monthly": score(draws, target),
            "two_month": score(paired, both),
        }
    return result


def carry(s, history, curves):
    """Relaxed stock and conditional variance bands used only for this replay."""
    t, win, obs, b = calendar_data(history, curves)
    a = s.beta * s.survive
    h = s.carry
    lo = h - a * s.hedge * s.risk * 0.14**2
    c = 1 - a + s.carry * s.target
    out = {}
    for mark, name in enumerate(("close", "settlement")):
        flag = []
        for j in win + 1:
            k = t[j]
            sol = check_pair(
                a,
                lo,
                h,
                c,
                obs[j, mark, 0],
                obs[j, mark, 2],
                b[k - 1, mark],
                b[k, mark],
                (0.07, 1.94),
                (0.0, 0.84),
            )
            flag.append((sol["delta"][2] > 0, not sol["outer"]))
        out[name] = {
            "n": len(flag),
            "opposite": sum(int(x[0]) for x in flag),
            "excluded": sum(int(x[1]) for x in flag),
        }
    return out


def main():
    ap = argparse.ArgumentParser()
    for key in ("calendar", "openings", "history", "curves"):
        ap.add_argument("--" + key)
    args = ap.parse_args()
    if not any(vars(args).values()):
        # Free synthetic case for portable tests. No calibration files required.
        spec = Specification()
        x = SIGNS @ Policy(spec).W.T
        sol = InventoryTree(spec).solve(x)
        report = {
            "scope": "synthetic slack example only",
            "peak": float(max(sol.errors)),
        }
    else:
        if not all(vars(args).values()):
            ap.error("supply all four files")
        s, _, target = calibrate(args.calendar, args.openings)
        match = stock_test(Policy(s), target)
        if not match["matches"]:
            raise ValueError("empty variance set")
        mid = np.sqrt(np.mean(match["vertices"] ** 2, axis=0))
        # Secondary algorithm case, not a fit of the full sample variance.
        scale = 0.47 * mid
        report = {
            "scope": "auxiliary case with the original signed preperiod",
            "rolling": exercise(s, scale),
            "scores": compare(s, scale, args.history, args.curves),
            "stock": carry(s, args.history, args.curves),
        }
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
