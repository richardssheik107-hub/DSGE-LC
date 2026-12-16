"""Solve higher orders on the same slack branch and audit in uncompressed coordinates."""

import argparse
import hashlib
import json
import platform
from pathlib import Path

import numpy as np
import scipy
import taylor_algebra as js
from higher_order import ROOT, Expansion, fingerprint, require, source_hashes
from settled_policy import KEEP, Settled

PLAN = json.loads(Path(__file__).with_name("settled_design.json").read_text(encoding="utf8"))


class Coordinates:
    def __init__(self, scale):
        linear = Expansion(scale)
        m = linear.policy
        self.b, self.d, self.portfolio = linear.b, linear.d, linear.portfolio
        self.innovations = linear.innovations
        # The pre-settlement change of variables is linear at the anchor.
        # pi maps original normalized states to coordinates, inj embeds them.
        pi = np.eye(m.ns)[KEEP]
        pi[5, 9:11] = m.p.ramp_weights * m.widths[9:11] / m.widths[6]
        pi[11:13, m.findex] = -m.base[m.hslice] * m.widths[m.findex] / m.widths[m.bslice][1:]
        inj = np.eye(m.ns)[:, KEEP]
        inj[6, 8:10] = -pi[5, 9:11]
        require(abs(pi @ inj - np.eye(len(KEEP))).max() < 1e-12, "injection into state space")
        self.trans = np.eye(len(KEEP) + 1)
        self.trans[:-1, :-1] = pi @ linear.transition()[:-1, :-1] @ inj
        g = m.real[0][:, :-1]
        require(np.max(abs(g - g @ inj @ pi)) < 1.0e-10, "first-order state identity")
        self.innovations = np.column_stack((self.innovations[:, :-1] @ pi.T, self.innovations[:, -1]))
        self.policy = Settled(scale, m.base, m.widths, [np.column_stack((g @ inj, m.real[0][:, -1]))], [])


def coefs(stack, n):
    """Expand the current polynomial, padding unsolved higher orders with zeros."""
    vals = np.zeros((len(stack[0]), js.count(n)))
    for d, t in enumerate(stack, 1):
        if d <= n:
            vals[:, js.block(d)] = t
    return [js.Series(n, row) for row in vals]


def state_terms(m, n, price_only=False):
    p = m.p
    v = js.variables(n)
    x = [js.Series.constant(n, b) for b in m.base]
    for i, k in enumerate(KEEP):
        x[k] = x[k] + v[i] * m.widths[k]
    k = m.k0 / (1 - v[5] * (m.widths[6] / m.k0))
    x[6] = k - p.ramp_weights[0] * x[9] - p.ramp_weights[1] * x[10]
    y = coefs(m.real, n)
    u = [base * (1 + val) for base, val in zip(m.positive_anchor, y)]
    q, j, c, w, spot, f, bond = u[:7]
    cs = u[7:11]
    shadow = u[11:]
    h = coefs(m.hedges, n) if m.hedges else [js.Series.constant(n, 0.0)] * 2
    ds = q - x[5]
    income_b = spot * ds / p.alpha_s
    nd = p.labor_share * income_b / w
    yb = p.ab * p.fixed_factor**p.phi * nd**p.labor_share * ds**p.alpha_s * x[5] ** p.alpha_c
    pb = income_b / yb
    p0 = w / p.a0
    omega = 1 / (1 + (1 / p.omega_bar - 1) * (-x[0]).exp())
    material = p.m_bar * x[1].exp()
    pj = p.pj_bar * x[2].exp()
    output = yb * pb**p.epsilon / omega
    y0 = (1 - omega) * p0 ** (-p.epsilon) * output
    nw = nd + y0 / p.a0 + q / p.al
    load = q / k
    cq = material * q + p.alpha_q / (p.nu_q + 1) * q * load**p.nu_q + p.adjustment_q / 2 * (q - x[4]) ** 2
    cj = pj * j + p.chi_j / 2 * j**2 + p.congestion * j * (x[7] + x[8])
    ac = p.adjustment_c / 2 * (c - x[5]) ** 2
    incomes = [
        w * nw,
        spot * q - w * q / p.al - cq - cj + x[14] * (spot - x[16]),
        income_b - w * nd - spot * (ds + x[5]) - ac + x[15] * (spot - x[16]),
        -(x[14] + x[15]) * (spot - x[16]),
    ]
    held = x[11:14] + [-sum(x[11:14])]
    inverse_bond = bond**-1
    next_b = [(a + b - d) * inverse_bond for a, b, d in zip(held, incomes, cs)]
    nxt = [p.shock_persistence[i] * v[i] for i in range(3)]
    nxt += [(q - m.base[4]) / m.widths[4], (c - m.base[5]) / m.widths[5]]
    dep = 1 - p.depreciation
    kplus = dep * (x[6] + x[10]) + p.ramp_weights[0] * x[7] + p.ramp_weights[1] * dep * x[9]
    nxt += [(1 - m.k0 / kplus) * (m.k0 / m.widths[6])]
    nxt += [(value - m.base[i]) / m.widths[i] for i, value in enumerate([x[8], j, x[7], dep * x[9]], 7)]
    nxt.append((next_b[0] - m.base[11]) / m.widths[11])
    for i in (1, 2):
        nxt.append((next_b[i] + x[13 + i] * (m.c0.spot - f) - m.base[11 + i]) / m.widths[11 + i])
    nxt.append(v[-1])
    # The expansion point solves the original zero-risk equations. Remove machine
    # roundoff at degree zero only, never edit the evaluated policy or observations.
    for arg in nxt:
        require(abs(arg.v[0]) < 1e-10, "off-center transition")
        arg.v[0] = 0.0
    values = {"f": f, "h": h, "nxt": nxt}
    if price_only:
        return values
    rent = p.alpha_q * p.nu_q / (p.nu_q + 1) * load ** (p.nu_q + 1)
    static = [
        (1 - omega) * p0 ** (1 - p.epsilon) + omega * pb ** (1 - p.epsilon) - 1,
        w - p.labor_weight * nw**p.labor_elasticity_power * cs[0] ** p.gamma[0],
        sum(next_b),
        spot - w / p.al - material - p.alpha_q * load**p.nu_q - p.adjustment_q * (q - x[4]),
        pj + p.chi_j * j + p.congestion * (x[7] + x[8]),
        p.adjustment_c * (c - x[5]),
        *([bond] * 4),
        js.Series.constant(n, 0.0),
        shadow[0] - rent,
        shadow[1] + p.congestion * j,
        shadow[2] + p.congestion * j,
        shadow[3] - p.ramp_weights[0] * rent,
        shadow[4] - p.ramp_weights[1] * rent,
    ]
    return dict(**values, static=static, c=c, q=q, current_c=y[7:11])


def next_controls(m, n, context, eps, portfolio):
    nxt = list(context["nxt"])
    for j in range(3):
        nxt[j] = nxt[j] + nxt[-1] * (eps[j] * m.risk_scale / m.widths[j])
    # The price loading on a transfer between I,D,F vanishes at degree one.
    # Each pass gains two orders because h-H is centered, too.
    old = nxt[11:13]
    if m.hedges:
        for k in range(1, n + 1, 2):
            last = min(k, n - 1)
            if k == 1:
                price = sum(val * arg.resize(1) for val, arg in zip(m.real[0][4], nxt))
            else:
                price = js.compose([a[4:5] for a in m.real], nxt, last)[0]
            gap = (m.c0.spot * (1 + price)).resize(n) - context["f"]
            gap.v[0] = 0.0
            for i in range(2):
                nxt[11 + i] = old[i] + context["h"][i] * gap / m.widths[12 + i]
    cols = [4, 8, 9, 10] if portfolio else [0, 2, 4, 7, 8, 9, 10, 11, 12, 13, 14, 15]
    return dict(zip(cols, js.compose([a[cols] for a in m.real], nxt, n), strict=True))


def quantities(m, n):
    """Reduced conditions in original order, excluding the two redundant leading price rows.

    Terms involving price_b times output_b use the outstanding flexible
    purchases and their exact revenue identity in the existing model.
    """
    p = m.p
    context = state_terms(m, n)
    out = context["static"]
    factor = [p.beta * (1 + v) ** g for v, g in zip(context["current_c"], p.gamma)]
    c = context["c"]
    q = context["q"]
    dep = 1 - p.depreciation
    alpha = p.alpha_c / p.alpha_s
    # The pair differs only in the slack collateral variable. Both signs
    # are evaluated independently in the original sixteen-branch gate.
    for eps in m.eps[::2]:
        plus = next_controls(m, n, context, eps, False)

        def at(i, plus=plus):
            return m.positive_anchor[i] * (1 + plus[i])

        sdf = [a * (1 + plus[k + 7]) ** (-p.gamma[k]) * 0.125 for k, a in enumerate(factor)]
        inv = sdf[1]
        out[3] += inv * (at(0) - q) * p.adjustment_q
        out[4] -= inv * at(13)
        out[5] -= sdf[2] * (at(4) * (alpha * (at(0) - c) / c - 1) + p.adjustment_c * (at(2) - c))
        for k in range(4):
            out[6 + k] -= sdf[k]
        out[10] += inv * (at(4) - context["f"])
        for i, index in enumerate([11, 14, 12, 15, 11]):
            out[11 + i] -= inv * at(index) * (dep if i in (0, 3, 4) else 1.0)
    scales = np.r_[
        1,
        m.c0.wage,
        m.c0.output,
        m.c0.spot,
        p.pj_bar,
        m.c0.spot,
        np.full(4, p.beta),
        m.c0.spot,
        m.positive_anchor[11:],
    ]
    return np.array([v.v[js.block(n)] / c for v, c in zip(out, scales)])


def positions(m, n):
    # Covariance differences in E22 of order n+1 require innovations only through n.
    context = state_terms(m, n, True)
    scenarios = [next_controls(m, n, context, eps, True) for eps in m.eps[::2]]
    spot = [s[4] * m.c0.spot for s in scenarios]
    ep = sum(spot) / 8.0
    f = [(p - ep).resize(n + 1) for p in spot]
    means = []
    cov = []
    for j in range(1, 4):
        u = [(1 + s[7 + j]) ** (-m.p.gamma[j]) for s in scenarios]
        mu = sum(u) / 8.0
        means.append(mu.resize(n + 1))
        cov.append(sum((a - mu).resize(n + 1) * b for a, b in zip(u, f)) / 8.0)
    gaps = [cov[j] * means[0] - cov[0] * means[j] for j in (1, 2)]
    return np.array([g.v[js.block(n + 1)][js.addresses(2, n - 1)[-1]] for g in gaps]) / (
        m.risk_scale**2 * m.c0.spot
    )


class Jets(Coordinates):
    def __init__(self):
        super().__init__(PLAN["scale"])
        m = self.policy
        # Coordinate widths at .01. Preserve the derivative of all real controls.
        m.widths *= 10.0
        m.real[0] *= 10.0
        self.innovations /= 10.0
        self.shock = self.innovations[-1]
        require(abs(m.real[0][4, 11:13]).max() < 1e-12, "transfer has nonzero spot impact")
        require(
            np.all(m.eps[::2, :3] == m.eps[1::2, :3]) and len(np.unique(m.eps[::2, :3], axis=0)) == 8,
            "unpaired collateral signs",
        )
        require(
            np.max(abs(m.real[0][:, -1])) == 0.0 and m.p.construction_lag == 3 and m.r == 2, "calibration"
        )

    def extend(self):
        m = self.policy
        n = len(m.real) + 1
        rhs = quantities(m, n)
        y, error = js.solve(rhs, self.b, self.d, self.trans, self.shock, n)
        odd = (js.indices(n) == js.DIM - 1).sum(axis=1) % 2 == 1
        parity = float(np.max(abs(y[:, odd])))
        y[:, odd] = 0.0
        m.real.append(y)
        g = positions(m, n)
        h = -np.linalg.solve(self.portfolio, g)
        ho = (js.indices(n - 1) == js.DIM - 1).sum(axis=1) % 2 == 1
        hodd = float(np.max(abs(h[:, ho])))
        h[:, ho] = 0.0
        m.hedges.append(h)
        m.prepared = None
        require(max(error, parity, hodd) < 1.0e-11, "coefficient solver tolerance")
        return {
            "degree": n,
            "linear_solve_error": error,
            "wrong_parity": parity,
            "portfolio_parity": hodd,
            "largest_control": float(abs(y).max()),
            "largest_position": float(abs(h).max()),
        }


def identities():
    data = source_hashes()
    for key in ("settled_design.json", "taylor_algebra.py", "settled_policy.py", "solve_settled.py"):
        p = Path(__file__).with_name(key)
        data[p.relative_to(ROOT).as_posix()] = hashlib.sha256(
            p.read_bytes().replace(b"\r\n", b"\n")
        ).hexdigest()
    return data


def solve(folder):
    from model.dsge.parameters import Parameters

    folder.mkdir(exist_ok=False, parents=True)
    hashes = identities()
    a = Jets()
    m = a.policy
    require(m.p == Parameters(), "must use exact defaults")
    stats = []
    for degree in range(2, PLAN["min_real_order"] + 1):
        record = a.extend()
        stats.append(record)
        print(json.dumps(record), flush=True)
    path = folder / "policy.npz"
    m.export(path)
    saved = Settled.load(path)
    require(
        all(
            np.array_equal(x, y)
            for x, y in zip([*m.real, *m.hedges], [*saved.real, *saved.hedges], strict=True)
        ),
        "round trip",
    )
    require(hashes == identities(), "build inputs changed")
    data = {
        "model": "LC_DSGE_EQCHAIN_20261126",
        "formula": "slack branch, inverse effective capacity, settlement adjusted wealth",
        "real_order": len(m.real),
        "position_order": len(m.hedges),
        "sigma": m.risk_scale,
        "parameters_changed": 0,
        "valuation_passes": 2,
        "loaded_history_for_fitting": False,
        "angular_approximation": False,
        "policy_sha256": fingerprint(path),
        "sha256_lf": hashes,
        "solver": stats,
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
    }
    (folder / "build.json").write_text(
        json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf8", newline="\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    solve(parser.parse_args().out)
