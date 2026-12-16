"""Local numerical expansion about another point on the same steady wealth manifold.

Only zero-net holdings used to construct an expansion centre move. All policy evaluations,
innovations, preferences, constraints and starting states use exactly Parameters().
"""

import argparse
import json
from dataclasses import replace
from importlib import import_module
from pathlib import Path

import numpy as np

from model.dsge.linear_re import select_portfolio
from model.dsge.local_projection import LocalProjection
from model.dsge.parameters import Parameters

from .disk import frozen
from .record import (
    HERE,
    digest,
    fingerprints,
    private_directory,
    read,
    require,
    write_json,
)

Jets = import_module("solve_settled").Jets
identities, Settled = frozen.identities, frozen.Settled
KEEP = import_module("settled_policy").KEEP
INPUTS = [Path(__file__).resolve(), HERE / "disk.py"]


def numerical_center(transfer):
    default = Parameters()
    b = np.array(default.anchor_bonds)
    require(len(transfer) == 3, "Centre coordinates are W, I, F")
    w, i, f = transfer
    vector = np.array([w, i, -(w + i + f), f])
    chart = LocalProjection(replace(default, anchor_bonds=tuple(b + vector)))
    require(
        chart.anchor["audit"]["passed"] and np.allclose(chart.s0.bonds, b + vector, atol=1e-13, rtol=0),
        "Initial state",
    )
    # anchor_bonds selects an initial law of asset ownership for the deterministic
    # reference only. Do not let the chart alter the law of motion or preferences.
    chart.p = default
    return chart


def chart_parameters(transfer):
    return {
        "transfer": list(transfer),
        "economic_inputs": identities(),
        "builder_sha256_lf": fingerprints(INPUTS),
    }


class WealthJets(Jets):
    def __init__(self, transfer):
        # Same linearization and Schur selection as Expansion / Coordinates at a
        # different deterministic reference. Transfer is never drawn as a shock.
        m = numerical_center(transfer)
        result = select_portfolio(m)
        self.portfolio_error = result["portfolio_scaled_residual"]
        sol = result["solution"]
        ds = sol["derivatives"]
        g = sol["policy"]
        self.b = ds["fy"] + (ds["fxp"] + ds["fyp"] @ g) @ ds["ty"]
        self.d = ds["fyp"]
        self.variance = result["pricing"]["conditional_spot_variance"]
        col = slice(m.bslice.start + 1, m.bslice.stop)
        exposure = -np.asarray(m.p.gamma)[:, None] * g[7:11, col] / m.scale[col][None, :]
        self.portfolio = (exposure[2:] - exposure[1]) * self.variance / (m.risk_scale**2 * m.c0.spot)
        center = m.moving_center(result["coefficients"])
        unit = np.array(
            [2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 4.0, 45.0, 45.0, 45.0, 45.0, 10.0, 8.0, 8.0, 2.0, 2.0, 1.5]
        )
        widths = m.scale * unit
        coords = np.eye(m.ns)[KEEP]
        coords[5, 9:11] = m.p.ramp_weights * widths[9:11] / widths[6]
        coords[11:13, m.findex] = -center[m.hslice] * widths[m.findex] / widths[m.bslice][1:]
        inj = np.eye(m.ns)[:, KEEP]
        inj[6, 8:10] = -coords[5, 9:11]
        require(abs(coords @ inj - np.eye(len(KEEP))).max() < 1e-13, "Coordinate chart")
        self.trans = np.eye(len(KEEP) + 1)
        original = sol["transition"] * (0.1 * unit)[None, :] / (0.1 * unit)[:, None]
        self.trans[:-1, :-1] = coords @ original @ inj
        innovations = np.zeros((16, m.ns + 1))
        innovations[:, :4] = m.eps * np.array(m.p.shock_scales) / widths[:4]
        self.innovations = np.column_stack([innovations[:, :-1] @ coords.T, innovations[:, -1]])
        self.shock = self.innovations[-1]
        full = g * unit[None, :]
        require(np.max(abs(full - full @ inj @ coords)) < 1e-10, "First derivative")
        y = np.column_stack([full @ inj, np.zeros(m.npositive)])
        self.policy = Settled(m.risk_scale, center, widths, [y], [])
        self.policy.positive_anchor = m.positive_anchor.copy()
        self.policy.c0 = m.c0
        self.policy.s0 = m.s0
        require(abs(y[4, 11:13]).max() < 1e-12 and self.policy.p == Parameters(), "Unchanged primitives")


def build(transfer, directory, order=7):
    out = private_directory(directory)
    jets = WealthJets(transfer)
    m = jets.policy
    init = chart_parameters(transfer)
    stats = []
    for n in range(2, order + 1):
        stat = jets.extend()
        stats.append(stat)
        print(json.dumps(stat), flush=True)
    path = out / "policy.npz"
    m.export(path)
    require(init == chart_parameters(transfer), "Inputs changed during build")
    init.update(
        order=order,
        policy_sha256=digest(path),
        stats=stats,
        portfolio_residual=jets.portfolio_error,
        initial_variance=jets.variance,
        numerical_center=m.base.tolist(),
        positive_anchor=m.positive_anchor.tolist(),
        using_path_fit=False,
        structural_inputs_changed=False,
    )
    write_json(out / "chart.json", init)
    loaded, _ = load_chart(out)
    for x, y in zip([*loaded.real, *loaded.hedges], [*m.real, *m.hedges], strict=True):
        require(np.array_equal(x, y), "Coefficient round trip")
    return init


def load_chart(folder):
    chart_info = read(folder / "chart.json")
    t = chart_info["transfer"]
    for k, v in chart_parameters(t).items():
        require(chart_info[k] == v, "Unexpected chart version")
    filename = folder / "policy.npz"
    require(digest(filename) == chart_info["policy_sha256"], "Chart hash")
    m = Settled.load(filename)
    ref = numerical_center(t)
    require(np.max(abs(ref.center[:14] - m.base[:14])) < 1e-12, "Centre wealth")
    require(
        np.array_equal(m.base, chart_info["numerical_center"])
        and np.allclose(ref.positive_anchor, chart_info["positive_anchor"], rtol=0, atol=1e-13),
        "Anchor mismatch",
    )
    require(m.p == Parameters() and len(m.real) == chart_info["order"], "Parameters or order")
    m.positive_anchor = np.asarray(chart_info["positive_anchor"])
    m.positive_anchor.setflags(write=False)
    m.c0 = ref.c0
    m.s0 = ref.s0
    return m, chart_info


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--id", type=float, nargs=3, required=True, metavar=("dW", "dI", "dF"))
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--order", type=int, choices=[5, 6, 7], default=7)
    a = cli.parse_args()
    report = build(a.id, a.out, a.order)
    print(report["policy_sha256"], flush=True)
