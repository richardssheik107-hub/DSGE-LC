"""One-anchor, full-kernel collocation of a single formal eighth-order vector.

The vector is computed once from equations, not from any simulation histories.
All 18 scaled reduced equations at z=0, leading positions and deterministic
stocks enter the Jacobian. Both legs use the same vector during the solve.
This is a numerical intercept correction, not an additional economic shock.
"""

import argparse
from pathlib import Path

import numpy as np

from . import rational
from .disk import frozen
from .record import (
    digest,
    fingerprints,
    private_directory,
    read,
    require,
    write_json,
)

FILES = [*rational.SOURCES, Path(__file__).resolve()]
H = (1e-16, 1e-20)


def system(model, delta):
    x = model.base[None, :].astype(delta.dtype)
    current = model.offset
    try:
        model.offset = delta
        a = model.controls(None, x)
        nx = model.successors(x, a).reshape(-1, model.ns)
        b = model.controls(None, nx)
        values = {k: np.expand_dims(v, 0) for k, v in b.items()}
        return model.conditions(x, a, values, scaled=True)
    finally:
        model.offset = current


def derivative(m, h):
    return np.column_stack([system(m, 1j * h * u).imag / h for u in np.eye(m.nu)])


def solve(m):
    require(not np.any(m.offset), "Start from rational expansion")
    initial = system(m, np.zeros(m.nu))
    lo, hi = [derivative(m, h) for h in H]
    relative = float(np.linalg.norm(lo - hi) / np.linalg.norm(hi))
    cond = float(np.linalg.cond(hi))
    require(relative < 1e-10 and cond < 1e7, "Check derivative")
    # One Newton step, frozen by design even if residuals remain.
    delta = np.linalg.solve(hi, -initial)
    final = system(m, delta)
    return delta, {
        "anchor_scaled_before": float(abs(initial).max()),
        "anchor_scaled_after": float(abs(final).max()),
        "relative_jacobian": relative,
        "condition": cond,
        "step_size": float(abs(delta).max()),
        "linear_step_residual": float(abs(initial + hi @ delta).max()),
    }


def freeze(source, folder):
    dest = private_directory(folder)
    hashes = fingerprints(FILES)
    baseline = rational.freeze(source, dest / "raw")
    m, reference = rational.load_frozen(source, dest / "raw")
    delta, summary = solve(m)
    require(hashes == fingerprints(FILES) and reference == baseline, "Changed during freeze")
    with (dest / "offset.npy").open("xb") as f:
        np.save(f, delta, allow_pickle=False)
    candidate = rational.Rational(m, m.tables, delta)
    _, raw, err = frozen.at_point(candidate, candidate.unpack_state(candidate.base.copy()))
    result = {
        "sha256_lf": hashes,
        "parent": reference,
        "offset_sha256": digest(dest / "offset.npy"),
        "steps": 1,
        "power": 7,
        "jacobian_steps": list(H),
        "anchor_maximum_raw": float(raw["max_abs_residual"]),
        "anchor_settlement": float(err),
        "training_histories": 0,
        "online_corrections": False,
        "scope": "Numerical projection at fixed scale and one anchor. Original economic parameters and market clearing retained. Domain checked externally.",
        **summary,
    }
    write_json(dest / "policy.json", result)
    return result


def load(source, folder):
    meta = read(folder / "policy.json")
    base, ref = rational.load_frozen(source, folder / "raw")
    require(
        meta["sha256_lf"] == fingerprints(FILES)
        and ref == meta["parent"]
        and digest(folder / "offset.npy") == meta["offset_sha256"],
        "Wrong correction",
    )
    vector = np.load(folder / "offset.npy", allow_pickle=False)
    return rational.Rational(base, base.tables, vector), meta


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--frozen", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    print(freeze(args.frozen, args.out)["anchor_maximum_raw"])
