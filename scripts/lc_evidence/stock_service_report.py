"""Local value of an extra avoided loss on the original E24 boundary."""
import argparse
from itertools import product
from pathlib import Path

import numpy as np

from . import stock_service as run_d
from .record import (VERIFY, check_hashes, close, digest, fingerprints, finish,
                     private_directory, read, require, write_json)

OUT = VERIFY / "lc_evidence_stock_service_20261220.json"
PLAN, N, T = run_d.PLAN, run_d.N, run_d.T
FILES = [*run_d.FILES, Path(__file__).resolve()]
K = tuple(PLAN["eligible"])
BRANCHES = np.asarray(list(product((-1, 1), repeat=4)))
MASKS = {
    "all": np.ones(16, dtype=bool),
    "demand_up": BRANCHES[:, 0] > 0,
    "input_up": BRANCHES[:, 1] > 0,
    "both_up": (BRANCHES[:, 0] > 0) & (BRANCHES[:, 1] > 0),
}
METRICS = ("now", *MASKS, *(f"{side}_{k}" for k in K for side in ("lower", "upper")))


def thresholds(price, gap, value):
    """value[...,j] = survival * M_I(j) * P'(j), before branch probability."""
    require(price.shape == gap.shape and value.shape == (*gap.shape, 16)
            and all(np.isfinite(x).all() and (x > 0).all() for x in (price, gap, value)),
            "Positive matched values")
    ans = {"now": gap / price}
    # Absolute branch probabilities: a rare service has less ex ante value.
    for name, mask in MASKS.items():
        ans[name] = gap * 16 / value[..., mask].sum(axis=-1)
    asc = np.sort(value, axis=-1)
    for k in K:
        ans[f"lower_{k}"] = gap * 16 / asc[..., -k:].sum(axis=-1)
        ans[f"upper_{k}"] = gap * 16 / asc[..., :k].sum(axis=-1)
    require(all(np.isfinite(x).all() for x in ans.values()), "Finite thresholds")
    for name, mask in MASKS.items():
        k = int(mask.sum())
        require((ans[f"lower_{k}"] <= ans[name]+1e-12).all()
                and (ans[f"upper_{k}"] >= ans[name]-1e-12).all(), "Set envelope")
        loss = ans[name][..., None] * value * mask
        require(abs(loss.mean(axis=-1)-gap).max() < 1e-12, "Indifference")
    return ans


def summary(x):
    return {"low": float(x.min()), "median": float(np.median(x)), "high": float(x.max())}


def contrasts(values):
    """Align states first, including when comparing two equal-sized events."""
    out = {"demand_minus_input": values["demand_up"] - values["input_up"]}
    for name, mask in MASKS.items():
        if name != "all":
            out[name] = values[name] - values["all"] / mask.mean()
    return out


def arm(folder, idx, a, baseline):
    block = folder / f"arm{a}.npz"
    require(digest(block) == idx["files"][block.name], "Arm digest")
    with np.load(block, allow_pickle=False) as z:
        price, gap, value, signs, errors = [z[k] for k in ("price", "gap", "value", "signs", "errors")]
    expected = np.random.default_rng(PLAN["seed"]).integers(16, size=(N, 66))[:, 31:60]
    require(np.array_equal(signs, expected) and price.shape == (N, T)
            and errors.shape == (N, 3) and np.all(errors >= 0), "Sign pairing")
    values = thresholds(price, gap, value)
    close(float(abs(price+idx["fee"]-value.mean(axis=-1)-gap).max()), 0, 1e-12)
    diff = {k: float(abs(v-baseline[k]).max()) if baseline is not None else 0.
            for k, v in values.items()}
    named = {k: summary(v) for k, v in values.items()}
    comparison = {k: summary(x) for k, x in contrasts(values).items()}
    # The tightest single-branch bound may use a sign not affecting the real allocation.
    twins = float(abs(value[..., ::2]-value[..., 1::2]).max())
    source = dict(arm=a, opening=PLAN["opening_fraction"][a], n=N*T, successors=N*T*16,
                  gaps=summary(gap), thresholds=named, paired_max=diff,
                  replay=dict(zip(("match", "settlement", "raw"), errors.max(axis=0).tolist())),
                  collateral_pair_max=twins, comparisons=comparison)
    return values, source


def validate(v):
    check_hashes(v, FILES)
    prior = run_d.matched.validate(read(run_d.matched.OUT))
    require(prior["accepted"] and prior["archive"] == PLAN["source"]
            and prior["D"] == PLAN["weights"] and prior["seed"] == PLAN["seed"]
            and v["scope"] == PLAN and PLAN["opening_fraction"] == run_d.matched.suite.replay.PLAN["opening"]
            and PLAN["predecessors"] == [33, 61] and N == 256 and T == 29
            and K == (1, 2, 4, 8, 16) and len(v["arms"]) == 7, "D coverage")
    require(v["fee"] == 0.02 and v["survival"] == 0.99 and len(v["index"]) == 64,
            "Frozen technology")
    for a, row in enumerate(v["arms"]):
        require(row["arm"] == a and row["opening"] == PLAN["opening_fraction"][a]
                and row["n"] == N*T and row["successors"] == N*T*16
                and np.isfinite(row["collateral_pair_max"]) and row["collateral_pair_max"] >= 0
                and set(row["replay"]) == set(PLAN["checks"])
                and all(0 <= row["replay"][k] <= x for k, x in PLAN["checks"].items()),
                "Original scope and tolerances")
        s = row["thresholds"]
        d = row["paired_max"]
        require(set(s) == set(d) == set(METRICS), "Metric coverage")
        for u in [*s.values(), row["gaps"]]:
            require(set(u) == {"low", "median", "high"}
                    and 0 < u["low"] <= u["median"] <= u["high"] < float("inf"), "Ordered thresholds")
        for name in METRICS:
            require(0 <= d[name] < float("inf") and (a or d[name] == 0), "Paired difference")
            for q, x in s[name].items():
                require(abs(x-v["arms"][0]["thresholds"][name][q]) <= d[name]+1e-12,
                        "Paired summary bound")
        for q in ("low", "median", "high"):
            for name, mask in MASKS.items():
                k = int(mask.sum())
                require(s[f"lower_{k}"][q]-1e-12 <= s[name][q] <= s[f"upper_{k}"][q]+1e-12,
                        "Published event bound")
            for side in ("lower", "upper"):
                vals = [s[f"{side}_{k}"][q] for k in K]
                close(vals[-1], s["all"][q], 1e-12)
                require(all(x > y for x, y in zip(vals, vals[1:])), "Event size monotonicity")
            require(all(s[f"lower_{k}"][q] <= s[f"upper_{k}"][q]+1e-12 for k in K),
                    "Envelope order")
        comparison = row["comparisons"]
        require(set(comparison) == {"demand_minus_input", "demand_up", "input_up", "both_up"},
                "Aligned contrasts")
        for name, c in comparison.items():
            if name == "demand_minus_input":
                x, y, scale = s["demand_up"], s["input_up"], 1
            else:
                x, y, scale = s[name], s["all"], 1 / MASKS[name].mean()
            require(x["low"]-scale*y["high"]-1e-12 <= c["low"] <= c["median"] <= c["high"]
                    <= x["high"]-scale*y["low"]+1e-12
                    and all(c["low"]-1e-12 <= x[q]-scale*y[q] <= c["high"]+1e-12 for q in x),
                    "Contrast bounds")
    return v


def run(folder, out):
    idx = read(folder / "index.json")
    check_hashes(idx, run_d.FILES)
    require(idx["scope"] == PLAN and np.array_equal(idx["eps"], BRANCHES)
            and set(idx["files"]) == {f"arm{k}.npz" for k in range(7)}, "Frozen conditional blocks")
    baseline = None
    arms, detail, table = [], [], []
    for a in range(7):
        values, s = arm(folder, idx, a, baseline)
        arms.append(s)
        if baseline is None:
            baseline = values
        for name in METRICS:
            table.append(dict(arm=a, metric=name, **s["thresholds"][name],
                              paired_max=s["paired_max"][name]))
        for i in range(N):
            for t in range(T):
                detail.append(dict(arm=a, pair=i, h=t+33,
                                   **{k: float(x[i, t]) for k, x in values.items()}))
    result = validate(dict(sha256_lf=fingerprints(FILES), scope=PLAN, index=digest(folder / "index.json"),
                           fee=idx["fee"], survival=idx["survival"], arms=arms))
    return finish(private_directory(out), result, {"thresholds.csv": table, "states.csv": detail})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--folder", type=Path)
    cli.add_argument("--out", type=Path)
    cli.add_argument("--publish", action="store_true")
    args = cli.parse_args()
    if args.folder or args.out:
        require(args.folder and args.out, "Specify input blocks and new report directory")
        report = run(args.folder, args.out)
        if args.publish:
            write_json(OUT, report)
    else:
        require(not args.publish, "Run the full local check before publication")
        report = validate(read(OUT))
    print(sum(u["n"] for u in report["arms"]), report["arms"][0]["thresholds"]["all"])
