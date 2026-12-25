"""#381. Correct two preselected guesses to the same lambda. Never use Arc.correct."""
import argparse
from pathlib import Path

import numpy as np

from . import live_arc as source
from .record import (ROOT, VERIFY, digest, fingerprints, private_directory, read,
                     require, write_json)

PLAN = ROOT / "references/lc_evidence_live_branches_equal_20261225.json"
require(digest(PLAN, True) == "d086d53e223bb2310ef729a061776100c2bd3fa280fdbaf9dba4b924ecb47f16",
        "Changed separation design")
P = read(PLAN)
OUT = VERIFY / PLAN.name
path = source.path
FILES = list(dict.fromkeys([*source.FILES, PLAN, Path(__file__).resolve()]))


def load_seed(t, directory, arc):
    info = read(directory / "audit.json")
    accepted = (info["converged"] and info["feasible"] if arc else
                info["nominal"] and info["accounts_ok"])
    require(info["closure"] == t.closure and info["case"] == P["case"] and
            info["sha256_lf"] == fingerprints(source.FILES if arc else path.FILES) and
            info["policy"] == t.artifact and digest(directory/"solution.npz") == info["artifact"] and
            accepted, "Changed input")
    with np.load(directory/"solution.npz", allow_pickle=False) as f:
        v = [f["v"+str(i)] for i in range(P["depth"]+1)]
    require(all(a.shape == (8**i, t.nu) for i, a in enumerate(v)), "Original tree shape")
    return info["lam"], v, info["artifact"]


def interpolate(a, b, target):
    weight = (target-a[0])/(b[0]-a[0])
    require(b[0] < target < a[0] and 0. < weight < 1., "Return bracket")
    return weight, [x*(1-weight)+y*weight for x, y in zip(a[1], b[1], strict=True)]


def initial(t, origins, arc, run):
    prefix = origins/"c016"/t.closure/"d4"
    left = load_seed(t, prefix/"t008", False)
    first = load_seed(t, arc/t.closure/"t000", True)
    a, b = [load_seed(t, arc/t.closure/f"t{j:03}", True) for j in P["return_bracket"][t.closure]]
    target = P["lambda"]
    require(left[0] == target and first[0] > target, "Opposite limbs")
    weight, blend = interpolate(a, b, target)
    closest = min([a, b], key=lambda s: abs(s[0]-target))
    seeds = [left[1], blend] if run == "A" else [first[1], closest[1]]
    return seeds, dict(weight=weight, nearest=closest[0], artifacts=[s[2] for s in (left, first, a, b)])


def solve(t, seed, folder, version, side, sources):
    dest = private_directory(folder)
    rec = dict(sha256_lf=fingerprints(FILES), closure=t.closure, side=side, version=version,
               case=t.id, policy=t.artifact, sources=sources, lam=P["lambda"], passed=False)
    t.lam = P["lambda"]
    t.trace = []
    try:
        with np.errstate(all="raise", under="ignore"):
            x, v = t.correct(P["depth"], seed)
            file = dest / "solution.npz"
            with file.open("xb") as f:
                np.savez_compressed(f, **{a+str(i): z for a, series in [("x", x), ("v", v)]
                                          for i, z in enumerate(series)})
            rec["artifact"] = digest(file)
            check = t.errors(x, v)
            active = path.root.levels(t, x, v)
            books = path.accounts(t, x, v)
            ok = (check["limit"] <= P["raw"] and max(z["gap"] for z in active) <= P["raw"]
                  and all(not z["bad"] for z in books))
            rec.update(residual=check, active=active, accounts=books, passed=bool(ok))
    except (ValueError, ArithmeticError, RuntimeWarning, np.linalg.LinAlgError) as exc:
        rec["failure"] = type(exc).__name__ + " " + str(exc)
    rec["trace"] = t.trace
    write_json(dest/"audit.json", rec)
    print(version, t.closure, side, rec["passed"], rec.get("failure"), flush=True)


def main():
    parser = argparse.ArgumentParser()
    for k in ("run", "live", "out"):
        parser.add_argument("--"+k, type=Path, required=True)
    parser.add_argument("--version", choices=["A", "B"], required=True)
    args = parser.parse_args()
    version = args.version
    local = args.live/("双标尺"+version)
    parts = 5 if version == "A" else 4
    for closure in P["closure"]:
        t = path.Continuation(args.run, local, parts, P["case"], closure)
        seeds, sources = initial(t, args.live/"延续树A", args.live/"切线A", version)
        for side, seed in zip(["first", "return"], seeds, strict=True):
            solve(t, seed, args.out/closure/side, version, side, sources)


if __name__ == "__main__":
    main()
