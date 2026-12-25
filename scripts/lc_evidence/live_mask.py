"""#376. Apply the same calendar projections to six observations and dated derivatives."""
import argparse
import json
from pathlib import Path

import numpy as np

from . import live_cone as cone, live_cone_check as check, live_scale_score as scale, live_week as week
from .record import (ROOT, VERIFY, check_hashes, close, digest, fingerprints, finish, months,
                     private_directory, read, require, rows, write_json)

PLAN = ROOT / "references/lc_evidence_live_mask_20261225.json"
require(digest(PLAN, True) == "88dcb47d7049b07013e6ceb86ef873eefd35dab1a6f0a79f9593fc3074ff20e5",
        "Calendar rules changed")
RULE = read(PLAN)
OUT = VERIFY / PLAN.name
CLOCK = VERIFY / "lc_evidence_live_clock_20261225.json"
GAP = VERIFY / "lc_evidence_live_clock_gap_20261225.json"
FILES = list(dict.fromkeys([PLAN, Path(__file__).resolve(), CLOCK, GAP, week.OUT, *week.FILES,
                            cone.OUT, *check.FILES, scale.OUT, *scale.FILES]))
N = RULE["changes"]
MASKS = ["all", "drop_H", "drop_L", "drop_W", "within_H", "within_L", "within_W"]
CASES = ["common", "slots", "arrivals", "both", "rescaled16"]


def masks(table, pairs):
    """Assign raw weeks to adjacent intervals without joining nonadjacent levels."""
    require([z["month"] for z in table] == months(*RULE["calendar"]), "Window")
    seen, ranges = [], []
    for a, b in zip(table, table[1:]):
        subset = [z for z in pairs if a["label"] < z["end"] <= b["label"]]
        require(subset and subset[0]["start"] == a["label"] and subset[-1]["end"] == b["label"]
                and all(u["end"] == v["start"] for u, v in zip(subset, subset[1:]))
                and all(int(z["known"]) == 1 for z in subset), "Complete adjacent interval")
        seen.extend(z["end"] for z in subset)
        flag = {k: max(int(z[field]) for z in subset)
                for k, field in (("H", "H"), ("L", "L"), ("W", "omitted"))}
        ranges.append(dict(month=b["month"], start=a["label"], end=b["label"],
                           weeks=len(subset), **flag))
    require(len(seen) == len(set(seen)) == 67 and len(ranges) == N, "Weekly partition")
    return ranges


def projection(active, mode):
    """16-by-16 orthogonal residual projector. Rows omitted carry zero weight."""
    active = np.asarray(active, bool)
    n = len(active)
    idx = np.ones(n, bool)
    if mode != "all":
        require(0 < active.sum() < n, "Empty group")
    if mode == "drop":
        idx = ~active
    require(mode in ("all", "drop", "within"), "Treatment")
    labels = [idx] if mode != "within" else [idx & active, idx & ~active]
    P = np.diag(idx.astype(float))
    for subset in labels:
        w = subset.astype(float)
        P -= np.outer(w, w)/w.sum()
    df = int(idx.sum()) - len(labels)
    tol = RULE["tolerances"]["projection"]
    require(df > 0 and abs(np.trace(P)-df) < tol and abs(P@P-P).max() < tol and
            abs(P.sum(1)).max() < tol and abs(P-P.T).max() < tol, "Orthogonal projection")
    return P, df


def calendar(ranges):
    result = {}
    for k in MASKS:
        mode, _, label = k.partition("_")
        result[k] = projection([r.get(label, 0) for r in ranges], mode)
    return result


def coefficients(raw, projector):
    """#369 has centered each issue-date coefficient and divided by sqrt(15).
    All residual projectors annihilate its constant. The innovation date never moves.
    """
    P, df = projector
    n = len(P)
    require(raw.shape[1] % n == 0, "Calendar alignment")
    y = raw.reshape(len(raw), -1, n, raw.shape[-1])
    projected = np.einsum("ij,ftjk->ftik", P, y, optimize=True)
    return projected.reshape(raw.shape)*np.sqrt((n-1)/df)


def empirical(x, projector):
    p, df = projector
    centered = p @ x
    return centered.swapaxes(-1, -2) @ centered / df


def ds(y):
    b = y[np.ix_([3, 5], [0, 1])]
    residual = y[np.ix_([3, 5], [3, 5])] - b @ np.linalg.solve(y[:2, :2], b.T)
    return float(residual[0, 1]/np.sqrt(np.prod(np.diag(residual))))


def observations(table, transform):
    out = {}
    for spot, quote in RULE["clocks"]:
        links = cone.stats.split.links(table, spot, quote)
        x = np.array([[z[k] for k in RULE["fields"]] for z in links])
        require(x.shape == (N, 6), "Sixteen original differences")
        out[spot+"_"+quote] = {m: empirical(x, p) for m, p in transform.items()}
    main = out["spot_close"]
    ref, alt = read(CLOCK)["tenth"], read(GAP)["tenth"]
    close(ds(main["all"]), ref["10.spot.close.pq.all"]["d_end"][2])
    for k, label in [("H", "long_gap"), ("L", "missed_week")]:
        close(ds(main["drop_"+k]), ref["10.spot.close.pq."+label]["d_end"][2])
        close(ds(main["within_"+k]), alt["close."+label+".pq"]["d_end_s"]["indicator"])
    return out


def policy(local, other, preset):
    training = cone.stats.validate(read(cone.stats.OUT))
    for j, i in enumerate((0, 9, 21, 33)):
        item, = [r for r in training["ranking"] if r["index"] == i and r["scale"] == "primary"]
        rec, z = cone.stats.buf.load(local/str(j), item["chosen"])
        require(rec["artifact"] == training["scenarios"][str(item["chosen"])]["artifact"], "369 artifact")
        yield CASES[j], i, rec, z
    rec, z = scale.record(other, 5, 16, fingerprints(scale.sc.FILES))
    require(rec["artifact"] == preset["cases"][16]["artifact"] and scale.REP == 16 and rec["index"] == 0,
            "370 artifact")
    yield CASES[-1], 0, rec, z


def random_tape(label):
    setting = RULE["simulation370" if label == CASES[-1] else "simulation369"]
    draws = np.random.default_rng(setting["seed"]).choice(
        [-1., 1.], size=(setting["n"], RULE["burn"]+setting["post"], 8))
    if label == CASES[-1]:
        require(np.array_equal(draws, scale.tape()), "Original 370 sign histories")
    else:
        require(setting["seed"] == cone.P["seed"] and setting["n"] == cone.P["reps"],
                "Original 369 sign histories")
    return draws


def witness(g, y, X):
    """Return feasible factor in original coordinates so an audit need not match QR signs."""
    raw = g/np.sqrt(np.diag(y))[:, None, None]
    scale_vec = np.linalg.norm(raw, axis=(0, 1))
    op = raw/scale_vec
    r = np.linalg.qr(op.reshape(-1, op.shape[-1]), mode="r")
    eigen, vectors = np.linalg.eigh(.5*(X+X.T))
    require(eigen.min() > -1e-9, "PSD")
    return np.linalg.solve(r, vectors*np.sqrt(np.maximum(eigen, 0.)))/scale_vec[:, None]


def simulation(g, sample, actual):
    metrics = np.array([cone.independent(*cone.normed(g, y)) for y in sample])
    require(len(metrics) == 2048 and np.isfinite(metrics).all(), "Unfiltered simulations")
    return dict(n=len(metrics), exceed=int((metrics >= actual).sum()),
                q=np.quantile(metrics, [.05, .5, .95, .99]).tolist()), metrics


def reference(row, c369, c370, i):
    if row["case"] == CASES[-1]:
        close(row["fixed"], c370["cases"][16]["main"]["gaps"]["core"])
    else:
        ref, = [x for x in c369["primary"] if x["index"] == i and x["view"] == "main"
                and x["scale"] == "primary" and x["subset"] == "core"]
        for k in ("lo", "hi", "ind"):
            close(row[k], ref[k], RULE["tolerances"]["witness"])


def run(study, local, other, weekly):
    require(cone.B == 20 and cone.H == 17 and N == 16, "Existing finite calendar")
    c369, c370 = check.validate(read(cone.OUT)), read(scale.OUT)
    check_hashes(c370, scale.FILES)
    source = read(week.OUT)
    check_hashes(source, week.FILES)
    require(source == read(weekly/"audit.json"), "Same week file")
    pairs = rows(weekly/"pairs.csv", source["local_sha256"]["pairs.csv"])
    table = cone.stats.split.load(study)[RULE["rank"]]
    ranges = masks(table, pairs)
    transform = calendar(ranges)
    data = observations(table, transform)
    targets = {k: dict(df=t[1], ds=ds(data["spot_close"][k])) for k, t in transform.items()}
    details, artifacts, benchmark, draws = [], {}, {}, {}
    proofs = []
    for label, index, rec, z in policy(local, other, c370):
        artifacts[label] = rec["artifact"]
        g0 = cone.design(z, 1, True)
        paths = cone.stats.screen.simulate(z, index, random_tape(label))
        raw = cone.values(paths[:, :17], 1, True)
        require(raw.shape == (2048, N, 6), "Calendar draw shape")
        benchmark[label] = {}
        for key, projector in transform.items():
            g = coefficients(g0, projector)
            original = np.einsum("ita,jta->ij", g, g)
            for clock, all_y in data.items():
                y = all_y[key]
                fitted, X, V = cone.score(g, y, "core")
                fixed = scale.distance(y, original, list(range(6)))
                row = dict(case=label, mask=key, clock=clock, fixed=fixed, **fitted)
                require(fitted["lo"] <= fixed + 1e-8, "Fixed relaxation")
                details.append(row)
                proofs.append(dict(case=label, mask=key, clock=clock,
                                   factor=witness(g, y, X).tolist(), dual=V.tolist()))
                if clock == "spot_close":
                    if key == "all":
                        reference(row, c369, c370, index)
                    block, values = simulation(g, empirical(raw, projector), row["ind"])
                    if key == "all" and label != CASES[-1]:
                        prev = c369["simulations"][CASES.index(label)]
                        require(prev["exceed"] == block["exceed"] and
                                abs(np.asarray(prev["levels"])-block["q"]).max() < 1e-8, "369 replay")
                    benchmark[label][key] = block
                    draws[label+"_"+key] = values
        print(label, "calendar projections complete", flush=True)
    require(len(details) == len(proofs) == 105 and len(draws) == 35, "Fixed comparisons")
    scored = []
    for row in details:
        if row["clock"] != "spot_close":
            continue
        mask, label = row["mask"], row["case"]
        alternatives = [z["lo"] for z in details if z["mask"] == mask and z["case"] == label
                        and z["clock"] != row["clock"]]
        scored.append({**row, "settle_lo": alternatives[0], "wind_lo": alternatives[1]})
    public = dict(sha256_lf=fingerprints(FILES), id=376, artifacts=artifacts,
                  intervals={k: [r["month"] for r in ranges if r[k]] for k in "HLW"},
                  historical=targets, market=scored, simulation=benchmark,
                  total=len(details), max_width=max(r["hi"]-r["lo"] for r in details),
                  min_floor=min(z["lo"] for z in details))
    output = [{"row": i, **{k: float(v[i]) for k, v in draws.items()}} for i in range(2048)]
    private = {"intervals.csv": ranges, "comparisons.csv": details, "draws.csv": output,
               "witnesses.csv": [dict(case=x["case"], mask=x["mask"], clock=x["clock"],
                                      factor=json.dumps(x["factor"]), dual=json.dumps(x["dual"])) for x in proofs]}
    return public, private


def main():
    p = argparse.ArgumentParser()
    for arg in ("study", "local", "other", "weekly", "out"):
        p.add_argument("--"+arg, type=Path, required=True)
    p.add_argument("--public", action="store_true")
    args = p.parse_args()
    r, t = run(args.study, args.local, args.other, args.weekly)
    result = finish(private_directory(args.out), r, t)
    if args.public:
        write_json(OUT, result)
    else:
        require(result == read(OUT), "Replay mismatch")
    print(r["min_floor"], r["max_width"])


if __name__ == "__main__":
    main()
