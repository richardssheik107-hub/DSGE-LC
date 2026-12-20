"""Replay frozen D for the local marginal inventory threshold. No estimation or retraining."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import monotonic

import numpy as np

from . import pq_replay, turn_fit, turn_matched_report as matched
from .record import HERE, digest, fingerprints, private_directory, read, require, write_json

SCOPE = HERE / "stock_service_scope.json"
PLAN = read(SCOPE)
FILES = list(dict.fromkeys([SCOPE, Path(__file__).resolve(), *matched.FILES, matched.OUT, *pq_replay.FILES]))
N = 256
T = 29
LIMIT = PLAN["checks"]


def source(lab):
    certified = matched.validate(read(matched.OUT))
    index = lab / "同路径比较/index.json"
    require(certified["accepted"] and certified["D"] == PLAN["weights"]
            and certified["archive"] == PLAN["source"] == digest(index)
            and certified["seed"] == PLAN["seed"], "Wrong matched validation")
    return read(index)["parts"]


def model(base, lab):
    m, meta = turn_fit.load(base, lab)
    matched.suite.replay.check_model(m, meta)
    require(meta["weights"] == PLAN["weights"] and m.ns == 17 and min(m.p.shock_scales) > 0
            and m.p.inventory_survival > 0 and m.p.storage_linear >= 0, "D identity")
    return m


def init(base, lab):
    global frozen, parent
    frozen = model(base, lab)
    parent = lab / "同路径比较"


def evaluate(m, chunk, signs):
    """Preserve every conditional pricing weight, including unobserved branches."""
    z = matched.stock.au.table(chunk)
    require(chunk.shape == (T+1, 67) and signs.shape == (T,)
            and np.array_equal(z["h"]+3, np.arange(33, 63))
            and (z["index"] == 0).all()
            and all(np.isfinite(v).all() for k, v in z.items() if k != "independent")
            and (z["accepted"] == 1).all() and (z["I"] == 0).all()
            and z["debt"].min() > 0 and z["raw_max"].max() <= LIMIT["raw"]
            and abs(z["settlement"]).max() <= LIMIT["settlement"], "Historical support")
    x = chunk[:, -17:]
    c = pq_replay.bounded(m, x)
    y = m.successors(x[:-1], {k: v[:-1] for k, v in c.items()})
    f = pq_replay.bounded(m, y.reshape(-1, m.ns))
    p = m.p
    spot = f["spot"].reshape(T, 16)
    cons = f["consumption"][:, 1].reshape(T, 16)
    require(min(c["consumption"].min(), f["consumption"].min(), spot.min(), z["P"].min(),
                (f["capacity"]-f["q"]).min()) > 0, "Continuation support")
    sdf = p.beta * (c["consumption"][:-1, 1, None]/cons)**p.gamma[1]
    value = p.inventory_survival * sdf * spot
    gap = c["spot"][:-1]+p.storage_linear-value.mean(axis=1)
    rows = np.arange(T)
    checks = [c["spot"]-z["P"], c["forward"]-z["F"], c["bond_price"]-z["bond_price"],
              y[rows, signs]-x[1:], spot[rows, signs]-z["P"][1:],
              spot.mean(axis=1)-z["expected_spot"][:-1], sdf.mean(axis=1)-z["SDF_I"][:-1],
              gap-z["inventory_gap"][:-1]]
    match = max(float(abs(v).max()) for v in checks)
    e22 = (sdf*(spot-z["F"][:-1, None])).mean(axis=1)
    e35 = z["bond_price"][:-1]-sdf.mean(axis=1)
    settle = max(float(abs(v).max()) for v in (z["settlement"], c["settlement_error"], f["settlement_error"]))
    peak = max(float(z["raw_max"].max()), float(abs(e22).max()), float(abs(e35).max()))
    require(np.isfinite(value).all() and gap.min() > 0 and match <= LIMIT["match"]
            and settle <= LIMIT["settlement"] and peak <= LIMIT["raw"], "D replay mismatch")
    return dict(price=z["P"][:-1], gap=gap, value=value, signs=signs,
                errors=np.array([match, settle, peak]))


def task(job):
    name, tape, sha = job
    path = parent / name / "history.npz"
    require(digest(path) == sha, "Path digest")
    with np.load(path, allow_pickle=False) as data:
        require(np.array_equal(tape, data["seq"]) and tuple(data["fields"]) == matched.stock.rp.FIELDS,
                "Path identity")
        return evaluate(frozen, data["data"][30:60], tape[0, 31:60])


def run(base, lab, out, workers):
    start = monotonic()
    parts = source(lab)
    m = model(base, lab)
    signature = fingerprints(FILES)
    jobs = {}
    for _, a, k, pair, seed, tape in matched.suite.tasks():
        name = f"paired{a:02d}_0_{k:04d}"
        rec = parts[name]
        require(pair == k and seed == PLAN["seed"] and not rec["stats"]["failed"]
                and (a, k) not in jobs, "Stratum or failure")
        jobs[a, k] = name, tape, rec["history"]
    require(len(jobs) == N*7, "Coverage")
    private_directory(out)
    hashes = {}
    with ProcessPoolExecutor(workers, initializer=init, initargs=(base, lab)) as pool:
        for arm in range(7):
            group = list(pool.map(task, (jobs[arm, k] for k in range(N)), chunksize=4))
            block = {key: np.stack([r[key] for r in group]) for key in group[0]}
            file = out / f"arm{arm}.npz"
            with file.open("xb") as stream:
                np.savez(stream, **block)
            hashes[file.name] = digest(file)
            print(arm, block["errors"].max(axis=0), round(monotonic()-start, 1), flush=True)
    require(fingerprints(FILES) == signature and source(lab) == parts, "Replay input changed")
    write_json(out / "index.json", dict(sha256_lf=signature, scope=PLAN, files=hashes,
               eps=m.eps.tolist(), fee=m.p.storage_linear, survival=m.p.inventory_survival))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("base", "lab", "out"):
        cli.add_argument("--"+key, type=Path, required=True)
    cli.add_argument("--workers", type=int, default=6)
    run(**vars(cli.parse_args()))
