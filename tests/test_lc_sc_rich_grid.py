"""#318. Independently audit the identical inventory inputs to 269, 293 and 317.

--local ORIGINAL EXPANDED SHARDS FIT REPORT checks archived decisions and all
560 equation columns. No policy replay and no training or equilibrium solves.
"""
from pathlib import Path
import sys
import unittest

import numpy as np

from scripts.lc_evidence import sc_rich_grid as grid
from scripts.lc_evidence.record import digest, fingerprints, read, require, rows
from tests import test_lc_sc_repeat as repeat, test_lc_sc_rich_read as rich


LABEL = "separate"
PARTS = ((21, 46, 77, 102), (30, 61, 86), (37, 70, 93))
DATES = sorted(t for block in PARTS for t in block)
VALUES = ["q", "spot", "forward", "inv"]
SIG = ["policy", "correction", "sample"]


def plan():
    p = grid.PLAN
    require(p["split"] == len(PARTS) and p["label"] == LABEL and p["states"] == len(DATES)*8*16*16
            and p["limit"] == 1.e-8 and p["settlement"] == 1.e-12 and grid.L == rich.LABEL
            and list(grid.end.ii.pb.dates()) == repeat.DATES == DATES
            and all(list(part) == DATES[j::3] for j, part in enumerate(PARTS)),
            "Ten dates, three disjoint shards, eight arms and every path and sign")
    repeat.ii.design()
    return next(r for r in repeat.public()["stress"] if r["label"] == LABEL)


def public():
    prev = plan()
    require(grid.OUT.is_file() and rich.rep.OUT.is_file(), "Final #317 and #318 certificates required")
    fit = rich.public()["rule"]
    result = grid.validate(read(grid.OUT))
    _, refs = repeat.references()
    original = refs[LABEL]["audit"]["dates"]
    require(all(result[k] == fit[k] for k in SIG) and result["prior"] == fit["prior"][2] == prev["correction"]
            and fit["policy"] == prev["policy"] and fit["correction"] != prev["correction"]
            and prev["states"] == result["n"] == 20480 and prev["after"] == 0
            and [r["t"] for r in result["blocks"]] == DATES and len({r["file"] for r in result["blocks"]}) == 10,
            "Same fitted rule as #317 and same stress states as #293")
    for r in result["blocks"]:
        # 'before', 'remained' and 'new' use #269 flags, not the #293 zero-failure rule.
        original_count = original[str(r["t"])]["bad"]
        n = r["after"]
        require(r["before"] == original_count and max(0, original_count+n-2048) <= r["remained"]
                <= min(original_count, n) and 0 <= r["new"] <= 2048-original_count
                and all(type(x) is int and 0 <= x <= 256 for x in r["by_arm"])
                and 0 <= r["expanded"] <= 1.e-8 and 0 <= r["cash"] <= r["peak"]
                and np.isfinite([r["peak"], r["cash"], r["floor"]]).all()
                and (n == 0) == (r["peak"] <= 1.e-8 and r["cash"] <= 1.e-12 and r["floor"] > 0)
                and list(r["max_rel"]) == VALUES and np.isfinite(list(r["max_rel"].values())).all()
                and min(r["max_rel"].values()) >= 0. and len(bytes.fromhex(r["file"])) == 32, "Per-date gates")
    expected = {"failures.csv"} if result["failed"] else set()
    require(set(result["local_sha256"]) == expected, "Retain every failure")
    return result


def training(fit, night, result):
    meta = rich.inputs(night, fit)
    rule = read(rich.rep.OUT)["rule"]
    require(rule == {k: meta[k] for k in rule} and all(result[k] == meta[k] for k in SIG)
            and meta["prior"][2] == result["prior"], "Same training inputs, directions and archive")
    return {k: meta[k] for k in SIG}


def shard(root, idx, identity):
    folder = root/str(idx)
    meta = dict(plan=grid.PLAN, sha256_lf=fingerprints(grid.FILES), part=idx, **identity)
    require(read(folder/"done.json") == meta, "All parts must have a signed completion record")
    for pat in ("npz", "json"):
        require({p.stem for p in folder.glob("t*."+pat)} == {f"t{t}" for t in PARTS[idx]},
                "Each date occurs only in its intended shard")
    return meta


def counts(original, candidate):
    # Contingency with rows = original failure flag and columns = current flag.
    table = np.zeros((2, 2), dtype=int)
    np.add.at(table, (original.astype(int), candidate.astype(int)), 1)
    return dict(before=int(table[1].sum()), after=int(table[:, 1].sum()),
                remained=int(table[1, 1]), new=int(table[0, 1]),
                by_arm=np.count_nonzero(candidate, axis=(1, 2)).tolist())


def checkpoint(path, orig_digest, info, t):
    sha = digest(path)
    require(read(path.with_suffix(".json")) == dict(meta=info, t=t, file=sha, source=orig_digest),
            "Block input, configuration and signed file")
    return sha


def block(original, earlier, candidate, t, reference, prior, prior_meta, current_meta):
    x, before, _ = repeat.pressure(original, reference, None, t)
    baseline_hash = checkpoint(earlier, reference["file"], prior_meta, t)
    _, middle, a = repeat.pressure(earlier, None, x, t)
    a.pop("bad")
    require(not middle.any() and prior == dict(t=t, file=baseline_hash, **a, **counts(before, middle)),
            "Expanded comparison and original #269 flags")
    result_hash = checkpoint(candidate, reference["file"], current_meta, t)
    _, after, b = repeat.pressure(candidate, None, x, t)
    b.pop("bad")
    changes, issues = {}, []
    with np.load(earlier, allow_pickle=False) as old, np.load(candidate, allow_pickle=False) as new:
        np.testing.assert_array_equal(old["columns"], new["columns"])
        for key in VALUES:
            u, v = old[key], new[key]
            require(u.min() > 0, "Positive original denominator")
            changes[key] = float((abs(v-u)/u).max())
        if after.any():
            raw, labels = new["raw"], new["columns"]
            for entry in np.flatnonzero(after):
                addr = np.unravel_index(entry, after.shape)
                arm, path, sign = map(int, addr)
                k = int(np.argmax(abs(raw[addr])))
                issues.append(dict(month=t, arm=arm, path=path, sign=sign,
                                   peak=abs(raw[addr][k]), column=labels[k]))
    row = dict(t=t, file=result_hash, **b, **counts(before, after), expanded=a["peak"])
    return row, changes, issues


def local(source, prior, root, fit, out):
    v = public()
    require(read(out/"audit.json") == v, "Public and private pressure report")
    identity = training(fit, source.parent, v)
    shards = [shard(root, idx, identity) for idx in range(3)]
    sources, archives = repeat.references()
    archive = archives[LABEL]
    baseline = next(r for r in read(grid.repeat.OUT)["stress"] if r["label"] == LABEL)
    index = prior/LABEL/"index.json"
    manifest = read(index)
    prev_meta = repeat.metadata(LABEL, sources[LABEL], fingerprints(grid.end.FILES))
    require(digest(index) == baseline["archive"] and manifest["meta"] == prev_meta
            and read(source/"s4_separate"/"audit.json") == archive["audit"], "Both archived control groups")
    failures = []
    for j, (t, r, p) in enumerate(zip(DATES, v["blocks"], manifest["blocks"], strict=True)):
        name = f"t{t}.npz"
        expected, changes, errors = block(source/"s4_separate"/name, prior/LABEL/name, root/str(j % 3)/name,
                                          t, archive["audit"]["dates"][str(t)], p, prev_meta, shards[j % 3])
        require(expected == {k: val for k, val in r.items() if k != "max_rel"}, "All 2048 signed decisions")
        repeat.close([r["max_rel"][k] for k in VALUES], [changes[k] for k in VALUES], 1.e-14)
        failures.extend(errors)
    file = out/"failures.csv"
    require(len(failures) == v["failed"], "Complete flags")
    if failures:
        actual = rows(file, v["local_sha256"][file.name])
        require(actual == [{k: str(x) for k, x in r.items()} for r in failures], "Failure address and equation")
    else:
        require(not file.exists(), "No stale failure report")
    print("Verified all 20480 identical inputs on three rules, all residuals and", len(failures), "failures")


class RichGrid(unittest.TestCase):
    def test_shards(self):
        parent = plan()
        self.assertEqual((parent["before"], parent["after"]), (878, 0))
        self.assertEqual([2048*len(z) for z in PARTS], [8192, 6144, 6144])

    def test_failure_identity(self):
        before = np.zeros((8, 16, 16), bool)
        after = before.copy()
        before[2, 4, 15] = before[7, 3, 4] = True
        after[2, 4, 15] = after[0, 7, 9] = after[0, 8, 9] = True
        self.assertEqual(counts(before, after), dict(before=2, after=3, remained=1, new=2,
                                                     by_arm=[2, 0, 1, 0, 0, 0, 0, 0]))

    def test_certificate(self):
        public()


if __name__ == "__main__":
    if sys.argv[1:2] == ["--local"]:
        local(*map(Path, sys.argv[2:]))
    else:
        unittest.main()
