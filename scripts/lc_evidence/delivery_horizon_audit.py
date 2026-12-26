"""#522. Aggregate complete #515 families after the read and verify workflow."""

import argparse
from ast import literal_eval
from collections import Counter
from contextlib import redirect_stdout
from datetime import datetime
from hashlib import sha256
from io import StringIO
from itertools import product
from pathlib import Path

import numpy as np

from . import delivery_horizon_signs as horizon, delivery_sign_channels as channels
from .record import ROOT, check_hashes, digest, fingerprints, private_directory, read, require, write_json


DOC = ROOT / "references/lc_evidence_delivery_horizon_audit_20261226.json"
FILES = list(dict.fromkeys([*horizon.FILES, Path(channels.__file__).resolve(), DOC, Path(__file__).resolve()]))
RANKS = (1, 13, 26)
ATTEMPTS = list(product(RANKS, range(8)))
DESIGNS = tuple(horizon.r.keys())
CONTRAST = horizon.contrast
OUTCOMES = CONTRAST.COLUMNS[:4]
REASONS = {"missing_four", "no_acceptance", "error", "accepted"}
SIGNS = ("negative", "near_zero", "positive")
ROUNDING = 128 * np.finfo(float).eps


def success_log(text, ix, mode):
    """Recognize only the complete per-design PowerShell workflow transcript."""
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    require(len(lines) >= 3 and lines[0].startswith("START ") and lines[-1].startswith("FINISHED ")
            and sum(line.startswith(("START ", "FINISHED ")) for line in lines) == 2,
            "Require an uninterrupted successful #515 workflow")
    started, completed = [datetime.fromisoformat(lines[i].split(maxsplit=1)[1]) for i in (0, -1)]
    require(started.tzinfo is not None and completed.tzinfo is not None and started <= completed,
            "Dated #515 completion")
    stages, positions = [], []
    for action in ("read", "verify"):
        prefix = f"{action} {ix} {mode} "
        hits = [(i, line[len(prefix):].split()) for i, line in enumerate(lines) if line.startswith(prefix)]
        rows = [row for _, row in hits]
        require(all(len(row) == 3 and row[2] in REASONS for row in rows)
                and [(int(rank), int(pair)) for rank, pair, _ in rows] == ATTEMPTS,
                f"Every registered {action} outcome is present")
        stages.append(rows)
        positions.append([i for i, _ in hits])
    prefix = f"{ix} {mode} "
    require(lines[-2].startswith(prefix) and stages[0] == stages[1]
            and positions[0][-1] < positions[1][0], "Successful matching A/B comparison")
    reasons = [reason for _, _, reason in stages[0]]
    require(literal_eval(lines[-2][len(prefix):]) == dict(Counter(reasons)), "Final comparison counts")
    return reasons, (started.timestamp(), completed.timestamp())


def _directions(values, tolerance):
    return (values > tolerance).astype(int) - (values < -tolerance).astype(int)


def transitions(before, after):
    left, right = [_directions(v, CONTRAST.DEAD_ZONE) + 1 for v in (before, after)]
    counts = np.bincount(left * 3 + right, minlength=9).reshape(3, 3)
    return dict(matrix=counts.tolist(), reversals=int(counts[0, 2] + counts[2, 0]))


def _vectors(contrast, delayed):
    paths = [list(path) for path in product(range(8), repeat=1 + delayed)]
    require(contrast["layer"] == delayed and contrast["depths"] == [4, 5] and contrast["paths"] == paths
            and list(contrast["columns"]) == list(CONTRAST.COLUMNS) and contrast["dead_zone"] == CONTRAST.DEAD_ZONE
            and contrast["global_error_bound"] is None, "Frozen #515 outcomes and path order")
    v = [np.asarray(contrast["vectors"][k], dtype=float) for k in ("d4", "d5", "delta")]
    require(all(x.shape == (len(paths), len(CONTRAST.COLUMNS)) and np.isfinite(x).all() for x in v)
            and np.array_equal(v[1] - v[0], v[2])
            and all(np.allclose(x[:, 4] - x[:, 5], x[:, 6], atol=1e-12, rtol=0.0) for x in v[:2]),
            "Complete paired vectors and quantity/capacity identity")
    return [x[:, :len(OUTCOMES)] for x in v[:2]]


def _label(value, tolerance=CONTRAST.DEAD_ZONE):
    return SIGNS[int(value > tolerance) - int(value < -tolerance) + 1]


def _covariances(d4, d5):
    reports = [channels.decompose(x) for x in (d4, d5)]
    means = [x - report["mean"] for x, report in zip((d4, d5), reports, strict=True)]
    lhs, rhs = [float(report["covariance"][0, 1]) for report in reports]
    different = means[1] - means[0]
    cross = [float(np.mean(u * v)) for u, v in
             ((means[0][:, 0], different[:, 1]), (different[:, 0], means[0][:, 1]),
              (different[:, 0], different[:, 1]))]
    # The comparison tolerance here has square-log units, unlike the branch sign band.
    scales = [float(np.sqrt(m["covariance"][0, 0]) * np.sqrt(m["covariance"][1, 1]))
              for m in reports]
    require(abs(rhs - lhs - sum(cross)) <= ROUNDING * max(*scales, abs(lhs), abs(rhs)),
            "Paired price-output covariance identity")
    by_periods = {}
    for key in reports[0]["by_periods"]:
        old, new = [float(report["by_periods"][key][0, 1]) for report in reports]
        by_periods["_".join(map(str, key))] = dict(d4=old, d5=new, delta=new-old)
    return dict(d4=lhs, d5=rhs, delta=rhs-lhs,
                directions=[_label(value, ROUNDING * scale)
                            for value, scale in zip((lhs, rhs), scales, strict=True)],
                by_periods=by_periods)


def score_family(pairs, delayed):
    """Inputs must be in opening-sign order; the caller verifies their identities."""
    require(len(pairs) == 8 and delayed in (0, 1), "All eight opening signs must pass both replays")
    paths = [_vectors(pair, delayed) for pair in pairs]
    d4, d5 = [np.concatenate([path[j] for path in paths]) for j in range(2)]
    means4, means5 = [a.reshape(8, -1, len(OUTCOMES)).mean(axis=1) for a in (d4, d5)]
    outcomes = {}
    for j, name in enumerate(OUTCOMES):
        a, b = d4[:, j], d5[:, j]
        m, n = float(means4[:, j].mean()), float(means5[:, j].mean())
        outcomes[name] = dict(branch_transitions=transitions(a, b),
                              first_sign_mean_transitions=transitions(means4[:, j], means5[:, j]),
                              max_abs_delta=float(np.max(abs(b-a))),
                              opening_mean=dict(d4=m, d5=n, delta=n-m, directions=[_label(m), _label(n)]))
    return dict(branches=len(d4), outcomes=outcomes, price_output=_covariances(d4, d5))


def summarize_design(cases):
    require([(row["rank"], row["pair"]) for row in cases] == ATTEMPTS, "All ordered opening attempts")
    ranked = []
    known_dates = set(horizon.b.DATES + horizon.a.tail.DATES)
    seen = set()
    for rank in RANKS:
        group = [row for row in cases if row["rank"] == rank]
        dates = group[0]["dates"]
        require(1 <= len(dates) <= 2 and len(set(dates)) == len(dates) and set(dates) <= known_dates and
                seen.isdisjoint(dates) and
                all(row["dates"] == dates and row["reason"] in REASONS and
                    ((row["contrasts"] is not None) == (row["reason"] == "accepted")) for row in group),
                "Same registered dates and reasons across all opening signs")
        seen.update(dates)
        passed = [row["contrasts"] for row in group if row["reason"] == "accepted"]
        require(all(set(row) == set(dates) for row in passed), "Both dated layers retained")
        reasons = Counter(row["reason"] for row in group)
        ranked.append(dict(rank=rank, available_d4=8-reasons["missing_four"], paired=len(passed),
                           failures={k: count for k, count in reasons.items() if k != "accepted"},
                           targets=[
                               dict(date=date, layer=int(date == "2026-03"),
                                    comparison=score_family([row[date] for row in passed],
                                                            int(date == "2026-03")) if len(passed) == 8 else None)
                               for date in dates
                           ]))
    return ranked


def _read_design(archive, ix, mode, reasons, interval):
    folder = horizon.b.group(archive, ix, mode, horizon.D).resolve()
    require(folder.is_relative_to(archive), "The design must stay inside its private archive")
    left, right = (folder / f"replay{v}.json" for v in "AB")
    require(left.resolve().parent == right.resolve().parent == folder and not left.samefile(right),
            "Distinct A and B replay files")
    started, finished = interval
    require(started <= left.stat().st_mtime <= right.stat().st_mtime <= finished,
            "Both replay files must date to the successful workflow")
    rebuilds = [digest(left), digest(right)]
    with redirect_stdout(StringIO()):
        result = horizon.reconcile(archive, ix, mode)
    index = read(folder / "index.json")
    check_hashes(index, horizon.FILES)
    cases = result["cases"]
    require(index["cases"] == [{k: v for k, v in case.items() if k != "contrasts"} for case in cases]
            and [case["reason"] for case in cases] == reasons, "Same frozen trials and successful transcript")
    dated, anchors = [], {}
    for case in cases:
        rank, pair = case["rank"], case["pair"]
        target = folder / f"rank{rank}" / f"pair{pair}" / "audit.json"
        note = read(target)
        require((note["ix"], note["mode"], note["depth"], note["rank"], note["branch"], note["reason"])
                == (ix, mode, horizon.D, rank, 2 * pair + 1, case["reason"])
                and note["sha256_lf"] == result["sha256_lf"] and digest(target) == case["receipt"],
                "Same signed pair, depth and audit")
        anchor = note["month"], note["dates"], note["amount"]
        require(anchors.setdefault(rank, anchor) == anchor, "Fixed opening across sign pairs")
        dated.append(dict(**case, dates=note["dates"]))
    require(rebuilds == [digest(left), digest(right)], "Replay files unchanged during aggregation")
    return summarize_design(dated), anchors, {"index": result["index"], "replays": rebuilds}


def run(archive, logs):
    """Read completed archives and return private paired-family statistics."""
    archive = Path(archive).resolve()
    logs = [Path(log).resolve() for log in logs]
    require(len(logs) == len(DESIGNS) and len(set(logs)) == len(logs)
            and all(not p.is_relative_to(ROOT) for p in [archive, *logs]), "Separate private archive and logs")
    require(read(horizon.reg)["ranks"] == list(RANKS), "Same rankings as #515")
    transcripts = {}
    for (ix, mode), logfile in zip(DESIGNS, logs, strict=True):
        data = logfile.read_bytes()
        encoding = "utf-16" if data.startswith((b"\xff\xfe", b"\xfe\xff")) else "utf-8-sig"
        reasons, interval = success_log(data.decode(encoding), ix, mode)
        transcripts[ix, mode] = reasons, interval, sha256(data).hexdigest()
    reports, sources, anchors = {}, {}, None
    for ix, mode in DESIGNS:
        reasons, interval, stamp = transcripts[ix, mode]
        scored, actual, receipts = _read_design(archive, ix, mode, reasons, interval)
        if anchors is None:
            anchors = actual
        require(anchors == actual, "Same three measured openings for each design")
        name = f"i{ix}_{mode}"
        reports[name] = scored
        sources[name] = dict(**receipts, workflow_log=stamp)
    return dict(id=522, direction_order=list(SIGNS), columns=list(OUTCOMES), designs=reports, source=sources,
                sha256_lf=fingerprints(FILES))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--logs", type=Path, nargs=4, required=True,
                        metavar=("I1_FREE", "I1_NEAR", "I3_FREE", "I3_NEAR"))
    parser.add_argument("--dest", type=Path, required=True)
    args = parser.parse_args()
    require(not args.dest.resolve().is_relative_to(ROOT), "Use a fresh private destination")
    report = run(args.archive, args.logs)
    write_json(private_directory(args.dest) / "audit.json", report)
    print("Verified #522 design count", len(report["designs"]))
