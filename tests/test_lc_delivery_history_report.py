"""Synthetic #533 seal and #538 report regressions without licensed witnesses."""

from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from scripts.lc_evidence import delivery_history_replay as replay, delivery_history_report as report
from tests.test_lc_delivery_history_market import Tree, archive as toy_tree


BASE = report.ROOT.parent / "private_history_fixture"
ARCHIVE, REVIEW, OUTPUT = (BASE / name for name in ("source", "review", "report"))
KEY = (1, "free", "ratio")
MONTHS = tuple(f"m{i:02}" for i in range(26))
STAMP = {"fixture": "same"}


def fixtures():
    info = {m: dict(amount=.5, dates=[f"target-{m}"]) for m in MONTHS}
    info[MONTHS[2]]["dates"] = ["2026-02", "2026-03"]
    signed = {}
    for i, m in enumerate(MONTHS):
        status = dict(month=m, covered=i != 0, passed=i >= 2)
        source = dict(key=dict(month=m, **info[m]), passed=status["covered"])
        signed[m] = status, source, dict(passed=status["passed"]) if status["covered"] else None
    return info, signed


class MemoryFiles:
    def __init__(self):
        self.docs = {}

    def read(self, path):
        return deepcopy(self.docs[path])

    def digest(self, path):
        return sha256(json.dumps(self.docs[path], sort_keys=True, allow_nan=False).encode()).hexdigest()

    def write(self, path, content):
        self.docs[path] = deepcopy(content)


class HistoryReport(unittest.TestCase):
    def test_completed_seal_keeps_both_solver_and_independent_failures(self):
        sources, reviews = (report.src.root_folder(base, *KEY) for base in (ARCHIVE, REVIEW))
        fs = MemoryFiles()
        info, signed = fixtures()
        entries, tests = [], []
        for m, (state, note, check) in signed.items():
            a, b = sources / m / "audit.json", reviews / m / "audit.json"
            fs.write(a, note)
            first = dict(month=m, passed=state["covered"], receipt=fs.digest(a))
            fs.write(b, dict(tag=dict(first=first, sha256_lf=STAMP, ix=1, mode="free", denom="ratio",
                                     edition="B"), review=check))
            entries.append(first)
            tests.append(dict(**state, receipt=fs.digest(b)))
        a, b = sources / "index.json", reviews / "index.json"
        fs.write(a, dict(ix=1, mode="free", denom="ratio", entries=entries, sha256_lf=STAMP))
        fs.write(b, dict(id=533, edition="B", ix=1, mode="free", denom="ratio", tests=tests,
                         sha256_lf=STAMP, first=fs.digest(a)))
        with (
            patch.object(replay, "read", side_effect=fs.read),
            patch.object(replay, "digest", side_effect=fs.digest),
            patch.object(replay, "check_hashes"),
        ):
            result = replay.accepted(ARCHIVE, REVIEW, *KEY)
            self.assertEqual(list(result), list(info))
            self.assertFalse(result[MONTHS[0]][0]["covered"])
            self.assertIsNone(result[MONTHS[0]][2])
            self.assertTrue(result[MONTHS[1]][0]["covered"])
            self.assertFalse(result[MONTHS[1]][0]["passed"])
            self.assertTrue(result[MONTHS[2]][0]["passed"])
            fs.docs[reviews / MONTHS[2] / "audit.json"]["review"]["passed"] = False
            with self.assertRaisesRegex(ValueError, "chronology and receipts"):
                replay.accepted(ARCHIVE, REVIEW, *KEY)

    def test_partial_replay_writes_a_case_receipt_but_cannot_create_a_seal(self):
        source = report.src.root_folder(ARCHIVE, *KEY)
        review = report.src.root_folder(REVIEW, *KEY)
        fs = MemoryFiles()
        info, _ = fixtures()
        m = MONTHS[0]
        a = source / m / "audit.json"
        stamp = dict(ix=1, mode="free", sha256_lf=STAMP)
        fs.write(a, dict(key=dict(**stamp, month=m, **info[m], previous="fixture-origin", denom="ratio"),
                         passed=False))
        tree = SimpleNamespace(origin="fixture-origin")
        with (
            patch.object(replay.src, "initialize", return_value=(tree, info, stamp, None, None)),
            patch.object(Path, "is_file", autospec=True, side_effect=lambda p: p == a),
            patch.object(Path, "exists", autospec=True, side_effect=lambda p: p in fs.docs),
            patch.object(replay, "fingerprints", return_value=STAMP),
            patch.object(replay, "read", side_effect=fs.read),
            patch.object(replay, "digest", side_effect=fs.digest),
            patch.object(replay, "write_json", side_effect=fs.write),
            patch.object(replay, "recheck") as recalculation,
            patch("builtins.print"),
        ):
            replay.replay(BASE, BASE, ARCHIVE, REVIEW, *KEY, partial=True)
        recalculation.assert_not_called()
        case = fs.docs[review / m / "audit.json"]
        self.assertIsNone(case["review"])
        self.assertEqual(case["tag"]["edition"], "B")
        self.assertNotIn(review / "index.json", fs.docs)

    def test_recheck_gives_original_saved_arrays_to_independent_checker(self):
        t, x, v = object(), [object()], [object()]
        measures = dict(raw=0., ratio=0., scaled=0., root=3e-12, limit=3e-12, merit=3e-12)
        original = dict(scan=dict(raw=2e-12, scaled=3e-12, branches=74896),
                        scores=measures, margins=[{"n": 1}])
        checked = dict(scan=deepcopy(original["scan"]), limit=measures["root"], passed=True,
                       margins=deepcopy(original["margins"]), errors=dict(target_stock=0., target_normalized=0.),
                       stock=dict(end_stock=1., denominator=2.))
        with (
            patch.object(replay.src, "load", return_value=(x, v)) as load,
            patch.object(replay.check, "verify", return_value=checked) as verify,
        ):
            self.assertIs(replay.recheck(t, original, ARCHIVE, {"amount": .5}, "ratio"), checked)
            load.assert_called_once_with(t, ARCHIVE, original)
            verify.assert_called_once_with(t, x, v, .5, "ratio")
            altered = dict(original, scan=dict(original["scan"], raw=4e-12))
            with self.assertRaisesRegex(ValueError, "Reconstructed conditions"):
                replay.recheck(t, altered, ARCHIVE, {"amount": .5}, "ratio")

    def test_report_retains_missing_samples_and_rebuilds_shared_opening_once(self):
        info, signed = fixtures()
        tree, (x, v) = Tree(), toy_tree()
        proof = dict(origin="fixture-origin")
        survey = {m: dict(cover=item["amount"]) for m, item in info.items()}
        captured = MemoryFiles()

        def score(active, load, calendar, observations, **selection):
            self.assertIs(active, tree)
            self.assertIs(calendar, info)
            self.assertEqual(selection["missing"], {MONTHS[0]: "original", MONTHS[1]: "independent_recheck"})
            for m in MONTHS[:2]:
                self.assertIsNone(load(m))
            saved_x, saved_v = load(MONTHS[2])
            self.assertIs(saved_x, x)
            self.assertIs(saved_v, v)
            # Recompute both target layers on the one shared synthetic opening.
            y = report.results.levels(tree, saved_x, saved_v, .5, "ratio", 1, 3)
            changes = report.results.transitions(y, 2, 2)
            self.assertEqual([len(a) for a in changes], [64, 512])
            return dict(id=535, paths=[len(rows) for rows in changes])

        inputs = lambda file: {"id": 538} if file == report.REG else dict(proof)
        with (
            patch.object(report, "read", side_effect=inputs),
            patch.object(report, "fingerprints", return_value=STAMP),
            patch.object(report, "digest", side_effect=lambda p: p.relative_to(BASE).as_posix()),
            patch.object(report.src, "initialize", return_value=(tree, info, proof, None, None)),
            patch.object(report.replay, "accepted", return_value=signed),
            patch.object(report.previous, "observations", return_value=survey),
            patch.object(report.results.seq.market, "panel", return_value={}),
            patch.object(report, "snapshots", return_value={}),
            patch.object(report.src, "load", return_value=(x, v)) as load,
            patch.object(report, "analyze", return_value={"local_only": True}) as analyze,
            patch.object(report.results, "build", side_effect=score),
            patch.object(report, "private_directory", side_effect=lambda p: p),
            patch.object(report, "write_json", side_effect=captured.write),
            patch("builtins.print"),
        ):
            report.build(BASE, BASE, ARCHIVE, REVIEW, OUTPUT, *KEY, "B")
        wanted = set(MONTHS[2:])
        actual = [c.args[1].name for c in load.call_args_list]
        self.assertEqual(set(actual), wanted)
        self.assertEqual(len(actual), len(wanted))
        self.assertEqual({c.args[3] for c in analyze.call_args_list}, wanted)
        record, = captured.docs.values()
        self.assertEqual(record["edition"], "B")
        self.assertEqual(set(record["details"]), wanted)
        self.assertEqual(set(record["missing"]), set(MONTHS[:2]))
        self.assertEqual(record["scored"]["paths"], [64, 512])

    def test_equal_report_copies_reject_changed_source_or_republished_branch(self):
        fs = MemoryFiles()
        folder = report.src.root_folder(OUTPUT, *KEY)
        result = dict(id=538, ix=1, mode="free", denom="ratio", sha256_lf=STAMP,
                      source="signed source", verified="independent replay", details={MONTHS[0]: {"checks": 2}},
                      missing={MONTHS[1]: "original"}, scored=dict(id=535, counts=[64, 512]))
        a, b = (folder / v / "audit.json" for v in "AB")
        fs.write(a, dict(result, edition="A"))
        fs.write(b, dict(result, edition="B"))
        with (
            patch.object(report, "read", side_effect=fs.read),
            patch.object(report, "check_hashes") as hashes,
        ):
            self.assertEqual(report.compare(OUTPUT, *KEY), result)
            self.assertEqual(hashes.call_args.args[1], report.FILES)
            fs.docs[b]["verified"] = "other witness"
            with self.assertRaisesRegex(ValueError, "Two distinct editions"):
                report.compare(OUTPUT, *KEY)
            fs.docs[b]["verified"] = fs.docs[a]["verified"]
            fs.docs[b]["scored"]["counts"][1] = 64
            with self.assertRaisesRegex(ValueError, "Two distinct editions"):
                report.compare(OUTPUT, *KEY)


if __name__ == "__main__":
    unittest.main()
