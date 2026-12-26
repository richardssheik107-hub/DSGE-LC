"""Synthetic #522 checks. No saved model trees or experiment results are read."""

from collections import Counter
from copy import deepcopy
from itertools import product
import json
import unittest
from unittest.mock import patch

import numpy as np

from scripts.lc_evidence import delivery_horizon_audit as audit


def pair(root, layer):
    paths = list(product(range(8), repeat=layer + 1))
    first = 1 if root >= 4 else -1
    last = np.array([1 if path[-1] >= 4 else -1 for path in paths])
    p = 2 * first + last + .5 * first * last
    q, c = last * first * .5, last * .25
    before = np.column_stack((p, p, first * last, np.zeros(len(paths)), q, c, q-c))
    after = before.copy()
    after[:, 1] *= -2
    return dict(layer=layer, depths=[4, 5], paths=[list(path) for path in paths],
                columns=list(audit.CONTRAST.COLUMNS), dead_zone=audit.CONTRAST.DEAD_ZONE,
                global_error_bound=None,
                vectors=dict(d4=before.tolist(), d5=after.tolist(), delta=(after-before).tolist()))


def transcript(reasons, ix=1, mode="free"):
    start = ["START 2026-12-26T20:18:00.0000000+08:00"]
    stages = [f"{act} {ix} {mode} {r} {p} {reason}"
              for act in ("read", "verify") for (r, p), reason in zip(audit.ATTEMPTS, reasons, strict=True)]
    close = [f"{ix} {mode} {dict(Counter(reasons))}", "FINISHED 2026-12-26T20:19:00.0000000+08:00"]
    return "\n".join(start + stages + close)


class HorizonAudit(unittest.TestCase):
    def test_workflow_requires_both_ordered_replays_and_successful_comparison(self):
        reasons = ["no_acceptance", "missing_four"] + ["accepted"] * 22
        log = transcript(reasons)
        observed, (start, stop) = audit.success_log(log, 1, "free")
        self.assertEqual(observed, reasons)
        self.assertEqual(stop-start, 60)
        with self.assertRaisesRegex(ValueError, "uninterrupted successful"):
            audit.success_log("\n".join(log.splitlines()[:-1]), 1, "free")
        with self.assertRaisesRegex(ValueError, "verify outcome"):
            audit.success_log(log.replace("verify 1 free 1 1 missing_four", ""), 1, "free")
        with self.assertRaisesRegex(ValueError, "matching A/B"):
            audit.success_log(log.replace("verify 1 free 1 1 missing_four",
                                          "verify 1 free 1 1 no_acceptance"), 1, "free")
        with self.assertRaisesRegex(ValueError, "Final comparison"):
            audit.success_log(log.replace("'accepted': 22", "'accepted': 21"), 1, "free")
        lines = log.splitlines()
        out_of_order = "\n".join(lines[:1] + lines[25:49] + lines[1:25] + lines[49:])
        with self.assertRaisesRegex(ValueError, "matching A/B"):
            audit.success_log(out_of_order, 1, "free")

    def test_complete_ordinary_and_delayed_families_use_510_support(self):
        for layer in (0, 1):
            data = audit.score_family([pair(k, layer) for k in range(8)], layer)
            expected = 8 ** (layer + 2)
            self.assertEqual(data["branches"], expected)
            self.assertEqual(data["outcomes"]["output"]["branch_transitions"]["matrix"],
                             [[0, 0, expected//2], [0, 0, 0], [expected//2, 0, 0]])
            self.assertEqual(data["outcomes"]["output"]["first_sign_mean_transitions"]["reversals"], 8)
            self.assertEqual(data["outcomes"]["basis"]["branch_transitions"]["matrix"][1][1], expected)
            self.assertEqual(data["outcomes"]["spot"]["opening_mean"]["directions"],
                             ["near_zero", "near_zero"])
            cov = data["price_output"]
            np.testing.assert_allclose([cov["d4"], cov["d5"], cov["delta"]], [5.25, -10.5, -15.75])
            self.assertEqual(cov["directions"], ["positive", "negative"])
            np.testing.assert_allclose(cov["by_periods"][f"1_{layer + 2}"]["delta"], -.75)
            np.testing.assert_allclose(sum(x["delta"] for x in cov["by_periods"].values()), cov["delta"])
            json.dumps(data, allow_nan=False)

    def test_incomplete_families_preserve_failure_without_branch_or_covariance_scores(self):
        cases = []
        for rank, opening_sign in audit.ATTEMPTS:
            dates = ["2026-02", "2026-03"] if rank == 13 else ["2024-08" if rank == 1 else "2026-11"]
            reason = "missing_four" if rank == 13 and opening_sign == 0 else "accepted"
            vectors = None if reason != "accepted" else {day: pair(opening_sign, int(day == "2026-03"))
                                                          for day in dates}
            cases.append(dict(rank=rank, pair=opening_sign, dates=dates, reason=reason, contrasts=vectors))
        summary = audit.summarize_design(cases)
        self.assertEqual([g["paired"] for g in summary], [8, 7, 8])
        self.assertEqual(summary[1]["available_d4"], 7)
        self.assertEqual(summary[1]["failures"], {"missing_four": 1})
        self.assertEqual([t["comparison"] for t in summary[1]["targets"]], [None, None])
        self.assertEqual(summary[0]["targets"][0]["comparison"]["branches"], 64)

    def test_malformed_complete_family_fails_closed(self):
        baseline = [pair(k, 0) for k in range(8)]
        with self.assertRaisesRegex(ValueError, "eight opening signs"):
            audit.score_family(baseline[:7], 0)
        disordered = deepcopy(baseline)
        disordered[3]["paths"].reverse()
        with self.assertRaisesRegex(ValueError, "path order"):
            audit.score_family(disordered, 0)
        changed = deepcopy(baseline)
        changed[7]["vectors"]["delta"][3][0] += 1
        with self.assertRaisesRegex(ValueError, "Complete paired vectors"):
            audit.score_family(changed, 0)

    def test_blocked_dependency_prevents_any_replay_from_being_opened(self):
        base = audit.ROOT.parent / "fixture_private"
        settings = list(audit.DESIGNS)
        logs = [base / f"{ix}-{mode}.log" for ix, mode in settings]
        samples = {path: transcript(["accepted"] * 24, ix, mode)
                   for path, (ix, mode) in zip(logs, settings, strict=True)}
        samples[logs[-1]] = "\n".join(samples[logs[-1]].splitlines()[:-1])
        with (
            patch.object(audit.Path, "read_bytes", autospec=True,
                         side_effect=lambda path: samples[path].encode("utf8")),
            patch.object(audit, "_read_design") as read_replay,
            self.assertRaisesRegex(ValueError, "uninterrupted successful"),
        ):
            audit.run(base / "archive", logs)
        read_replay.assert_not_called()


if __name__ == "__main__":
    unittest.main()
