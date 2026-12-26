"""Synthetic portability checks for complete-family #492/#495 score comparisons."""

from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

from scripts.lc_evidence import delivery_rescore as rescore
from tests.test_lc_delivery_news_score import LATE, OBSERVED, branches


news = rescore.news
DATES = news.BOOK.DATES[:7]


def family(dates, corrected=False):
    tables = {d: list(branches(d, True, varying=True)) for d in dates}
    if corrected:
        for date, rows in tables.items():
            for row in rows:
                row["p_planned"] *= 1.01 + row["parent"] / 100.0
                row["c_q"] *= 1.04
    return tables


class DeliveryRescore(unittest.TestCase):
    def test_each_arm_uses_its_own_complete_projection_on_the_same_dates(self):
        old = family([*DATES, LATE])
        corrected = family([*DATES[1:], LATE], corrected=True)
        smaller = {date: rows for date, rows in corrected.items() if date != DATES[1]}
        observed = {date: dict(OBSERVED, steel=.05+pos*.01) for pos, date in enumerate(old)}
        scores, ledger = rescore.study_scores(observed, {"wide": (old, corrected), "tight": (old, smaller)})
        window = scores["wide"]["book"]["steel_all"]
        self.assertEqual((window["available"]["n"], window["common"]["n"]), (6, 5))
        self.assertFalse(window["available"]["complete"])
        self.assertIsNone(scores["tight"]["book"]["steel_all"]["common"])

        first, second = [
            [news.line(view[date], date, "steel", observed[date], True) for date in DATES[1:]]
            for view in (old, corrected)
        ]
        actual, forecast_a, forecast_b = (
            np.array([r["target"] for r in first]),
            np.array([r["pred"]["kernel"] for r in first]),
            np.array([r["pred"]["kernel"] for r in second]),
        )
        expected = news.contrast(actual, forecast_a, forecast_b, DATES[1:])
        self.assertEqual(window["available"]["comparisons"]["kernel"]["news_vs_fixed"], expected)
        self.assertEqual(expected["relative_gain"][0], 0.0)
        self.assertEqual({r["source"] for r in ledger}, {489, 495})
        self.assertFalse(any(r["method"] == "kernel" for r in ledger if r["section"] == "tail"))
        self.assertTrue(all(r["n"] == 64 for r in ledger))

    def test_rejects_partial_first_innovation_support_in_either_arm(self):
        date = DATES[0]
        complete = family([date])
        short = {date: complete[date][:-8]}
        for pair in ((complete, short), (short, complete)):
            with self.assertRaisesRegex(ValueError, "Incomplete or misordered"):
                rescore.study_scores({date: OBSERVED}, {"policy": pair})

    def test_public_summary_suppresses_all_scores_under_six_months(self):
        def report(n):
            return dict(expected=6, n=n, complete=n == 6,
                        comparisons={"prior": {"news_vs_fixed": {"n": n, "joint_gain": .122456,
                                                                   "robust": True}}},
                        private_peak=1685.234)

        for n in range(6):
            safe = rescore.aggregate_window(report(n), 6)
            self.assertEqual(safe, dict(expected=6, paired=n, complete=False, score_disclosed=False))
        safe = rescore.aggregate_window(report(6), 6)
        self.assertTrue(safe["score_disclosed"])
        self.assertEqual(safe["joint_gain_by_method"]["prior"],
                         dict(joint_gain=.122, robust_on_paired_sample=True))
        self.assertNotIn("private_peak", safe)

    def test_legacy_compare_checks_both_inputs_and_returns_coverage_only_for_low_support(self):
        layout = {}
        for section, scopes in news.SCOPES.items():
            layout[section] = {
                f"{scope}_{name}": {"available": dict(n=0, expected=count, complete=False), "common": None}
                for scope in scopes for name, count in news.REFERENCE["windows"].items()
                if (name == "extension") == (section == "tail")
            }
        a = dict(id=492, depth=news.DEPTH,
                 scores={news.REPORT.tag(*k, news.DEPTH): layout for k in news.arrival.keys()},
                 local_sha256={"status.csv": "private hash"}, sources={"file": "private path"})
        first, second = Path("first"), Path("second")
        with (
            patch.object(rescore, "read", return_value=a),
            patch.object(rescore, "check_hashes") as hashes,
            patch.object(rescore, "digest", return_value="private hash"),
        ):
            summary = rescore.compare(first, second)
            self.assertEqual(hashes.call_count, 2)
            self.assertEqual(hashes.call_args.args[1], news.FILES)
            self.assertEqual(summary["arms"], {"fixed": "four_step_neutral", "news": 489})
            self.assertNotIn("private path", str(summary))
            self.assertNotIn("private hash", str(summary))
        with (
            patch.object(rescore, "read", return_value=a),
            patch.object(rescore, "check_hashes"),
            patch.object(rescore, "digest", return_value="mismatched hash"),
            self.assertRaisesRegex(ValueError, "Unchanged private scoring table"),
        ):
            rescore.compare(first, second)

    def test_new_comparison_checks_version_labels_and_binds_callback_sources(self):
        first, second = map(Path, ("first", "second"))
        a = dict(id=495, inputs=[rescore.CLOSURE.relative_to(rescore.ROOT).as_posix()],
                 local_sha256={"status.csv": "table hash"})
        def receipt(path):
            if path.name == "audit.json":
                return a
            return dict(version="A" if path.parent.name == first.name else "B", audit="audit hash")

        def file_hash(path):
            return "audit hash" if path.name == "audit.json" else "table hash"

        with (
            patch.object(rescore, "read", side_effect=receipt),
            patch.object(rescore, "check_hashes") as hashes,
            patch.object(rescore, "digest", side_effect=file_hash),
            patch.object(rescore, "aggregate", return_value={"safe": True}) as aggregate,
        ):
            self.assertEqual(rescore.compare(first, second), {"safe": True})
            self.assertIn(rescore.CLOSURE, hashes.call_args.args[1])
            aggregate.assert_called_once_with(a)
            with self.assertRaisesRegex(ValueError, "Match the declared"):
                rescore.compare(second, first)

    def test_candidate_cannot_fill_missing_signed_root(self):
        date = DATES[0]
        rows = family([date])[date]
        for row in rows:
            row["opening_month"] = "2024-06"
        calendar = {date: dict(section="book", opening_month="2024-06", layer=0)}
        with (
            patch.object(rescore, "fingerprints", return_value={}),
            patch.object(rescore.ARRIVAL, "validate", return_value={"id": 489}) as verify,
            patch.object(rescore.ARRIVAL, "keys", return_value=[(1, "free")]),
            patch.object(rescore.ARRIVAL, "observations", return_value=({}, {date: 8})) as first,
            patch.object(rescore.support, "opening_calendar", return_value=calendar),
            patch.object(rescore.MARKET, "panel", return_value={date: OBSERVED}),
            patch.object(rescore, "private_directory") as dest,
            self.assertRaisesRegex(ValueError, "complete signed #489 parent"),
        ):
            rescore.run(Path("study"), Path("base"), "B", Path("out"), lambda *_: ({date: rows}, {}),
                        [rescore.CLOSURE])
        verify.assert_called_once_with()
        self.assertEqual(first.call_args.kwargs["report"], {"id": 489})
        dest.assert_not_called()


if __name__ == "__main__":
    unittest.main()
