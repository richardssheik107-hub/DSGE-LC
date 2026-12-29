"""Synthetic #837 checks. No licensed monthly levels are required."""

import json
from pathlib import Path
import unittest
from unittest.mock import patch

from scripts.lc_evidence import dispatch_industry_stock_history as h


def source(id, byte, listed="2026-12-04", pdf=True):
    return h.Source(id, byte * 64, listed, listed, f"https://example.com/{id}", pdf)


def nominal(month):
    i = h.MONTHS.index(month)
    return 441_123 + i, 24_678 + i, 465_801 + 2 * i


def quote(month, src, tonnes=None, page=12, rank="printed"):
    return h.Print(month, rank, src.source, src, (page,), tonnes or nominal(month))


def histories():
    archive = source("archived", "a")
    separated = source("released", "b")
    old_august = source("old-august", "c", "2023-09-01")
    new_august = source("new-august", "d", "2024-05-01")
    index = source("search-index", "e", pdf=False)
    may_bridge = source("appendix", "f")
    first = [
        quote(m, archive) for m in h.MONTHS if m <= h.HANDOVER[0] and m != h.AUGUST
    ]
    first.extend([
        quote("2023-07", old_august),
        quote(h.AUGUST, old_august),
        quote(h.AUGUST, new_august, (110, 115, 225)),
        quote("2023-09", new_august),
        quote(h.HANDOVER[0], may_bridge, page=15),
        quote(h.HANDOVER[1], may_bridge, page=16),
        quote(h.HANDOVER[1], may_bridge, page=16),  # repeated in both source inventories
        quote(h.HANDOVER[0], index, rank="index"),
        quote(h.HANDOVER[1], index, rank="index"),
    ])
    second = [
        quote(m, separated) for m in h.MONTHS if m >= h.HANDOVER[1] and m != "2025-12"
    ]
    r, d, t = nominal("2025-12")
    second += [
        quote("2025-12", separated, (r, d, t + 1)),
        quote("2025-12", may_bridge, (r, d, t - 8_000)),
    ]
    return first, second


def edge(data, edition, left, right):
    item, = [p for p in data["pairs"][edition] if (p["left"], p["right"]) == (left, right)]
    return item


class PrintedInventoryHistoryTests(unittest.TestCase):
    def test_versions_preserve_both_augusts_and_do_not_splice_early_august(self):
        first, second = histories()
        a, b = [h._compile(first, second, edition) for edition in ("A", "B")]
        self.assertEqual(a, b)
        self.assertEqual(len(a["months"]), 67)
        early, late = h.VERSIONS
        self.assertEqual(a["series"][early][h.AUGUST]["refinery_t"], nominal(h.AUGUST)[0])
        self.assertEqual(a["series"][late][h.AUGUST]["refinery_t"], 110)
        self.assertTrue(edge(a, early, "2023-07", h.AUGUST)["same_print"])
        self.assertFalse(edge(a, late, "2023-07", h.AUGUST)["same_print"])
        self.assertFalse(edge(a, early, h.AUGUST, "2023-09")["same_print"])
        self.assertTrue(edge(a, late, h.AUGUST, "2023-09")["same_print"])

    def test_bridge_uses_evidence_for_both_complete_tuples(self):
        first, second = histories()
        result = h._compile(first, second, "A")
        seam = edge(result, h.VERSIONS[0], *h.HANDOVER)
        witness, = seam["witnesses"]
        self.assertEqual(witness["left_prints"][0]["pages"], [15])
        same_print, = witness["right_prints"]
        self.assertEqual(same_print["pages"], [16])
        self.assertEqual(len(result["index_evidence"]), 2)

        # A source with the same two parts but a different displayed total is not a bridge.
        observed = next(p for p in second if p.month == "2025-12" and p.closes)
        r, d, t = observed.tonnes
        too_short = quote("2025-12", observed.source, (r, d, t - 1))
        self.assertTrue(too_short.closes)
        self.assertFalse(h._matching([too_short], (r, d, t)))

    def test_distinct_raw_pdfs_cannot_share_a_bridge_through_the_same_id(self):
        before = quote("2025-09", source("same-name", "a"))
        after = quote("2025-10", source("same-name", "b"))
        for edition in ("A", "B"):
            with self.subTest(edition=edition):
                self.assertEqual(h._witnesses([before], [after], edition), [])

    def test_failed_identity_is_retained_and_public_output_is_aggregate(self):
        first, second = histories()
        private = h._compile(first, second, "B")
        private["chart_context"] = [{"month": "2025-12", "rank": "chart_context", "locator": "chart, page 22"}]
        (invalid,) = private["rejected_prints"]
        self.assertEqual(invalid["subtotal_minus_parts_t"], -8_000)
        public = h._public(private, {}, {})
        for report in public["versions"].values():
            self.assertEqual(report["one_tonne_printed_difference_months"], 1)
            self.assertEqual(report["september_october_2025_original_pdf_count"], 1)
            self.assertEqual(report["adjacent_pairs"], 66)
        self.assertEqual(public["chart_context_months"], 1)
        self.assertEqual(public["rejected_prints"], 1)
        payload = json.dumps(public)
        for restricted in ("441123", "refinery_t", "downstream_t", "subtotal_t", "example.com", "page 22"):
            self.assertNotIn(restricted, payload)

    def test_clean_observation_required_for_each_month(self):
        first, second = histories()
        second = [p for p in second if p.month != "2025-12" or not p.closes]
        with self.assertRaisesRegex(ValueError, "Expected one complete printed tuple for 2025-12"):
            h._compile(first, second, "A")

    def test_print_requires_signed_pdf_and_literal_month_end(self):
        with self.assertRaisesRegex(ValueError, "Misaligned printed month label"):
            h._observation("2024-02", "2024-02-28", "printed", "item",
                           source("pdf", "a"), "1", ("10", "20", "30"))
        with self.assertRaisesRegex(ValueError, "verified original PDF"):
            h._observation("2024-02", "2024-02-29", "printed", "item",
                           source("index", "b", pdf=False), "1", ("10", "20", "30"))

    def test_raw_receipt_rejects_missing_or_changed_bytes(self):
        arbitrary_path = Path("private-study-fixture")
        with patch.object(Path, "is_file", return_value=False):
            with self.assertRaisesRegex(ValueError, "Missing original artifact"):
                h._verified_file(arbitrary_path, h.LATE, "raw.pdf", "a" * 64, {})
        with patch.object(Path, "is_file", return_value=True), patch.object(h, "digest", return_value="b" * 64):
            with self.assertRaisesRegex(ValueError, "Original artifact digest changed"):
                h._verified_file(arbitrary_path, h.LATE, "raw.pdf", "a" * 64, {})
        with self.assertRaisesRegex(ValueError, "Invalid artifact locator"):
            h._verified_file(arbitrary_path, h.LATE, "../raw.pdf", "a" * 64, {})


if __name__ == "__main__":
    unittest.main()
