"""Portable tests of the #821 historical reader. No licensed rows required."""
import calendar
import copy
import hashlib
import unittest
from unittest.mock import patch

import numpy as np

from scripts.lc_evidence import dispatch_industry_archive as archive
from scripts.lc_evidence.record import digest, months


def fixture():
    """Synthetic rows with independent spot/ore units and one negative route gap."""
    panel = []
    for i, d in enumerate(archive.DATES):
        r = {v[0]: "1" for v in archive.SPEC.values()}
        total = 31 if i < 46 else (30 if i < 68 else 29)
        quotes = 21 if i < 16 else 20
        r.update(month=d, days=str(calendar.monthrange(*map(int, d.split("-")))[1]),
                 lc_spot_cny_t="100", lc_output_total_t=str(total), primary_t="30",
                 lc_output_spodumene_t="12", lc_output_lepidolite_t="11", lc_output_brine_t="7",
                 lc_output_battery_grade_t="10", lc_output_industrial_grade_t=str(total-10+(i < 4)),
                 battery_install_gwh="2.5", lfp_t="42", sc6_cny_t="55", sc6_cif_usd_t="9",
                 sc6_quote_days=str(quotes), lc_spot_quote_days=str(quotes),
                 sc6_matched_days=str(quotes-(d == "2020-05")))
        r.update({f"extra{k}": "" for k in range(31-len(r))})
        panel.append(r)
    base = []
    for i, d in enumerate(archive.CAL_DATES):
        r = dict(month=d, has_inputs=str(int(i < len(panel))))
        r.update({"inputs_"+k: (panel[i][k] if i < len(panel) else "") for k in panel[0] if k != "month"})
        r.update(has_cost=str(int(d in archive.COST)), vintage_gap=str(int(d == "2024-06")))
        r.update({f"opaque{k}": "" for k in range(97-len(r))})
        base.append(r)
    by_month = {r["month"]: r for r in base}
    full = []
    for d in months("2005-01", "2026-12"):
        row = {k: "" for k in base[0]}
        row.update(by_month.get(d, dict(month=d)), has_base_calendar=str(int(d in by_month)))
        full.append(row)
    return full, base, panel


class TestIndustry(unittest.TestCase):
    def test_portable_receipts_and_invalid_edition(self):
        for public, expected in archive.RECEIPTS.items():
            self.assertEqual(digest(public, True), expected)
        with self.assertRaises(ValueError):
            archive.load(None, "C")
        with patch.object(archive, "digest", side_effect=[archive.RECEIPTS[archive.ARCHIVE], "edited"]):
            with self.assertRaisesRegex(ValueError, "receipt"):
                archive._read_signed(archive.ROOT, archive.ARCHIVE, "calendar.csv")

    def test_levels_and_scope(self):
        full, base, panel = fixture()
        selected = archive._join(full, base, panel)
        self.assertEqual(selected, panel)
        with patch.object(archive, "_cpi", return_value=np.ones(69)):
            a = archive._levels(selected)
        self.assertEqual(set(a), set(archive.SPEC))
        self.assertTrue(all(isinstance(v, np.ndarray) and v.shape == (69,) for v in a.values()))
        self.assertEqual(a["days"][1], 29)
        self.assertEqual(a["month"][-1], "2025-09")
        self.assertEqual(a["q"][-1], 29)
        self.assertEqual(a["primary"][-1], 30)
        for name, value in (("p", 100), ("ore", 55), ("install", 2.5), ("lfp", 42)):
            np.testing.assert_array_equal(a[name], value)
        self.assertEqual(archive._coverage(panel, a)["matched_days"], 1395)
        panel[4]["sc6_matched_days"] = panel[4]["sc6_quote_days"]
        with self.assertRaisesRegex(ValueError, "FX coverage"):
            archive._coverage(panel, a)

    def test_all_fields_including_blanks(self):
        full, base, panel = fixture()
        bad = copy.deepcopy(base)
        bad[-1]["opaque1"] = "0"
        with self.assertRaisesRegex(ValueError, "#319"):
            archive._join(full, bad, panel)
        panel[0]["extra0"] = "0"
        with self.assertRaisesRegex(ValueError, "#322"):
            archive._join(full, base, panel)
        with self.assertRaisesRegex(ValueError, "Consecutive"):
            archive._join(full, base, panel[:-1])

    def test_no_repair_or_backfill(self):
        panel = fixture()[2]
        for key, value in (("days", "28"), ("lfp_t", "nan"), ("lc_output_brine_t", "0"),
                           ("primary_t", "31"), ("month", "2020-01"), ("cpi", "1.05")):
            with self.subTest(key=key), patch.object(archive, "_cpi", return_value=np.ones(69)):
                bad = copy.deepcopy(panel)
                bad[1][key] = value
                with self.assertRaises(ValueError):
                    archive._levels(bad)

    def test_original_encoding_and_cpi_anchor(self):
        raw = b'month,value\n2020-01,"a,b"\n'
        self.assertEqual(archive._core_hash([dict(month="2020-01", value="a,b")]),
                         hashlib.sha256(raw).hexdigest())
        self.assertEqual(archive._cpi()[0], 1.)
