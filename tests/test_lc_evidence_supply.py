"""Audit all display axes and distinguish a missing bound from an attained zero."""

import copy
import json
import re
import unittest
from hashlib import sha256

from scripts.lc_evidence import supply as s


class Supply(unittest.TestCase):
    def test_public_view(self):
        result = s.build()
        data = s.dataset()
        self.assertEqual(result["versions"], 80)
        summary, html, tables = s.compile_page()
        self.assertEqual(sha256(html).hexdigest(), summary["html_sha256"])
        self.assertFalse(result["new_model_results"])
        self.assertEqual([len(v) for v in tables.values()], [48, 2400, 80])
        page = html.decode("utf8")
        self.assertNotIn("@@DATA@@", page)
        self.assertNotIn("<script src", page)
        self.assertNotIn("fetch(", page)
        match = re.search(r'<script type="application/json" id="data">(.*?)</script>', page)
        self.assertEqual(json.loads(match[1]), data)
        self.assertTrue(
            all(
                (s.MEMO.parent / f).is_file()
                for f in re.findall(r"\]\((?!https:)([^)]+)\)", s.MEMO.read_text("utf8"))
            )
        )

    def test_examples(self):
        d = s.dataset()
        z = s.unique(d["rows"], window="book", lag=0, basis="issuer", opening_fixed=False)
        self.assertAlmostEqual(z["rest"][0], 0.8606588448)
        self.assertEqual(z["cases"], 8)
        self.assertAlmostEqual(z["results"][2]["values"][3][0], 0.0190665692)
        a = s.unique(d["rows"], window="book", lag=0, basis="survey", opening_fixed=True)
        self.assertIsNone(a["results"][2]["threshold"])
        self.assertIsNone(a["rest"])
        k = s.unique(d["routes"], window="book", lag=0, route="with_six")
        self.assertIsNone(k["low"])
        self.assertEqual(k["possible"], 0)
        t = s.unique(d["routes"], window="book", lag=1, route="with_six", begin="inside")
        self.assertEqual(t["possible"], 8)

    def test_inconsistency(self):
        known = s.gather()
        invalid = copy.deepcopy(known)
        invalid["allocation_cover"]["summaries"][0]["lower_by_k"][0][0] = 1.5
        with self.assertRaises(ValueError):
            s.dataset(invalid)
        invalid = copy.deepcopy(known)
        invalid["origin"]["cathodes"].pop()
        with self.assertRaises(ValueError):
            s.dataset(invalid)
        invalid = copy.deepcopy(known)
        invalid["stock_cover"]["shares"][0]["upper"][1] = 0.55
        with self.assertRaises(ValueError):
            s.dataset(invalid)
        with self.assertRaises(ValueError):
            s.unique([{"i": 1}, {"i": 1}], i=1)
