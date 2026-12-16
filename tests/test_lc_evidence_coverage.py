"""Re-create the portable view without accessing private simulations."""

import base64
import copy
import unittest
from hashlib import sha256

from scripts.lc_evidence import coverage as c


class Coverage(unittest.TestCase):
    def test_html(self):
        r = c.build()
        self.assertEqual((r["cells"], r["branches"]), (160, 2560))
        self.assertEqual((r["first"], r["continuing"], r["passing_after_failure"]), (44, 260, 60))
        d = c.dataset()
        self.assertEqual(sha256(base64.b64decode(d["input"])).hexdigest(), c.digest(c.TABLE, True))
        self.assertEqual(len(d["histories"]), 16)

    def test_demo_cells(self):
        d = c.dataset()
        v = {(z["j"], z["k"]): z for z in d["cases"]}
        self.assertIsNone(d["histories"][8]["first_h"])
        self.assertEqual(d["histories"][8]["signs"], [1, -1, -1, -1])
        self.assertEqual(v[8, 60]["first_hits"], 8)
        self.assertEqual(v[4, 29]["first_hits"], 2)
        self.assertEqual(v[0, 35]["passes_after_failure"], 8)
        self.assertEqual(min(z["first_h"] for z in d["histories"] if z["failed"]), 29)
        self.assertEqual(d["iid"]["observed_paths"], 512)
        self.assertEqual({z["worst"] for z in v.values()}, {"E35.bond_euler_F", "E35.bond_euler_WID[1]"})

    def test_incomplete(self):
        a = {k: c.read(c.audit(k)) for k in c.KEYS}
        xs = c.rows(c.TABLE)
        with self.assertRaises(ValueError):
            c.check_detail(a, xs[:-1])
        changed = copy.deepcopy(xs)
        changed[0]["ever_failed"] = "1"
        with self.assertRaises(ValueError):
            c.check_detail(a, changed)
        a["horizon"]["policy"] = "other"
        with self.assertRaises(ValueError):
            c.check_detail(a, xs)
