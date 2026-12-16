import hashlib
import json
import unittest

from scripts.lc_evidence import overview as o


class Overview(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.records, cls.tables, cls.n = o.checked()
        cls.pack = o.compact(cls.records, cls.tables)

    def test_payload_and_exports(self):
        self.assertGreater(self.n, 100)
        self.assertEqual(len(self.pack["files"]), 25)
        self.assertEqual(len(self.pack["account"]), 184)
        self.assertEqual(len(self.pack["param"]), 8)
        rendered = o.render(self.pack).decode("utf8")
        data = json.loads(rendered.split('id="payload">')[1].split("</script>")[0])
        self.assertEqual(data, self.pack)
        self.assertNotIn("<script src=", rendered)
        self.assertNotIn("C:/Users/", rendered)
        for k, raw in data["csv"].items():
            self.assertEqual(
                hashlib.sha256(raw.encode()).hexdigest(), self.records[k]["local_sha256"][o.CSV[k]]
            )

    def test_paired_integrity(self):
        for target, curves in self.pack["panels"].items():
            self.assertEqual(set(curves), set(o.METRICS))
            for values in curves.values():
                self.assertEqual(len(values), 69)
                self.assertAlmostEqual(values[0][0], values[0][4], places=12)
                self.assertTrue(all(v[4] is None for v in values[4:]))
            self.assertTrue(all(v[0] == 0 for v in curves["I"]))
            self.assertEqual(curves["J"][0][0] > 0, target == "demand")
            terms = [x for x in self.pack["account"] if x[:3] == [target, 0, "orders"]]
            self.assertEqual(len(terms), 4)
            self.assertAlmostEqual(
                sum(t[5] for t in terms), 100 * curves["C"][0][4] / curves["Q"][1][4], places=7
            )
            self.assertAlmostEqual(terms[0][5], 40, places=10)

    def test_inconsistent_input_fails_closed(self):
        with self.assertRaises(ValueError):
            o.panel({**self.tables, "branch": self.tables["branch"][:-1]})
        bad = [dict(row) for row in self.tables["response"]]
        bad[0]["M_base"] = "0"
        with self.assertRaises(ValueError):
            o.panel({**self.tables, "response": bad})

    def test_boundary_visibility(self):
        self.assertGreater(self.pack["audit"][-1]["failures"], 0)
        self.assertEqual(self.pack["audit"][2]["failures"], 0)
        self.assertEqual(
            self.pack["span"]["n"] - self.pack["span"]["rank"], self.pack["span"]["restrictions"]
        )

    def test_reproduction(self):
        record = o.build()
        self.assertFalse(record["new_model_results"])
        self.assertEqual(record["html_sha256"], hashlib.sha256(o.render(self.pack)).hexdigest())
