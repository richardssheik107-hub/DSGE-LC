import unittest
from scripts.lc_evidence import dispatch_formula_warm as f
from scripts.lc_evidence import dispatch_formula_check as audit


class TestWarm(unittest.TestCase):
    def test_replay(self):
        audit.verify(f.read(f.PUBLIC))

    def test_trigger(self):
        r=f.read(f.PUBLIC)
        self.assertEqual(set(r['cases']),set(f.ref.NEW))
        for v in r['cases'].values():
            self.assertLessEqual(v['warm'],1.e-10)
            self.assertGreater(v['initial'],1.e-8)
            self.assertTrue(v['twin'])

    def test_no_missing(self):
        r=f.read(f.PUBLIC)
        del r['cases'][f.ref.NEW[0]]
        with self.assertRaises(ValueError):
            audit.verify(r)
