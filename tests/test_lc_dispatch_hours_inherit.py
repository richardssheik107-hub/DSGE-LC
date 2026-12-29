import unittest
import numpy as np
from scripts.lc_evidence import dispatch_hours_inherit as q


class InheritedTests(unittest.TestCase):
    def test_unchanged(self):
        w = np.zeros((8,32))
        v = q.add_child(w,np.ones((1,32)))
        self.assertEqual(np.count_nonzero(v),32)
        np.testing.assert_array_equal(v[3],np.ones(32))
        self.assertFalse(w.any())

    def test_dimensions(self):
        with self.assertRaises(ValueError):
            q.add_child(np.zeros((8,32)),np.zeros(32))

    def test_screen(self):
        for a in (1.e-8,.05,np.nan):
            with self.assertRaises(ValueError):
                q.guard(a,.03)
        q.guard(.002,.03)

    def test_record(self):
        q.verify(q.read(q.PUBLIC))
