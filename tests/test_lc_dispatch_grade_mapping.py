"""Synthetic and portable checks for the fixed #799 projection."""
import copy
from fractions import Fraction
from itertools import product
import unittest

from scripts.lc_evidence import dispatch_grade_mapping as grade


class Mapping(unittest.TestCase):
    def setUp(self):
        self.flat = [[400, 800, 200, 200, 200] for _ in range(3)]

    def both(self, panel):
        first = grade.separation(panel, "A")
        self.assertEqual(first, grade.separation(panel, "B"))
        return first

    def test_same_shares_and_intersection(self):
        rows = [[500, 800, 200, 300, 120], [450, 750, 250, 200, 100], [300, 400, 200, 100, 60]]
        result = self.both(rows)
        self.assertEqual(result["radius"], [0, 1])
        self.assertEqual(result["corners"][grade.CORNERS.index((1, 1, 0, 0))][0], 0)
        self.assertEqual(grade.limits(rows[2]), (100, 200))
        self.assertEqual(grade.limits(rows[0]), (0, 200))

    def test_touch_is_not_rejection(self):
        self.flat[0][0] += 20
        res = self.both(self.flat)
        self.assertEqual(res["radius"], [1, 2])
        self.assertEqual(res["bands"], [[20, 20], [0, 40], [-180, 220]])
        self.flat[0][0] -= 40
        self.assertEqual(self.both(self.flat)["bands"][1], [-40, 0])

    def test_shared_total_and_remainder(self):
        # All four categories together reproduce T. Only B and T move the residual here.
        result = self.both(self.flat)
        self.assertEqual(result["corners"][-1], [0, 16])
        self.assertEqual(result["corners"][0], [0, 8])
        self.assertEqual(result["corners"][1], [0, 40])

    def test_fractional_interior_and_radius(self):
        self.flat[2][0] += 23
        result = self.both(self.flat)
        self.assertEqual(Fraction(*result["radius"]), Fraction(69, 40))
        # Check all shares on an interior grid and both endpoints of every projected error.
        possible = []
        for parts in product((0, 1, 2), repeat=4):
            for errors in product((-4, 4), repeat=5):
                db, dt, ds, dm, dh = errors
                diff = (ds, dm, dh, dt-ds-dm-dh)
                possible.append(2*(69+db)-sum(u*v for u, v in zip(parts, diff, strict=True)))
        self.assertEqual([min(possible), max(possible)], [2*v for v in result["bands"][1]])

    def test_projection_is_not_month_by_month_fit(self):
        self.flat[0][0] += 4
        self.flat[1][0] += 1
        self.assertEqual(self.both(self.flat)["bands"][0], [0, 0])
        self.assertEqual(len({tuple(r[1:]) for r in self.flat}), 1)
        self.assertGreater(len({r[0] for r in self.flat}), 1)

    def test_bad_data(self):
        with self.assertRaises(ValueError):
            grade.limits([20, 100, 50, 30, 21])
        with self.assertRaises(ValueError):
            grade.separation(self.flat[:2], "B")
        with self.assertRaises(ValueError):
            grade.separation(self.flat, "C")

    def test_published(self):
        audit = grade.read(grade.OUT)
        self.assertEqual(grade.verify(audit), audit["fingerprint"])
        stale = copy.deepcopy(audit)
        stale["summary"]["anchor_lower"][0] += 1
        with self.assertRaises(ValueError):
            grade.verify(stale)
        stale["summary"]["matched"]["above"][0] = 0
        stale["fingerprint"] = grade.stamp({k: v for k, v in stale.items() if k != "fingerprint"})
        with self.assertRaises(ValueError):
            grade.verify(stale)


if __name__ == "__main__":
    unittest.main()
