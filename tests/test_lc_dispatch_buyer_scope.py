from fractions import Fraction as F
import unittest

from scripts.lc_evidence import dispatch_buyer_scope as s


class TestBuyerScope(unittest.TestCase):
    def test_one_middle_not_two_favorable_endpoints(self):
        boxes = [(100, 100), (30, 120), (40, 40)]
        # Separate one-month minima are both zero, the joint minimum is not.
        self.assertEqual(s.minimum(boxes, F(1)), (60, (100, 100, 40)))
        self.assertEqual(s.minimum(boxes, F(9, 10)), (41, (100, 90, 40)))
        self.assertRaises(ValueError, s.minimum, boxes[:2], F(1))
        self.assertRaises(ValueError, s.minimum, boxes, F(101, 100))

    def test_clipping_and_loss(self):
        for lo, hi in [(5, 50), (80, 110), (115, 125)]:
            boxes = [(100, 110), (lo, hi), (40, 45)]
            a = F(9, 10)
            opt, levels = s.minimum(boxes, a)
            direct = min(max(0, a*x-y)+max(0, a*y-z)
                         for x in (100, 110) for y in range(lo, hi+1) for z in (40, 45))
            self.assertEqual(opt, direct)
            self.assertTrue(lo <= levels[1] <= hi)
        self.assertEqual(s.minimum([(100, 100), (99, 99), (99, 99)], F(99, 100))[0], 0)

    def test_all_three_classification_intersection(self):
        same = [dict(C=100, O=50), dict(C=90, O=40), dict(C=80, O=40)]
        self.assertEqual(s.free_classification(same, F(1), 2), (102, 116))
        low, high = s.free_classification(same, F(99, 100), 2)
        self.assertLess(low, high)
        # Adjacent ranges touch or overlap but the three-date intersection is empty.
        split = [dict(C=10, O=5), dict(C=15, O=5), dict(C=20, O=5)]
        l, u = s.free_classification(split, F(1), 0)
        self.assertGreater(l, u)
        self.assertRaises(ValueError, s.bounds, split, 'C', 100, .5)

    def test_scope_width_and_conservative_denominator(self):
        panel = [dict(C=100, O=50), dict(C=90, O=60), dict(C=80, O=70)]
        for h in (.5, 2):
            a = s.bounds(panel, 'C', 100, h)
            self.assertEqual(F(a['exit_t']), F(20-2*h))
            self.assertEqual(a['ppm'], int(1000000*F(20-2*h)//F(100+h)))
            b = s.bounds(panel, 'CO', 100, h)
            self.assertEqual(F(b['opening_upper']), F(150+2*h))
            self.assertEqual(b['ppm'], 0)
            self.assertEqual(a['common'], b['common'])
        self.assertRaises(ValueError, s.bounds, panel, 'COO', 100, 2)

    def test_material_rows_are_not_sum_components(self):
        r = {k: [0]*12 for k in (*s.KEYS, s.USE, '传统工碳需求')}
        r[s.USE][2:5] = [-1]*3
        r[s.USE][9:11] = [-1]*2
        r['磷酸锰铁锂产量'][9:11] = [1, 1]
        self.assertEqual(s.revisions(r)['unchanged_and_use_down'], 3)
        self.assertTrue(s.revisions(r)['autumn_only_lmfp_up'])
        r['6系NCM'][9] = -1
        self.assertFalse(s.revisions(r)['autumn_only_lmfp_up'])

    def test_public_and_resealed_inversion(self):
        body = s.read(s.PUBLIC)
        s.verify(body)
        body['rows']['2026-03']['exit_lower_ppm']['CO']['100'] = [1, 0]
        body['fingerprint'] = s.canonical({k: v for k, v in body.items() if k != 'fingerprint'})
        self.assertRaises(ValueError, s.verify, body)


if __name__ == '__main__':
    unittest.main()
