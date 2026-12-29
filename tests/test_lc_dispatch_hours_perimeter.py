import unittest

import numpy as np

from scripts.lc_evidence import dispatch_hours_perimeter as screen


class PerimeterTest(unittest.TestCase):
    def setUp(self):
        self.x = np.array([[100., 40., 60., 0., 0.]]*3)
        self.h = np.zeros_like(self.x)
        self.g = np.array([[.1, -.1]])

    def test_same_physical_rate(self):
        q = np.array([[12., 10., 11.]])
        stock = np.array([[2., 1., 2.]])
        use = np.array([[10., 10.98, 9.99]])
        a, b = screen.net(q, use, stock)
        np.testing.assert_allclose(a, b)
        with self.assertRaises(ValueError):
            screen.net(q, use+.1, stock)

    def test_loss_only_on_observed_opening(self):
        box = screen.perimeter(self.x, self.h, 'center')
        g = np.array([[.01, .01], [0., 0.], [0., .01]])
        np.testing.assert_array_equal(screen.forward(g, box, .99, .99), [True, False, False])
        np.testing.assert_array_equal(screen.forward(g, box, 1., 1.), [False, True, False])
        self.assertTrue(screen.forward(g, box, .99, 1.).all())

    def test_use_same_output_for_two_sides(self):
        self.h[1:, 0] = 10.
        self.x[1:, 3:] = [[1., 3.], [3., 4.]]
        box = screen.perimeter(self.x, self.h, 'printed')
        low, high = screen.flows(self.g, box)
        np.testing.assert_allclose(low, [[6., -15.]])
        np.testing.assert_allclose(high, [[12., -6.]])

    def test_shared_middle_level_and_extension(self):
        self.h[1, 1] = 20.
        box = screen.perimeter(self.x, self.h, 'printed')
        g = np.array([[.1, .1]])
        self.assertFalse(screen.forward(g, box, .99, 1.)[0])
        extra, side = screen.radius(g, box)
        self.assertEqual(side, 4)
        self.assertAlmostEqual(extra, 9.*1.99/(1+.99**2))
        self.assertFalse(screen.forward(g, box, .99, 1., extra-.001)[0])

    def test_total_and_component_prints(self):
        self.h[:, 1:3] = [.5, 1.]
        for mode, step in [('printed', 1.5), ('T', .5), ('quad', 6.)]:
            low, high, *_ = screen.perimeter(self.x, self.h, mode)
            np.testing.assert_allclose(high-low, 2.*step)
        with self.assertRaises(ValueError):
            screen.perimeter(self.x, self.h*0., 'T')

    def test_directions_do_not_splice_histories(self):
        q = np.array([[8., 10., 20.], [8., 10., 20.]])
        use = np.array([[6., 6., 8.], [6., 6., 4.]])
        stock = np.array([[3., 3., 2.], [3., 3., 4.]])
        hit, counts = screen.same_path(q, use, stock, dict(S=1, Q=1, U=1, SQ=-1, UQ=-1))
        self.assertEqual(hit['S'], 1)
        self.assertEqual(counts['SQ'], 1)
        self.assertEqual(counts['S'], 0)

    def test_touch_is_not_a_strict_change(self):
        self.assertEqual(screen.direction(np.array([[1., 2.], [2., 4.]])), 0)
        with self.assertRaises(ValueError):
            screen.direction(np.array([[1., 2.], [4., 3.]]))


if __name__ == '__main__':
    unittest.main()
