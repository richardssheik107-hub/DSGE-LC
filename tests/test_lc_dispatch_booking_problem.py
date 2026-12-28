import unittest
from unittest.mock import patch

import numpy as np

from scripts.lc_evidence import dispatch_booking_problem as booking, dispatch_model
from tests.test_lc_dispatch_defer_problem import factory, original_four


class BookingTests(unittest.TestCase):
    def test_only_parent_control_and_target_state_are_added(self):
        t = factory()
        with dispatch_model.installed(t, 'both'):
            x, v = original_four(t)
            alloc = t.allocation
            for j in (1, 2):
                with self.subTest(j=j):
                    problem = booking.Booking(t, x, v, j)
                    X, V = problem.init(4, problem.seed)
                    expected = t.allocation(x[j], v[j])['ds'].reshape(-1, 8).mean(axis=1)
                    np.testing.assert_array_equal(V[j-1][:, 32], expected/t.m.qref)
                    for i, (a, b) in enumerate(zip(X, V, strict=True)):
                        self.assertEqual(a.shape, (8**i, 27+int(i == j)))
                        self.assertEqual(b.shape, (8**i, 32+int(i == j-1)))
                        np.testing.assert_array_equal(b[:, :32], v[i])
                        if i <= j:
                            np.testing.assert_array_equal(a[:, :27], x[i])
                        z = problem.allocation(a, b)
                        base = t.allocation(a[:, :27], b[:, :32])
                        extras = {'booking'} if i == j-1 else {'booked', 'booking_cost'} if i == j else set()
                        self.assertEqual(set(z)-set(base), extras)
                        if i == j:
                            h = np.repeat(t.m.qref*V[j-1][:, 32], 8)
                            np.testing.assert_array_equal(a[:, 27], h)
                            np.testing.assert_array_equal(z['booked'], h)
                            np.testing.assert_array_equal(z['ds'], base['ds'])
                            np.testing.assert_array_equal(z['booking_cost'], .5*t.m.u*(base['ds']-h)**2)
                            np.testing.assert_array_equal(z['flex_price'], base['flex_price']+t.m.u*(base['ds']-h))
                            moved = t.move(a[:, :27], z).reshape(-1, 27)
                            np.testing.assert_array_equal(X[i+1], moved)
                        else:
                            for name in base:
                                np.testing.assert_array_equal(z[name], base[name])
                    self.assertEqual(t.allocation, alloc)
                    status = problem.measure(X, V)
                    self.assertEqual(len(status['raw']), 5)
                    self.assertEqual(problem.residual, t.residual)

    def test_new_parent_row_is_discounted_using_downstream_consumption(self):
        t = factory()
        with dispatch_model.installed(t, 'both'):
            x, v = original_four(t)
            problem = booking.Booking(t, x, v, 2)
            problem.seed[1][:, -1] *= 1.+np.linspace(-.04, .04, 8)
            problem.seed[2][:, 9] += np.linspace(-.027, .033, 64)
            X, V = problem.init(4, problem.seed)
            z = problem.allocation(X[1], V[1])
            later = problem.allocation(X[2], V[2])
            for scaled in (False, True):
                result = problem.equations(X[1], z, later, scaled)
                legacy = t.equations(X[1], {k: v for k, v in z.items() if k != 'booking'}, later, scaled)
                np.testing.assert_array_equal(result[:, :32], legacy)
                expected = []
                for i, h in enumerate(z['booking']):
                    total = 0.
                    for child in range(8*i, 8*(i+1)):
                        c = z['consumption'][i, 2] / later['consumption'][child, 2]
                        total += t.m.p.beta*c**t.m.p.gamma[2]*t.m.u*(h-later['ds'][child])/8.
                    expected.append(total/(t.m.pref if scaled else 1.))
                np.testing.assert_allclose(result[:, 32], expected, rtol=1.e-13, atol=1.e-15)
            # One additive row only. An earlier original parent sees the same base equations.
            first = problem.allocation(X[0], V[0])
            np.testing.assert_array_equal(problem.equations(X[0], first, z, True),
                                          t.equations(X[0], first, z, True))

    def test_complex_booking_direction_context_cleanup_and_bad_steps(self):
        t = factory()
        with dispatch_model.installed(t, 'both'):
            x, v = original_four(t)
            problem = booking.Booking(t, x, v, 2)
            X, V = problem.init(4, problem.seed)
            step = 1.e-23
            proposed = V[1].astype(complex)
            proposed[4, 32] += 1j*step
            z = problem.allocation(X[1], proposed)
            y = problem.move(X[1], z).reshape(-1, 28)
            direction = np.zeros(64)
            direction[32:40] = t.m.qref
            np.testing.assert_array_equal(y[:, :27].imag, 0.)
            np.testing.assert_allclose(y[:, 27].imag/step, direction, rtol=1.e-14, atol=0.)
            target = problem.allocation(y, V[2])
            np.testing.assert_allclose(target['flex_price'].imag/step, -t.m.u*direction, rtol=1.e-14, atol=0.)

            proposed = V[1].copy()
            proposed[4, 32] = 0.
            with self.assertRaisesRegex(ValueError, 'Strictly positive posted booking'):
                problem.allocation(X[1], proposed)
            alloc = t.allocation
            bad_target = X[2].copy()
            bad_target[:, 27] = 1.e12
            with self.assertRaisesRegex(ValueError, 'Positive marginal receiving price'):
                problem.allocation(bad_target, V[2])
            self.assertEqual(t.allocation, alloc)
            self.assertNotIn('_dispatch_booking_active', vars(t))

    def test_correct_uses_standard_four_step_seed(self):
        t = factory()
        with dispatch_model.installed(t, 'both'):
            x, v = original_four(t)
            problem = booking.Booking(t, x, v, 1)
            with patch.object(booking.live_continuation.Continuation, 'correct', return_value=(x, v)) as core:
                self.assertIs(problem.correct()[0], x)
                core.assert_called_once_with(problem, 4, problem.seed)


if __name__ == '__main__':
    unittest.main()
