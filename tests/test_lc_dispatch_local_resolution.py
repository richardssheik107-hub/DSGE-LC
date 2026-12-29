"""Portable tests of signed endpoint constraints, without licensed data."""
from copy import deepcopy
from datetime import date
import unittest

import numpy as np

from scripts.lc_evidence import dispatch_local_resolution as local


def sample():
    dates = ('2025-02', '2025-03', '2025-05')
    rows = {d: (50., .5, 50., .5, 20., .5, 20., .5) for d in dates}
    issues = {d: (local.levels._previous(d), d) for d in dates}
    return dates, rows, issues


class LocalResolutionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Another test may have initialized HiGHS with a different worker count.
        try:
            from scipy.optimize._highspy._core import _Highs
        except ImportError:
            return
        reset = getattr(_Highs, 'resetGlobalScheduler', None)
        if reset is not None:
            reset(True)
            cls.addClassCleanup(reset, True)

    def test_halfwidth_is_a_two_history_log_diameter(self):
        runs = local.chains(*sample())
        self.assertEqual([len(v) for v, _ in runs], [3, 2])
        self.assertEqual(runs[1][0], ('2025-04', '2025-05'))
        np.testing.assert_allclose(runs[0][1][0], np.log([50.5/49.5, 20.5/19.5]))

    def test_same_date_different_version_or_digits_is_not_a_bridge(self):
        dates, rows, issues = sample()
        with self.assertRaisesRegex(ValueError, 'same issue'):
            local.chains(dates, rows, dict(issues, **{dates[1]: ('revision', dates[1])}))
        for j in range(4):
            wrong = list(rows[dates[1]])
            wrong[(0, 1, 4, 5)[j]] += .01
            with self.subTest(j=j), self.assertRaisesRegex(ValueError, 'same issue'):
                local.chains(dates, dict(rows, **{dates[1]: wrong}), issues)

    def test_overlap_forbids_two_independent_changes(self):
        runs = [(('a', 'b', 'c'), np.ones((3, 2)))]
        design = np.zeros((2, 2, 3))
        design[:, 0, 0] = 2.
        design[:, 1, 0] = (2., -2.)
        # Each one-month claim fits the original width separately. A common
        # midpoint forces twice that width for two same-direction changes.
        for col, expected in ((0, 2.), (1, 1.)):
            system = local.program(design, runs, (col,))
            for sign in (-1., 1.):
                result = local.face(system, 0, sign)
                self.assertAlmostEqual(result['upper'], expected)
                self.assertAlmostEqual(result['lower'], expected)
            forms = local.collapsed(design, runs, (col,))
            self.assertAlmostEqual(abs(forms[:, 0]).max(), expected)
        separate = [(('a', 'b'), np.ones((2, 2))), (('c', 'd'), np.ones((2, 2)))]
        relaxed = local.face(local.program(design, separate, (0,)), 0, 1.)
        self.assertAlmostEqual(relaxed['upper'], 1.)

    def test_cube_not_euclidean_direction(self):
        forms = np.array([[2., -2., 0.], [0., 2., -2.], [0., 0., .25]])
        runs = [(('s', 't'), np.ones((2, 2))) for _ in range(3)]
        design = np.zeros((3, 2, 3))
        design[:, 0, :] = 2.*forms
        row, _ = local.evaluate(design, runs, (0,))
        self.assertEqual(row['isolated'], [2., 2., 2.])
        self.assertEqual(row['classification'], 'hidden')
        self.assertAlmostEqual(row['value'], .2)
        self.assertLess(row['max_error'], 1.e-10)
        design[:, 1, :] = 4.*np.eye(3)
        joint, _ = local.evaluate(design, runs, (0, 1))
        self.assertAlmostEqual(joint['value'], 2.)
        self.assertEqual(joint['classification'], 'separated')

    def test_rank_deficiency_and_decision_boundary(self):
        value, normal = local.geometry(np.array([[1., 2., 3.], [1., 2., 3.]]))
        self.assertEqual(value, 0.)
        self.assertAlmostEqual(abs(normal).max(), 1.)
        self.assertEqual(local.classify(1.+1.e-10), 'boundary')
        with self.assertRaises(ValueError):
            local.classify(np.nan)

    def test_strict_clock_excludes_same_day_and_unknown(self):
        before = date(2026, 3, 4)
        score = date(2026, 3, 13)
        row = dict(d0=date(2026, 2, 20), eve=date(2026, 3, 1), score=score,
                   printed=dict(target_announcement=before),
                   safe={k: before for k in (*local.timing.FIT, 'previous_stock')})
        self.assertTrue(local.eligible(row))
        for k in row['safe']:
            for when in (None, score, date(2026, 3, 14)):
                case = deepcopy(row)
                case['safe'][k] = when
                self.assertFalse(local.eligible(case))

    def test_aggregate_tamper_detection(self):
        body = local.read(local.PUBLIC)
        self.assertEqual(len(local.verify(body)), 64)
        for key, value in (('classification', 'changed'), ('max_error', .1), ('upper', -1.)):
            wrong = deepcopy(body)
            wrong['groups']['full']['steps'][0]['measures']['QS'][key] = value
            with self.assertRaises(ValueError):
                local.verify(wrong)


if __name__ == '__main__':
    unittest.main()
