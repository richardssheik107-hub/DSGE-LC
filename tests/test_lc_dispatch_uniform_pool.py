"""Synthetic opening-pair summaries for #645."""
from unittest import TestCase

from scripts.lc_evidence import dispatch_uniform_pool as uniform


def fixture():
    return [dict(pair=k, passed=True, four=[0., 1., -8. if k == 0 else 1., 0.],
                 five=[-7. if k == 0 else 1., 3., -1., 0.], six=[2., 2., 1., 0.])
            for k in range(8)]


class DispatchUniformPoolTests(TestCase):
    def test_pool_signed_means_before_directions_and_depth_changes(self):
        result = uniform.pool(fixture())
        self.assertEqual(result, dict(signs=[[0, 1, -1, 0], [0, 1, -1, 0], [1, 1, 1, 0]],
                                      changes=[[0., 2., .875, 0.], [2., 1., 2., 0.]], draws=[1, 8, 0]))

    def test_threshold_endpoints_are_zero_and_only_strict_draws_count(self):
        tol = uniform.TOL
        rows = fixture()
        for r in rows:
            r.update(four=[-tol, tol, -tol, 2 * tol], five=[2 * tol, -2 * tol, -2 * tol, 0.],
                     six=[-2 * tol, 2 * tol, tol, -tol])
        result = uniform.pool(rows)
        self.assertEqual(result['signs'], [[0, 0, 0, 1], [1, -1, -1, 0], [-1, 1, 0, 0]])
        self.assertEqual(result['draws'], [0, 8, 0])

    def test_failed_or_missing_six_step_mean_blocks_aggregation(self):
        rows = fixture()
        rows[2] = dict(pair=2, passed=False)
        self.assertIsNone(uniform.pool(rows))
        rows = fixture()
        rows[7]['six'] = None
        self.assertIsNone(uniform.pool(rows))

    def test_requires_complete_ordered_pairs_and_real_boolean(self):
        rows = fixture()
        for malformed in (rows[:-1], [rows[1], rows[0], *rows[2:]],
                          [dict(rows[0], passed=1), *rows[1:]]):
            with self.subTest(malformed=malformed), self.assertRaisesRegex(ValueError, 'Eight ordered'):
                uniform.pool(malformed)

    def test_rejects_nonfinite_coordinates(self):
        rows = fixture()
        rows[3]['six'][3] = float('nan')
        with self.assertRaisesRegex(ValueError, 'Four finite'):
            uniform.pool(rows)
