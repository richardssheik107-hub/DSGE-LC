"""Synthetic checks for the complete-window projection and nonlinear distance census."""

from copy import deepcopy
import unittest
from unittest.mock import patch

import numpy as np

from scripts.lc_evidence import delivery_news_distance as diag


GROUP = 'synthetic'
STAMP = 'f' * 64


def fixture():
    tangent, fitted = {}, {}
    cases = [([.6, .4], [.6, .4]), ([2., .4], [2., .4]), ([.8, .2], [.8, 1.]),
             ([.2, .8], [1.5, .8]), ([.25, 4.e-9], [.25, 0.]), ([0., 2.], [0., 0.])]
    cases.extend([([0., 0.], [0., 0.])] * 16)
    for j, (day, (target, outcome)) in enumerate(zip(diag.DAYS, cases, strict=True)):
        jac = np.eye(2)
        if j == 4:
            jac[1, 1] = 0.
        request = np.asarray(target)
        response = diag.support.box.inspect(jac, request, [1., 1.])
        tangent[day] = dict(request=target, unchanged=[0., 0.], slope=jac.tolist(),
                            gap=target, radii=[1., 1.], response=response)
        fitted[day] = dict(target=target, control=response['nearest']['control'], models={
            '544': dict(mean_moments=[0., 0.], error=(-request).tolist()),
            '558': dict(mean_moments=outcome, error=(np.asarray(outcome) - request).tolist()),
        })
    t = dict(details=tangent, summary=diag.support.summary(tangent), sha256_lf={})
    a = dict(local=STAMP, sha256_lf={},
             audit=dict(attempts=176, accepted=176, retries=0, branches=176 * 18720,
                        max_initial=0., max_raw=0., max_scaled=0.),
             scored=dict(id=559, family=558, policy=GROUP, sha256_lf={},
                         coverage=dict(targets=22, dates=list(diag.DAYS), missing={}),
                         conditioning_fit=dict(n=22, monthly=fitted)))
    return t, a


class NewsDistanceTests(unittest.TestCase):
    @patch.object(diag, 'check_hashes')
    def test_exact_and_tolerant_reach_counts_tradeoffs_and_disclosure(self, check_hashes):
        t, a = fixture()
        result = diag.compare(t, a, deepcopy(a), GROUP, STAMP)
        self.assertEqual(result, dict(
            months=22,
            joint=dict(improved=4, worsened=1, within_change_tolerance=17),
            saturation=dict(any=2, demand=1, materials=1),
            reach=dict(linear_exact=19, linear_within_tolerance=20, actual_within_tolerance=19,
                       linear_exact_and_actual=17, linear_within_tolerance_and_actual=18,
                       linear_outside_tolerance_and_actual=1),
            approximation=dict(actual_below_linear_minimum=1, actual_above_linear_minimum=3,
                               actual_within_linear_minimum_tolerance=18,
                               actual_moments_within_linear_prediction_tolerance=18),
            tradeoff=dict(plan_improved_basis_worsened=1, basis_improved_plan_worsened=1),
        ))
        self.assertEqual(check_hashes.call_count, 3)

    @patch.object(diag, 'check_hashes')
    def test_dual_receipt_difference_forged_binding_missing_and_raw_fail(self, check_hashes):
        t, a = fixture()
        b = deepcopy(a)
        b['audit']['retries'] = 1
        with self.assertRaisesRegex(ValueError, 'independently issued'):
            diag.compare(t, a, b, GROUP, STAMP)
        with self.assertRaisesRegex(ValueError, 'exact #557 receipt'):
            diag.compare(t, a, deepcopy(a), GROUP, '0' * 64)
        a['audit']['accepted'] = 175
        with self.assertRaisesRegex(ValueError, 'eight accepted original pairs'):
            diag.compare(t, a, deepcopy(a), GROUP, STAMP)
        a['audit']['accepted'] = 176
        a['audit']['max_raw'] = 1.e-6
        with self.assertRaisesRegex(ValueError, 'Original replay tolerances'):
            diag.compare(t, a, deepcopy(a), GROUP, STAMP)
        a['audit']['max_raw'] = 0.
        a['scored']['coverage']['dates'].pop()
        with self.assertRaisesRegex(ValueError, 'No missing dates'):
            diag.compare(t, a, deepcopy(a), GROUP, STAMP)

    @patch.object(diag, 'check_hashes')
    def test_control_target_baseline_and_private_moment_error_are_matched(self, check_hashes):
        for key, changed, message in (
                ('control', [0., 0.], 'single registered proposal'),
                ('target', [0., 0.], 'Same dated conditioning targets'),
                ('mean_moments', [.1, -.1], 'Same original moments'),
                ('error', [1., -1.], 'fitting error identity')):
            with self.subTest(key=key):
                t, a = fixture()
                row = a['scored']['conditioning_fit']['monthly'][diag.DAYS[0]]
                place = row['models']['544'] if key in ('mean_moments', 'error') else row
                place[key] = changed
                with self.assertRaisesRegex(ValueError, message):
                    diag.compare(t, a, deepcopy(a), GROUP, STAMP)

    @patch.object(diag, 'check_hashes')
    def test_tangent_certificate_recomputed_even_if_counts_unchanged(self, check_hashes):
        t, a = fixture()
        t['details'][diag.DAYS[1]]['response']['nearest']['distance'] = .99
        with self.assertRaisesRegex(ValueError, 'registered nearest projection'):
            diag.compare(t, a, deepcopy(a), GROUP, STAMP)


if __name__ == '__main__':
    unittest.main()
