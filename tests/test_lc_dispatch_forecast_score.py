"""Hand-computed forecast and production diagnostics on a synthetic calendar."""
from copy import deepcopy
from datetime import date, timedelta
from itertools import combinations
import unittest

import numpy as np

from scripts.lc_evidence import dispatch_forecast_inputs as inputs, dispatch_forecast_score as score
from scripts.lc_evidence import dispatch_production_errors as production
from scripts.lc_evidence.record import months


DATES = tuple(d for d in months('2024-08', '2026-06') if d != '2025-04')


def energy_v(branches, actual):
    distance = np.linalg.norm(branches-actual, axis=1).mean()
    spread = sum(np.linalg.norm(a-b) for a in branches for b in branches)/(2*len(branches)**2)
    return distance-spread


def forecast_panel():
    t = np.arange(22, dtype=float)
    w = np.column_stack((.006+t*.001, -.012+t*.002, np.zeros((22, 2))))
    errors = np.column_stack((.017-t*.001, .011+t*.002, -.019+t*.001, .023-t*.003))
    actual = w+errors
    mean = np.column_stack((.004+t*.002, -.014+t*.001, .016-t*.001, -.015+t*.001))
    noise = np.array([.009, -.008, .006, -.005])
    branches = tuple(np.stack((m-noise, m, m+noise)) for m in mean)

    records = {}
    for d in DATES:
        start = date.fromisoformat(d + '-01')
        deadline = start + timedelta(days=9)
        available = (start + timedelta(days=35),) * 4
        records[d] = dict(cutoff=deadline, month_start=start, actual=available, actual_upper=available)
    # Stock publication is unresolved in the strict vintage.
    first = records['2024-08']
    first['actual'] = (*first['actual'][:2], None, first['actual'][3])
    # This historical price/quantity vector lies two natural months before May,
    # across the omitted April, but becomes available exactly at May's cutoff.
    march = records['2025-03']
    late = (records['2025-05']['cutoff'],) * 4
    march['actual'] = march['actual_upper'] = late
    masks = {}
    for label, cutoff, availability in (
        ('valid', 'cutoff', 'actual'),
        ('valid_upper', 'cutoff', 'actual_upper'),
        ('valid_month', 'month_start', 'actual'),
        ('valid_month_upper', 'month_start', 'actual_upper'),
    ):
        masks[label] = inputs._eligibility(DATES, records, cutoff, availability)
    return dict(dates=DATES, actual=actual, w=w, branches=branches, mean=mean, **masks)


def production_panel():
    groups = np.arange(22) % 3
    q0 = np.full(22, 100.)
    q1 = np.array([110., 90., 101.])[groups]
    h = np.array([105., 94., 100.])[groups]
    plan = np.log(h/q0)
    model_plan = plan+np.array([.014, -.029, .009])[groups]
    deviations = np.array([[-.002, .084], [-.023, .037], [.013, .04]])[groups]
    branch_plan = tuple(value+np.array([.08, -.08]) for value in model_plan)
    branches = []
    for p, g in zip(branch_plan, deviations, strict=True):
        a = np.zeros((2, 4))
        a[:, 1] = p+g
        branches.append(a)
    actual = np.zeros((22, 4))
    actual[:, 1] = np.log(q1/q0)
    w = np.zeros((22, 4))
    w[:, 1] = plan
    levels = dict(q0=q0, q1=q1, h=h, q0_half=np.ones(22), q1_half=np.ones(22), h_half=np.ones(22))
    return dict(dates=DATES, actual=actual, w=w, plan=plan, model_plan=model_plan,
                branch_plan=branch_plan, branches=tuple(branches), mean=np.array([a.mean(0) for a in branches]),
                production=levels), deviations


class DispatchForecastScoreTests(unittest.TestCase):
    def test_two_draw_v_statistic_keeps_diagonal_and_exact_marginal_crps(self):
        a = np.array([[0., 0., 0., 0.], [3., 4., 0., 0.]])
        y = np.zeros(4)
        s = score.metrics(a, y, np.array([3., 4., 1., 1.]))
        self.assertEqual(s['n_scenarios'], 2)
        self.assertEqual(s['distance'], 2.5)
        self.assertEqual(s['half_spread'], 1.25)
        self.assertEqual(s['energy'], 1.25)
        self.assertAlmostEqual(s['scaled'], np.sqrt(2.)/4.)
        np.testing.assert_array_equal(s['crps'], [.75, 1., 0., 0.])
        np.testing.assert_array_equal(s['omit'], [1., .75, 1.25, 1.25])
        np.testing.assert_array_equal(s['brier'], [.25, .25, 0., 0.])
        np.testing.assert_array_equal(s['coverage'], [True]*4)
        np.testing.assert_array_equal(s['direction'], [False, False, True, True])
        self.assertFalse(s['joint_sign'])
        self.assertEqual(s['probability'], .5)

    def test_general_exact_scores_include_repeated_draw_multiplicity(self):
        a = np.array([[3., 2., -1., .1], [0., 1., 4., .5], [3., 2., -1., .1], [7., -3., 0., .3]])
        y = np.array([1., 2., 1., .2])
        scale = np.array([1.5, .5, 2., .25])
        expected_crps = np.abs(a-y).mean(0)-sum(abs(p-q) for p in a for q in a)/(2*len(a)**2)
        for sample in (a, np.repeat(a, 3, axis=0), a[::-1]):
            out = score.metrics(sample, y, scale)
            self.assertAlmostEqual(out['energy'], energy_v(a, y), places=13)
            self.assertAlmostEqual(out['scaled'], energy_v(a/scale, y/scale), places=13)
            np.testing.assert_allclose(out['crps'], expected_crps, atol=1.e-14, rtol=0.)
        point = score.metrics(a[[0]], y, scale)
        self.assertEqual(point['half_spread'], 0.)
        np.testing.assert_array_equal(point['crps'], abs(a[0]-y))

    def test_fixed_errors_use_complete_vectors_and_reference_scales(self):
        d = forecast_panel()
        output = score.calculate(d)
        score.check(output)

        err = d['actual']-d['w']
        scale = np.sqrt(np.mean(err[:8]**2, axis=0))
        forecasts = [d['w'][[i]]+err[:8] for i in range(8, 22)]
        expected = np.mean([energy_v(a, d['actual'][i]) for i, a in enumerate(forecasts, 8)])
        scaled = np.mean([energy_v(a/scale, d['actual'][i]/scale) for i, a in enumerate(forecasts, 8)])
        fixed = output['tail']['fixed8']['score']
        self.assertEqual(output['clock']['fixed8']['used'], 112)
        self.assertEqual(fixed['n_scenarios'], 8.)
        self.assertAlmostEqual(fixed['energy'], expected, places=14)
        self.assertAlmostEqual(fixed['scaled'], scaled, places=14)

    def test_no_late_publication_and_no_compressed_calendar_gap(self):
        d = forecast_panel()
        windows = score.masks(d)
        march, may, june = (DATES.index(m) for m in ('2025-03', '2025-05', '2025-06'))
        self.assertTrue(windows['calendar'][may, march])
        self.assertTrue(windows['fixed8'][may, march])
        self.assertFalse(windows['upper'][may, march])
        self.assertFalse(windows['strict'][may, march])
        self.assertTrue(windows['strict'][june, march])
        self.assertTrue(windows['upper'][may, 0])
        self.assertFalse(windows['strict'][may, 0])
        self.assertFalse(windows['calendar'][june, may])

        for row, col in ((june, may), (may, june+1), (may, may)):
            changed = deepcopy(d)
            changed['valid'][row, col] = True
            with self.assertRaisesRegex(ValueError, 'Date-safe lag'):
                score.masks(changed)
        changed = deepcopy(d)
        changed['valid_month'][may, march] = True
        with self.assertRaisesRegex(ValueError, 'Strict releases'):
            score.masks(changed)

    def test_zero_reference_scale_keeps_the_unscaled_panel(self):
        d = forecast_panel()
        d['actual'][:8, 2] = d['w'][:8, 2]
        report = score.calculate(d)
        score.check(report)
        self.assertEqual(report['zero_scale'], ['physical_inventory'])
        self.assertIsNone(report['full']['model']['scaled'])
        self.assertIsNone(report['tail']['fixed8']['score']['scaled'])
        self.assertIsNone(report['tail']['strict']['matched_model']['scaled'])
        self.assertAlmostEqual(report['full']['model']['energy'],
                               np.mean([energy_v(a, y) for a,y in zip(d['branches'],d['actual'],strict=True)]))
        changed = deepcopy(report)
        changed['full']['model']['scaled'] = 0.
        with self.assertRaisesRegex(ValueError, 'Valid exact forecast scores'):
            score.check(changed)

    def test_monthly_comparison_pairs_scores_and_limits_leave_one(self):
        rule = [dict(energy=x) for x in (1., 4., 2.)]
        base = [dict(energy=2.) for _ in range(3)]
        result = score.compare(rule, base)
        self.assertEqual(result, dict(delta=1./3., win=1, loss=1, tie=1, leave_one=[-.5, 1.]))
        self.assertIsNone(score.compare(rule[:1], base[:1])['leave_one'])
        with self.assertRaisesRegex(ValueError, 'same ordered scoring months'):
            score.compare(rule[:1], base)

    def test_portable_clock_checks_a_second_inconsistent_mask_summary(self):
        report = score.calculate(forecast_panel())
        report['clock']['month_strict']['fixed_unverified'] = 0
        report['clock']['month_upper']['fixed_unverified'] = 1
        with self.assertRaisesRegex(ValueError, 'Strict versus upper release coverage'):
            score.check(report)


class DispatchProductionErrorTests(unittest.TestCase):
    def test_joint_mse_and_bias_decomposition_and_leave_two(self):
        d, g = production_panel()
        result = production.calculate(d)
        production.check(result)
        q1 = np.array([int(m[-2:]) <= 3 for m in DATES])
        truth = d['actual'][:, 1]
        observed = truth-d['plan']
        plan_gap = d['model_plan']-d['plan']
        execution = g.mean(1)-observed
        residual = plan_gap+execution
        for key, mask in (('all', q1 | ~q1), ('first_quarter', q1), ('remaining', ~q1)):
            row = result[key]
            self.assertEqual(row['n'], int(mask.sum()))
            self.assertAlmostEqual(row['d_rmse'], np.sqrt(np.mean(residual[mask]**2)))
            self.assertAlmostEqual(row['announcement_rmse'], np.sqrt(np.mean(observed[mask]**2)))
            self.assertAlmostEqual(row['bias'], np.mean(residual[mask]))
            self.assertAlmostEqual(row['plan_bias'], np.mean(plan_gap[mask]))
            self.assertAlmostEqual(row['implementation_bias'], np.mean(execution[mask]))
            self.assertAlmostEqual(row['plan_mse'], np.mean(plan_gap[mask]**2))
            self.assertAlmostEqual(row['implementation_mse'], np.mean(execution[mask]**2))
            self.assertAlmostEqual(row['cross'], 2*np.mean((plan_gap*execution)[mask]))
        rsum, osum = sum(residual**2), sum(observed**2)
        differences = [
            np.sqrt((rsum-residual[i]**2-residual[j]**2)/20)-
            np.sqrt((osum-observed[i]**2-observed[j]**2)/20)
            for i,j in combinations(range(22),2)
        ]
        leave = result['leave_two']
        self.assertEqual(leave['n'], 231)
        self.assertEqual(leave['model_worse'], sum(v > 0. for v in differences))
        self.assertAlmostEqual(leave['minimum'], min(differences))
        self.assertAlmostEqual(leave['maximum'], max(differences))
        leave.update(model_worse=1, minimum=-2., maximum=-1.)
        with self.assertRaisesRegex(ValueError, 'All two-month omissions'):
            production.check(result)

    def test_display_precision_bounds_and_address_paired_implementation(self):
        d, g = production_panel()
        observation = d['actual'][:, 1]-d['plan']
        s = production.calculate(d)['all']
        events = (g > 0.).mean(1)
        self.assertAlmostEqual(s['predicted_positive'], events.mean())
        self.assertAlmostEqual(s['implementation_brier'], ((events-(observation > 0.))**2).mean())
        self.assertEqual(s['observed_above'], 15)
        self.assertEqual(s['observed_below'], 7)
        self.assertEqual(s['certain_above'], 8)
        self.assertEqual(s['certain_below'], 7)
        self.assertEqual(s['inside80'], 8)
        self.assertEqual(s['possible80'], 22)

        # Changing the previous-output denominator moves both log rates by
        # the same amount and leaves the implementation and its precision.
        shifted = deepcopy(d)
        shifted['production']['q0'] *= 1.07
        shifted['plan'] -= np.log(1.07)
        shifted['actual'][:, 1] -= np.log(1.07)
        other = production.calculate(shifted)['all']
        for key in ('observed_above', 'certain_above', 'certain_below', 'inside80', 'possible80',
                    'observed_below', 'implementation_brier', 'announcement_rmse'):
            self.assertAlmostEqual(s[key], other[key])

    def test_refuses_invalid_quantity_precision_or_mismatched_branch_plans(self):
        d, _ = production_panel()
        changed = deepcopy(d)
        changed['production']['h_half'][0] = changed['production']['h'][0]
        with self.assertRaisesRegex(ValueError, 'display half-steps'):
            production.calculate(changed)
        changed = deepcopy(d)
        changed['branch_plan'][0][0] += .01
        with self.assertRaisesRegex(ValueError, 'Matched plan and realization'):
            production.calculate(changed)


if __name__ == '__main__':
    unittest.main()
