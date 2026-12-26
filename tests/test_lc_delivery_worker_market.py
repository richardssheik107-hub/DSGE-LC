"""Synthetic #559-style scores and #557 proposals for the #576 projection."""

import json
from unittest import TestCase, main
from unittest.mock import patch

import numpy as np

from scripts.lc_evidence import delivery_worker_market as worker


def fixture():
    scored, terms = {}, {}
    panel, fitted = {}, {}
    arms = {k: {} for k in worker.ARMS.values()}
    dates = list(worker.DAYS)
    target = np.array([.2, .3])
    prior = np.zeros(2)
    jac = np.eye(2)
    radii = np.ones(2)
    nearest = worker.distance.support.box.inspect(jac, target-prior, radii)
    for i, d in enumerate(dates):
        p = (i + 1) / 10
        panel[d] = dict(spot=p, primary=p, steel=p, stock=-p, basis=p, g=.2, prev=.3, signal=.1)
        opening, layer = worker.market.opening(d)
        means = {
            '544': np.zeros(4),
            '558': np.array([p, p, -p, p]),
            'same_information': [.3, .2, 0., 0.],
            'later_quote': [.4, .2, 0., 0.],
        }
        for k, z in means.items():
            arms[k][d] = dict(month=opening, child_layer=layer-1, branches=8**layer,
                              mean=list(z), cov=np.zeros((4, 4)).tolist())
        terms[d] = dict(request=target.tolist(), unchanged=prior.tolist(), slope=jac.tolist(),
                        radii=radii.tolist(), gap=(target-prior).tolist(), response=nearest)
        fitted[d] = dict(control=nearest['nearest']['control'], target=target.tolist(), models={
            '544': dict(mean_moments=prior.tolist(), error=(prior-target).tolist()),
            '558': dict(mean_moments=target.tolist(), error=[0., 0.]),
        })
    scored.update(id=559, family=558, policy='i1_free', market=panel,
                  coverage=dict(targets=len(dates), dates=dates, missing={}),
                  arms={k: dict(series=v, monthly=dict(n=len(dates), dates=dates)) for k, v in arms.items()},
                  conditioning_fit=dict(n=len(dates), monthly=fitted))
    return scored, terms


class WorkerMarketTests(TestCase):
    def setUp(self):
        self.base = worker.ROOT.parent / 'synthetic-worker-study' / 'private-archive'
        self.flags = {d: i < 6 for i, d in enumerate(worker.DAYS)}

    def test_complete_projection_relabels_only_public_arm_and_reuses_distance(self):
        scored, terms = fixture()
        original = scored['conditioning_fit']['monthly']
        audit = worker.distance._counts(terms, original)
        with patch.object(worker.timing, 'private_flags', return_value=self.flags):
            result = worker.summarize(self.base, 1, 'free', scored, terms)
        self.assertEqual(result['family'], 575)
        self.assertEqual(result['conditioning_distance'], audit)
        self.assertEqual(result['full_window']['months'], 22)
        early = result['early_clock']
        self.assertEqual(early['months'], 6)
        self.assertEqual(early['arms']['575']['mean_stock_down'], 6)
        self.assertEqual(early['arms']['575']['price_output_covariance'],
                         dict(within='zero', between='positive', total='positive'))
        for row in early['scopes'].values():
            self.assertEqual(row['mean_direction_hits']['575']['pq'], 6)
            for gain in row['gains_575'].values():
                self.assertEqual(set(gain.values()), {'positive'})
        encoded = json.dumps(result, allow_nan=False)
        self.assertNotIn('558', encoded)
        for d in worker.DAYS:
            self.assertNotIn(d, encoded)

    def test_missing_one_pair_returns_coverage_only_and_never_loads_economic_inputs(self):
        scored, terms = fixture()
        missing = worker.DAYS[0]
        dates = list(worker.DAYS[1:])
        scored['coverage'].update(dates=dates, missing={missing: {'missing_pairs': [1]}})
        del scored['conditioning_fit']
        del scored['market']
        for arm in scored['arms'].values():
            del arm['series'][missing]
            arm['monthly'] = dict(n=len(dates), dates=dates)
        with patch.object(worker.timing, 'private_flags') as clocks, patch.object(worker.distance, '_counts') as fit:
            result = worker.summarize(self.base, 1, 'free', scored, None)
            clocks.assert_not_called()
            fit.assert_not_called()
        self.assertEqual(result, dict(id=576, family=575, targets=22, common_months=21, missing_months=1))

    def test_claimed_complete_record_with_missing_pair_or_wrong_calendar_fails(self):
        scored, terms = fixture()
        d = worker.DAYS[0]
        scored['arms']['558']['series'][d]['branches'] -= 8
        with self.assertRaisesRegex(ValueError, 'eight authenticated'):
            worker.summarize(self.base, 1, 'free', scored, terms)

    def test_explicit_benchmark_identity_prevents_later_quote_becoming_same_information(self):
        scored, terms = fixture()
        first = worker.DAYS[0]
        scored['arms']['same_information']['series'][first]['mean'] = [.4, .2, 0., 0.]
        with self.assertRaisesRegex(ValueError, 'information date'):
            worker.summarize(self.base, 1, 'free', scored, terms)

    def test_normalized_gain_matches_564_and_undefined_components_stay_null(self):
        actual = np.array([[1., 2., 3., 4.], [2., 1., 4., 3.]])
        baseline = np.zeros((2, 4))
        candidate = actual * .8
        old = worker.sensitivity.scores(actual, dict(zip(('544', '550', '558', 'direct_550', 'direct_558'),
                                                        (baseline, candidate, candidate, baseline, baseline),
                                                        strict=True)), np.ones(2, dtype=bool))
        self.assertEqual(worker.gains(actual, candidate, baseline)['joint'],
                         worker.sign(old['joint_gain']['558_vs_544']))
        actual[:, 1] = 0.
        result = worker.gains(actual, candidate, baseline)
        self.assertIsNone(result['output'])
        self.assertIsNone(result['joint'])
        self.assertEqual(result['spot'], 'positive')


if __name__ == '__main__':
    main()
