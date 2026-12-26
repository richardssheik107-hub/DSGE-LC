"""Synthetic checks of #509 disclosure and independent certificate validation."""

import copy
import contextlib
import io
import json
from pathlib import Path
from tempfile import gettempdir
import unittest
from unittest.mock import patch

import numpy as np

from scripts.lc_evidence import delivery_public_capacity as public


DEST = Path(gettempdir()).resolve() / 'capacity-public-tests' / 'joint'
Q = 'q'
JOINT = 'joint'


def fixed_levels():
    dates = set(public.joint.DATES) | {public.joint.news.market.PRIOR[d] for d in public.joint.DATES}
    return {date: dict(q=(0., 0.), c=(0., 0.)) for date in dates}


def fixed_panel(series, axes):
    dates = list(series)
    n = len(dates) * len(axes)
    moves = [float(series[d][0][j]) for d in dates for j in axes]
    chosen = max(range(n), key=lambda j: abs(moves[j]))
    gap = abs(moves[chosen])
    dual = [0.] * (2*n)
    if gap:
        dual[chosen + (n if moves[chosen] > 0. else 0)] = 1.
    state = 'separated' if gap > public.joint.EPS else 'within_tolerance'
    return dict(dates=dates, coordinates=list(axes), levels=[0.] * ((len(dates)+1)*len(axes)),
                weights=[[1.] for _ in dates], status=state, lo=gap, hi=gap, dual=dual)


def panel_receipts(series):
    return [{name: fixed_panel({d: series[d] for d in group}, axes)
             for name, axes in public.AXES.items()} for group in public.joint.breaks(series)]


def certified_cohort(count):
    dates = public.joint.DATES
    known = dates[:count]
    roots = {d: public.opening_month(d) for d in known}
    good = {d: [{'opening_month': roots[d]}] * 64 for d in known}
    missing = {d: 64 for d in dates[count:]}
    model = {d: dict(opening=roots[d], branches=np.zeros((64, 2)).tolist()) for d in known}
    failures = dict.fromkeys(missing, 'missing_pair')
    case = dict(model=model, failed=failures, observed=count, bands={k: {} for k in public.joint.BANDS})
    return case, good, missing


class PublicCapacity(unittest.TestCase):
    def test_independent_panel_checks_primal_dual_and_classification(self):
        date = public.joint.DATES[0]
        series = {date: [[1., 0.]]}
        cert = fixed_panel(series, (0, 1))
        self.assertEqual(public.verify_panel(series, fixed_levels(), cert, (0, 1)), 'separated')
        changes = {
            'dual': [0., 0., 0., 0.],
            'levels': [1., 0., 0., 0.],
            'weights': [[1.], [1.]],
            'status': 'within_tolerance',
            'dates': [public.joint.DATES[1]],
        }
        for name, value in changes.items():
            with self.subTest(name=name), self.assertRaises(ValueError):
                public.verify_panel(series, fixed_levels(), dict(cert, **{name: value}), (0, 1))

    def test_one_weight_vector_cannot_fit_the_axes_using_different_branches(self):
        date = public.joint.DATES[0]
        support = {date: [[0., 2.], [2., 0.]]}
        valid = dict(dates=[date], coordinates=[0, 1], levels=[0.]*4, weights=[[.5, .5]],
                     status='separated', lo=1., hi=1., dual=[0., 0., .5, .5])
        self.assertEqual(public.verify_panel(support, fixed_levels(), valid, (0, 1)), 'separated')
        fake = dict(valid, status='within_tolerance', lo=0., hi=0., dual=[0.]*4)
        with self.assertRaises(ValueError):
            public.verify_panel(support, fixed_levels(), fake, (0, 1))

    def test_panel_only_releases_merged_block_counts_and_handles_a_missing_month(self):
        first, last = public.joint.breaks(public.joint.DATES)
        series = {date: [[1. if date == last[0] else 0., 0.]]
                  for date in public.joint.DATES}
        result = public.panel_counts(series, fixed_levels(), panel_receipts(series))
        self.assertEqual(result[Q], dict(separated_blocks=1, unresolved=False))
        self.assertEqual(result['c'], dict(separated_blocks=0, unresolved=False))
        self.assertEqual(result[JOINT], dict(separated_blocks=1, unresolved=False))
        serialized = json.dumps(result)
        self.assertTrue(all(date not in serialized for date in [*first, *last]))
        self.assertTrue(all(set(item) == {'separated_blocks', 'unresolved'} for item in result.values()))
        del series[first[1]]
        result = public.panel_counts(series, fixed_levels(), panel_receipts(series))
        self.assertEqual(result[JOINT], dict(separated_blocks=1, unresolved=True))

    def test_validated_band_separates_branch_and_hull_and_rejects_a_forged_count(self):
        date = public.joint.DATES[0]
        branches = np.array([[0., 2.], [2., 0.]])
        point = np.array([1., 1.])
        means = {date: dict(raw=point, prior=branches[0], kernel=branches[1])}
        obs = {date: dict(q=(1., 1.), c=(1., 1.), v_marginal=(0., 0.))}
        model = {date: branches}
        cert = {name: fixed_panel({date: [[0., 0.]]}, axes) for name, axes in public.AXES.items()}
        measured = fixed_levels()
        measured[date] = dict(q=(1., 1.), c=(1., 1.))
        for name, axes in public.AXES.items():
            cert[name]['levels'][-len(axes):] = [1.] * len(axes)
            cert[name]['weights'] = [[.5, .5]]
        original = dict(checks={date: public.joint.test_band(branches, means[date], obs[date])},
                        counts={name: {'compatible': 1} for name in public.FIELDS}, calendar=[cert])
        for name in ('branches', 'prior', 'kernel'):
            original['counts'][name] = {'separated': 1}
        out = public.validate_band(model, means, obs, measured, original)
        self.assertEqual(out['monthly']['hull']['compatible'], 1)
        self.assertEqual(out['monthly']['branches']['separated'], 1)
        self.assertEqual(out['monthly']['v']['compatible'], 1)
        self.assertEqual(out['monthly']['raw']['compatible'], 1)
        mislabeled = copy.deepcopy(original)
        mislabeled['counts']['branches'] = {'compatible': 1}
        with self.assertRaisesRegex(ValueError, 'monthly counts'):
            public.validate_band(model, means, obs, measured, mislabeled)

    def test_independent_hull_check_rejects_modified_witness_and_separator(self):
        model = np.array([[0., 2.], [2., 0.]])
        observed = dict(q=(1., 1.), c=(1., 1.))
        valid = public.joint.region.analyze(model, observed['q'], observed['c'])['hull']
        public.verify_hull(model, observed, valid)
        bad = copy.deepcopy(valid)
        bad['witness']['weights_exact'] = ['3/4', '1/4']
        with self.assertRaisesRegex(ValueError, 'lies in the observed box'):
            public.verify_hull(model, observed, bad)
        observed = dict(q=(0., 0.), c=(0., 0.))
        valid = public.joint.region.analyze(model, observed['q'], observed['c'])['hull']
        public.verify_hull(model, observed, valid)
        valid['separator']['model_min_exact'] = '9'
        with self.assertRaisesRegex(ValueError, 'covers all branches'):
            public.verify_hull(model, observed, valid)

    def test_fewer_than_six_observed_months_only_releases_coverage(self):
        obs = {d: {name: {} for name in public.joint.BANDS} for d in public.joint.DATES}
        probabilities = {k: np.ones((8, 8)) / 64 for k in public.MEANS}
        with (
            patch.object(public.joint.news, 'inspect'),
            patch.object(public.joint.news, 'probabilities', return_value=probabilities),
            patch.object(public, 'validate_band', return_value={'private-field': 'never export'}) as verify,
        ):
            small, good, missing = certified_cohort(5)
            result = public.cohort(small, 489, obs, obs, obs, good, missing)
            self.assertEqual(result, dict(expected_months=10, observed_months=5,
                                          missing_months=5, disclosed=False))
            self.assertEqual(verify.call_count, 2)
            bigger, good, missing = certified_cohort(6)
            with patch.object(public, 'validate_band', return_value={'monthly': {}, 'panel': {}}):
                result = public.cohort(bigger, 489, obs, obs, obs, good, missing)
            self.assertTrue(result['disclosed'])
            self.assertEqual(set(result['bands']), set(public.joint.BANDS))

    def test_cohort_rejects_borrowed_opening_and_missing_record_substitution(self):
        case, good, missing = certified_cohort(8)
        first = public.joint.DATES[0]
        case['model'][first]['opening'] = '1990-01'
        with self.assertRaisesRegex(ValueError, 'signed opening'):
            public.cohort(case, 489, {}, {}, {}, good, missing)
        del case['failed'][public.joint.DATES[-1]]
        with self.assertRaisesRegex(ValueError, 'complete and missing'):
            public.cohort(case, 489, {}, {}, {}, good, missing)

    def test_comparison_output_cannot_inject_private_stdout(self):
        observed = {d: {} for d in public.joint.DATES}
        policies = public.joint.r.keys()
        cases = [dict(ix=i, mode=m) for i, m in policies]

        def compare(*args):
            print('private per-block and per-date output')
            return dict(cases=cases)

        with (
            patch.object(public.joint, 'compare', side_effect=compare),
            patch.object(public.joint.r, 'validate'),
            patch.object(public.joint.data, 'observations', return_value=observed),
            patch.object(public.joint.data, 'levels', return_value={}),
            patch.object(public.joint.news.market, 'panel', return_value={}),
            patch.object(public, 'signed_rows', return_value=({}, {})),
            patch.object(public, 'cohort', return_value=dict(observed_months=0, disclosed=False)),
            contextlib.redirect_stdout(io.StringIO()) as stdout,
        ):
            result = public.run(DEST, 489)
        self.assertEqual(stdout.getvalue(), '')
        self.assertEqual(len(result['rules']), 4)
        self.assertNotIn('private per-block', json.dumps(result))


if __name__ == '__main__':
    unittest.main()
