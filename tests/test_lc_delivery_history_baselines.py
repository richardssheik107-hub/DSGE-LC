import copy
import io
import json
from contextlib import redirect_stdout
from pathlib import Path
import sys
import unittest
from unittest.mock import DEFAULT, patch

import numpy as np

from scripts.lc_evidence import delivery_history_baselines as review


def panel():
    schedule = review.inherited.targets()
    actual, days = {}, {}
    for i, (month, entry) in enumerate(schedule.items()):
        actual[month] = dict(spot=np.float64(1.), primary=(-1.) ** i, steel=(-1.) ** (i + 1),
                             stock=-1., basis=1.)
        fresh = {}
        reused = {}
        for name in review.inherited.OUTPUTS:
            observed = review.inherited.expected(actual, month, name)
            fresh[name] = review.inherited.comparison([[1., -1., -1., 1.]], observed)
            reused[name] = review.inherited.comparison([[1., 1., 1., 1.]], observed)
        days[month] = dict(reset={'outputs': fresh}, inherited={'outputs': reused},
                           reset_missing=None, inherited_missing=None, kind=entry['kind'],
                           private_quote='licensed-data-canary')
    return {rule: {'dates': copy.deepcopy(days)} for rule in review.RULES}, actual


class TestDeliveryHistoryBaselines(unittest.TestCase):
    def test_counts_use_branch_mean_and_joint_hits_in_same_month(self):
        cases, actual = panel()
        output = review.price_volume(cases, actual)
        expected = dict(
            reset=dict(n=22, price_match=22, price_and_both_outputs_match=0,
                       output_measures={scope: dict(output_match=11, joint_price_output_match=11)
                                        for scope in review.inherited.OUTPUTS}),
            ordinary_pairs=dict(n=18, reset=dict(price_up_output_down=18, destocking=18),
                                inherited=dict(price_up_output_down=0, destocking=0)),
        )
        self.assertEqual(output, dict.fromkeys(review.RULES, expected))
        serialized = json.dumps(output)
        self.assertNotIn('licensed-data-canary', serialized)
        for month in actual:
            self.assertNotIn(month, serialized)

    def test_direction_ties_and_price_miss_do_not_count_as_joint_match(self):
        cases, actual = panel()
        month = next(iter(actual))
        actual[month]['spot'] = 0.
        for case in cases.values():
            for arm in ('reset', 'inherited'):
                bundle = case['dates'][month][arm]['outputs']
                for scope, row in bundle.items():
                    observed = review.inherited.expected(actual, month, scope)
                    bundle[scope] = review.inherited.comparison([row['mean']], observed)
        for result in review.price_volume(cases, actual).values():
            self.assertEqual(result['reset']['price_match'], 21)
            self.assertEqual(result['reset']['output_measures']['steel']['joint_price_output_match'], 10)
        self.assertEqual(review.sign(review.inherited.sequences.DEAD), 'tie')

    def test_bad_saved_match_or_incomplete_population_is_refused(self):
        cases, actual = panel()
        first = next(iter(cases.values()))['dates']
        entry = next(iter(first.values()))
        entry['reset']['outputs']['primary']['mean_match']['spot'] = False
        with self.assertRaisesRegex(ValueError, 'Mean signs'):
            review.price_volume(cases, actual)
        entry['reset'] = None
        with self.assertRaisesRegex(ValueError, 'Full reset'):
            review.price_volume(cases, actual)

    def test_route_verifier_refuses_mismatched_replicas(self):
        root = Path('fake-private-root').resolve()
        record = dict(id=521, family=489, version='A', cases={k: {} for k in review.RULES})
        with patch.object(review, 'read', side_effect=[record, dict(record, version='B', family=495)]):
            with patch.object(review, 'check_hashes'):
                with self.assertRaisesRegex(ValueError, 'Twin replays'):
                    review.route_coverage(root, 489)

    def test_review_only_opens_cost_after_signoff_and_has_public_only_pins(self):
        repos = review.fingerprints(review.FILES)
        self.assertTrue(all(Path(name).parts[0] in ('scripts', 'references') for name in repos))
        study = review.ROOT.parent / 'test-private-study'
        archive = study / review.read(review.ore.DESIGN)['receipts']['base']
        empty = ('dated_baselines', 'predecessor', 'inverse_order', 'ore_coverage', 'route_coverage')
        with patch.multiple(review, **{name: DEFAULT for name in empty}) as mocks:
            for mock in mocks.values():
                mock.return_value = {}
            with patch.object(review, 'cost_coverage', return_value={'checked': 1}) as check:
                self.assertIsNone(review.review(study, archive, 489)['cost_525'])
                check.assert_not_called()
                self.assertEqual(review.review(study, archive, 489, cost_signed_off=True)['cost_525'],
                                 {'checked': 1})
                check.assert_called_once()

    def test_cli_rejection_does_not_echo_private_paths_to_stdout_or_stderr(self):
        stdout, stderr = io.StringIO(), io.StringIO()
        argv = ['tool', '--family', '489', '--study', 'private', '--base', 'private']
        with patch.object(review, 'review', side_effect=FileNotFoundError('private-path-canary')):
            with patch.object(sys, 'argv', argv), redirect_stdout(stdout):
                with patch.object(sys, 'stderr', stderr), self.assertRaises(SystemExit) as err:
                    review.main()
        self.assertEqual(err.exception.code, 1)
        self.assertEqual(stdout.getvalue(), '')
        self.assertNotIn('private-path-canary', stderr.getvalue())


if __name__ == '__main__':
    unittest.main()
