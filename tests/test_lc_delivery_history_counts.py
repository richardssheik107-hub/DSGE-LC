"""Synthetic #538 records only."""

from copy import deepcopy
import json
import unittest

from scripts.lc_evidence import delivery_history_counts as counts


class DetailsOnly(dict):
    def __getitem__(self, key):
        if key not in ('id', 'denom', 'details'):
            raise AssertionError('Out-of-scope input accessed')
        return super().__getitem__(key)


def fixture(n=7):
    details = {}
    for i in range(n):
        opening = f'opening-canary-{i}'
        tested = {key: 'compatible' for key in counts.QUANTITY_FIELDS}
        variants = {v: {k: dict(tested) for k in counts.CUSTODY} for v in counts.VARIANTS}
        variants['point']['full']['joint_status'] = 'missing' if i == 0 else 'contradicted'
        variants['point']['full']['with_current_status'] = variants['point']['full']['joint_status']
        status = 'contradicted' if i == 0 else 'mismatch' if i == 1 else 'compatible'
        target = dict(parent_nodes=8, nodes=64, parent_corners=i, corners=(0 if not i else 3),
                      positive_multipliers=(i > 0) * 2,
                      change_per_anchor_output=dict.fromkeys(counts.STOCKS, (-1., 0., 1.)[i % 3]))
        details[opening] = {
            'quantity': dict(month=opening, denom='ratio', current_output_status='compatible',
                             variants=variants, denominator=12345.67),
            'resources': dict(id=537, denom='ratio', branch='initial', status=status,
                              passed=status == 'compatible', false_exclusion=status == 'contradicted',
                              initial_status='contradicted' if i == 0 else 'compatible',
                              union_status='compatible', history_status=None, actual_bill=12345.67),
            'stock': dict(id=536, denom='ratio', measured_month=opening,
                          measurement={'bridge_per_anchor_output': {'flexible_difference': -0.5,
                                                                     'protected_difference': 0.5}},
                          targets={f'target-canary-{i}': target}),
        }
    return DetailsOnly(id=538, denom='ratio', details=details, scored=object(),
                       sha256_lf={'private-canary': 'fingerprint-canary'})


class TestHistoryCounts(unittest.TestCase):
    def test_projection_does_not_access_scored_or_copy_private_fields(self):
        a = fixture()
        before = deepcopy(a['details'])
        z = counts.summary(a)
        self.assertEqual(a['details'], before)
        payload = json.dumps(z, allow_nan=False)
        for secret in ('canary', '12345', 'denom', 'scored', 'sha256', 'initial_status'):
            self.assertNotIn(secret, payload)

        def check_leaves(obj):
            if isinstance(obj, dict):
                for val in obj.values():
                    check_leaves(val)
            elif obj is not None:
                self.assertIs(type(obj), int)
                self.assertGreaterEqual(obj, 0)

        check_leaves(z)

    def test_quantities_and_resource_statuses_remain_separate(self):
        z = counts.summary(fixture())
        point = z['quantity']['precision_and_custody']['point']
        self.assertEqual(point['full']['prior_stock']['compatible'], 7)
        self.assertEqual(point['full']['joint_stock_output_plan']['tested'], 6)
        self.assertEqual(point['full']['joint_stock_output_plan']['contradicted'], 6)
        self.assertEqual(point['flexible']['joint_stock_output_plan']['compatible'], 7)
        resources = z['resources']
        self.assertEqual(resources['actual_initial_recovery']['mismatch'], 1)
        self.assertEqual(resources['actual_initial_recovery']['contradicted'], 1)
        self.assertEqual(resources['alternative_union']['compatible'], 7)
        self.assertEqual(resources['signed_history']['tested'], 0)
        self.assertIsNone(resources['signed_history']['compatible'])

    def test_stock_uses_target_counts_and_current_anchor_normalized_directions(self):
        z = counts.summary(fixture())['stock']
        self.assertEqual(z['covered_targets'], 7)
        self.assertEqual(z['corner_targets'], dict.fromkeys((
            'target_parent_with_corner', 'target_child_with_corner',
            'target_child_with_positive_multiplier'), 6))
        self.assertEqual(z['target_mean_change']['physical'], dict(tested=7, down=3, flat=2, up=2))
        self.assertEqual(z['fixed_cover_bridge']['flexible']['down'], 7)
        self.assertEqual(z['fixed_cover_bridge']['protected']['up'], 7)

    def test_small_or_empty_support_has_null_dispositions_and_explicit_n(self):
        for n in (0, 5):
            z = counts.summary(fixture(n))
            self.assertEqual(z['covered_openings'], n)
            self.assertEqual(z['quantity']['current_output'],
                             dict(tested=n, compatible=None, ambiguous=None, contradicted=None))
            self.assertEqual(z['stock']['covered_targets'], n)
            self.assertTrue(all(value is None for value in z['stock']['corner_targets'].values()))

    def test_wrong_family_duplicate_target_and_invalid_flags_fail_closed(self):
        a = fixture()
        rows = list(a['details'].values())
        rows[0]['stock']['denom'] = 'level'
        with self.assertRaisesRegex(ValueError, 'normalization'):
            counts.summary(a)
        rows[0]['stock']['denom'] = 'ratio'
        original = rows[1]['stock']['targets']
        rows[1]['stock']['targets'] = rows[0]['stock']['targets']
        with self.assertRaisesRegex(ValueError, 'Unique'):
            counts.summary(a)
        rows[1]['stock']['targets'] = original
        rows[0]['resources']['passed'] = True
        with self.assertRaisesRegex(ValueError, 'recovery disposition'):
            counts.summary(a)

    def test_rejects_unknown_status_and_nonfinite_or_injected_stock_sign(self):
        a = fixture()
        first = next(iter(a['details'].values()))
        first['quantity']['current_output_status'] = 'injected-private-data'
        with self.assertRaisesRegex(ValueError, 'Current output status'):
            counts.summary(a)
        first['quantity']['current_output_status'] = 'compatible'
        next(iter(first['stock']['targets'].values()))['change_per_anchor_output']['physical'] = float('nan')
        with self.assertRaisesRegex(ValueError, 'Finite normalized stock'):
            counts.summary(a)


if __name__ == '__main__':
    unittest.main()
