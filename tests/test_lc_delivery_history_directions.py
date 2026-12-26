"""Synthetic release-schema and suppression tests for #539."""
from copy import deepcopy
import json
import unittest

from scripts.lc_evidence import delivery_history_directions as d


FINGERPRINT = 'MOCK_FINGERPRINT'
PRIVATE_PATH = 'X:/mock/restricted'
RAW_VALUE = 987654321.345678
PRIVATE_TEXT = 'MOCK_ROW'


def gains(n):
    return dict(n=n, joint_gain=-.0004, relative_gain=[-.001, .001, 0., 0.],
                linked_wins=17, raw=RAW_VALUE, private=PRIVATE_TEXT)


def fixture(dates=None):
    days = d.market.seq.DAYS if dates is None else dates
    days = list(days)
    n = len(days)
    hit_group = {k: n-1 if n else 0 for k in d.GROUPS}
    scopes = {
        q: dict(forecast=dict(direction_hits=deepcopy(hit_group), mean_absolute_error=RAW_VALUE),
                direct=dict(direction_hits=deepcopy(hit_group), relative_rmse=RAW_VALUE),
                covariance=.01 if q == 'primary' else -.1, direct_to_model=gains(n))
        for q in d.SCOPES
    }
    means = dict(n=n, dates=days, price_up=n, stock_down=n, price_up_stock_down=n,
                 price_output_quadrants={k:n if k == '1,-1' else 0 for k in d.QUADRANTS},
                 covariance=dict(within=-.2, between=1.e-14, total=-.2), market=scopes, raw=RAW_VALUE)
    chains = {}
    for h, windows in d.market.seq.cohorts().items():
        start = [w[0] for w in windows if w[0] in days]
        k = len(start)
        paths = dict(n=k, any_path=max(0, k-2), distinct_choices=max(0, k-1),
                     lost_chaining=int(k > 1), mean_mass=RAW_VALUE)
        chains[str(h)] = dict(common=start, available='not_selected', missing=days,
                              scopes={q: dict(common={key:dict(paths) for key in d.GROUPS}) for q in d.SCOPES})
    models = {f: dict(monthly=dict(common=deepcopy(means), available=PRIVATE_TEXT),
                      chains=deepcopy(chains), series=dict.fromkeys(days, RAW_VALUE)) for f in d.FAMILIES}
    contrasts = {f: dict(common=dict(n=n, dates=days, scopes={q:gains(n) for q in d.SCOPES}),
                         within_pair=PRIVATE_TEXT) for f in d.BASES}
    report = dict(id=538, ix=1, mode='free', denom='ratio', details=dict.fromkeys(days, RAW_VALUE),
                  missing=dict.fromkeys(days, PRIVATE_TEXT), source=PRIVATE_PATH, verified=FINGERPRINT,
                  scored=dict(id=535, denominator='ratio', policy='i1_free', models=models,
                              contrasts_to_532=contrasts, market=PRIVATE_TEXT, sha256_lf=FINGERPRINT))
    return report


class DirectionsReleaseTest(unittest.TestCase):
    def check_public_scalars(self, row):
        if isinstance(row, dict):
            for value in row.values():
                self.check_public_scalars(value)
        elif type(row) is int:
            self.assertTrue(0 <= row <= 22)
        else:
            self.assertIn(row, (None, 'positive', 'negative', 'zero'))

    def test_public_fields_and_no_private_payload(self):
        report = fixture()
        r = d.summary(report)
        self.assertEqual((r['targets'], r['common_months']), (22, 22))
        self.assertEqual(r['families']['532']['price_up_stock_down'], 22)
        self.assertEqual(r['families']['532']['scopes']['steel']['direction_hits']['pqi'], 21)
        covs = r['families']['532']['price_output_covariance']
        self.assertEqual(covs, dict(within='negative', between='zero', total='negative'))
        self.assertEqual(r['direct']['primary']['observed_price_output_covariance'], 'positive')
        self.assertEqual(r['direct']['steel']['observed_price_output_covariance'], 'negative')
        direct = r['families']['489']['scopes']['primary']['direct_to_model']
        self.assertEqual(direct['components']['output'], 'positive')
        self.assertEqual(direct['components']['stock'], 'zero')
        self.assertEqual(direct['joint'], 'negative')
        self.assertEqual(r['contrasts_to_532']['495']['primary'], direct)
        self.assertEqual([r['chains'][str(h)]['common_starts'] for h in (1, 2, 3)], [22, 20, 17])
        same = r['chains']['3']['families']['532']['primary']['all']
        self.assertEqual(same, dict(same_path=15, separate_steps=16, lost_chaining=1))
        self.check_public_scalars(r)
        js = json.dumps(r, allow_nan=False)
        for value in (*d.market.seq.DAYS, FINGERPRINT, PRIVATE_PATH, PRIVATE_TEXT, str(RAW_VALUE)):
            self.assertNotIn(value, js)

    def test_suppresses_monthly_and_each_sparse_chain(self):
        days = d.market.seq.DAYS
        under = d.summary(fixture(days[:5]))
        self.assertIsNone(under['common_months'])
        self.assertIsNone(under['families'])
        self.assertIsNone(under['direct'])
        self.assertIsNone(under['contrasts_to_532'])
        self.assertEqual(under['chains'], dict.fromkeys(('1', '2', '3')))
        valid3 = {z[0] for z in d.market.seq.cohorts()[3]}
        just = [z for z in days if z in valid3][:5] + [days[-1]]
        edge = d.summary(fixture(just))
        self.assertEqual(edge['common_months'], 6)
        self.assertEqual(edge['chains']['1']['common_starts'], 6)
        self.assertIsNone(edge['chains']['3'])

    def test_date_mismatch_and_partial_contrast_cannot_publish(self):
        m = fixture()
        mixed = m['scored']['models']['495']['monthly']['common']
        mixed['dates'] = mixed['dates'][1:]
        with self.assertRaisesRegex(ValueError, 'one whole-window|One whole-window'):
            d.summary(m)
        m = fixture()
        bad = m['scored']['contrasts_to_532']['489']['common']
        bad['dates'] = bad['dates'][:-1]
        with self.assertRaisesRegex(ValueError, 'common cohort'):
            d.summary(m)

    def test_rejects_noncommon_chains_and_invalid_counts(self):
        m = fixture()
        row = m['scored']['models']['489']['chains']['3']
        row['common'] = row['common'][1:]
        with self.assertRaisesRegex(ValueError, 'sequence horizon'):
            d.summary(m)
        m = fixture()
        row = m['scored']['models']['495']['monthly']['common']
        row['price_up'] = True
        with self.assertRaisesRegex(ValueError, 'Integer count'):
            d.summary(m)
        m = fixture()
        row = m['scored']['models']['532']['chains']['3']['scopes']['steel']['common']['all']
        row['lost_chaining'] = 0
        with self.assertRaisesRegex(ValueError, 'ancestry partition'):
            d.summary(m)

    def test_degenerate_contrast_withholds_sign(self):
        m = fixture()
        row = m['scored']['contrasts_to_532']['495']['common']['scopes']
        row['primary'] = dict(n=len(d.market.seq.DAYS), status='insufficient_months_or_variation')
        out = d.summary(m)
        self.assertIsNone(out['contrasts_to_532']['495']['primary'])
        self.assertEqual(out['contrasts_to_532']['495']['steel']['joint'], 'negative')

    def test_wrong_denominator_or_nonfinite_metric_is_rejected(self):
        m = fixture()
        m['scored']['denominator'] = 'level'
        with self.assertRaisesRegex(ValueError, 'One checked report'):
            d.summary(m)
        m = fixture()
        row = m['scored']['models']['532']['monthly']['common']
        row['covariance']['between'] = float('nan')
        with self.assertRaisesRegex(ValueError, 'Finite diagnostic'):
            d.summary(m)
