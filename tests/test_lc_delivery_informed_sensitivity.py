import json
import unittest

import numpy as np

from scripts.lc_evidence import delivery_informed_sensitivity as audit


def releases():
    market = audit.market
    issues = {}
    for d in audit.vintage.months('2024-07', audit.DAYS[-1]):
        following = market.month_offset(d, 1)
        issues[d] = dict(plan_source=f'issue-{d}', forecast=d + '-04T14:00',
                         report_source=f'issue-{following}', release=following + '-04T14:00')
    openings = {}
    for d in audit.DAYS:
        start, _ = market.opening(d)
        first = market.month_offset(start, 1)
        row = openings.setdefault(start, dict(first=first, release=issues[first]['forecast'],
                                              dates=[], deadlines={}))
        row['dates'].append(d)
        row['deadlines'][d] = issues[d]['forecast']
    return openings, issues


def score_record(dates=None):
    market = audit.market
    dates = list(audit.DAYS) if dates is None else dates
    panel, models = {}, {}
    for i, d in enumerate(audit.DAYS):
        p = (i + 1) / 100.
        panel[d] = dict(spot=p, primary=p, steel=-p, stock=-p, basis=p,
                        prev=.02, signal=.004, g=.02)
    for family in audit.FAMILIES:
        series = {}
        for d in dates:
            item = panel[d]
            p = item['spot']
            output = p if family == '489' or (family == '544' and d in audit.DAYS[:11]) else -p
            series[d] = dict(mean=[p, output, -p, p], cov=[[0.] * 4] * 4, directions=[0., 0., 1.],
                             month=market.opening(d)[0])
        models[family] = dict(
            series=series,
            coverage=dict(expected=len(audit.DAYS), n=len(dates),
                          missing={d: 'test' for d in audit.DAYS if d not in dates}),
            monthly={'common': market.monthly(series, dates, panel)},
        )
    return dict(id=546, family=544, fields=list(market.FIELDS), market=panel, models=models)


class InformedSensitivityTest(unittest.TestCase):
    def test_announcement_covers_first_plan_later_forecast_and_prior_actual(self):
        links = audit.issue_links(*releases())
        panels = audit.perturbations(list(audit.DAYS), links)
        december, january, february, march = [audit.DAYS.index(d) for d in
                                              ('2025-12', '2026-01', '2026-02', '2026-03')]
        expected = {december, january, february, march}
        self.assertIn(expected, [{i for i, keep in enumerate(row) if not keep}
                                 for row in panels['announcement']])
        self.assertEqual(len(panels['announcement']), 21)

    def test_issue_identity_uses_source_as_well_as_timestamp(self):
        openings, issues = releases()
        issues['2025-12']['report_source'] = 'unrelated-simultaneous-issue'
        links = audit.issue_links(openings, issues)
        panels = audit.perturbations(list(audit.DAYS), links)
        expected = {audit.DAYS.index(d) for d in ('2026-01', '2026-02', '2026-03')}
        self.assertIn(expected, [{i for i, keep in enumerate(row) if not keep}
                                 for row in panels['announcement']])

    def test_restricted_sample_keeps_original_half_and_calendar_year_boundaries(self):
        dates = [d for d in audit.DAYS if d != audit.DAYS[0]]
        links = audit.issue_links(*releases())
        windows = audit.perturbations(dates, links)
        self.assertEqual(windows['equal_halves'].sum(axis=1).tolist(), [10, 11])
        self.assertEqual(windows['year'].sum(axis=1).tolist(), [4, 11, 6])
        self.assertEqual(audit.summary(score_record(dates), links)['restricted_common_window'], 1)

    def test_outputs_count_sign_stability_and_do_not_reveal_dated_rows(self):
        value = audit.summary(score_record(), audit.issue_links(*releases()))
        self.assertEqual(value['common_months'], 22)
        primary, steel = (value['scopes'][k] for k in ('primary', 'steel'))
        self.assertEqual(primary['full']['actual_covariance'], 'positive')
        self.assertEqual(steel['full']['actual_covariance'], 'negative')
        self.assertEqual(primary['full']['families']['489']['matches']['pq'], 22)
        self.assertEqual(primary['full']['families']['495']['matches']['pq'], 0)
        halves = primary['sensitivity']['equal_halves']['families']['544']['covariance']
        self.assertEqual((halves['positive'], halves['negative']), (1, 1))
        self.assertEqual(primary['sensitivity']['year']['suppressed_panels'], 1)
        self.assertEqual(primary['sensitivity']['target']['panels'], 22)
        text = json.dumps(value)
        self.assertTrue(all(d not in text for d in audit.DAYS))
        self.assertNotIn('issue-', text)

    def test_sparse_common_panel_suppresses_counts_and_does_not_read_market(self):
        scored = score_record(list(audit.DAYS[:5]))
        del scored['market']
        self.assertEqual(audit.summary(scored, {}), dict(expected=22, common_months=None,
                                                        restricted_common_window=1, scopes=None))

    def test_joint_loss_recomputes_denominators_and_refuses_no_variation(self):
        observed = np.ones((6, 4))
        observed[:, 2] = 0.
        direct = observed + 1.
        fit = observed.copy()
        result = audit.metrics(observed, direct, {'544': fit})
        self.assertIsNone(result['families']['544']['joint_error_gain'])
        observed[:, 2] = 1.
        result = audit.metrics(observed, direct, {'544': observed.copy()})
        self.assertEqual(result['families']['544']['joint_error_gain'], 'positive')

    def test_mismatching_openings_and_original_matching_counts_are_rejected(self):
        links = audit.issue_links(*releases())
        scored = score_record()
        day = audit.DAYS[0]
        scored['models']['495']['series'][day]['month'] = day
        with self.assertRaisesRegex(ValueError, 'signed openings'):
            audit.summary(scored, links)
        scored = score_record()
        z = scored['models']['489']['monthly']['common']['market']['primary']['forecast']
        z['direction_hits']['pq'] -= 1
        with self.assertRaisesRegex(ValueError, 'Original whole-window'):
            audit.summary(scored, links)


if __name__ == '__main__':
    unittest.main()
