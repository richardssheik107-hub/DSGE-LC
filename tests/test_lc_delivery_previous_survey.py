"""Synthetic checks for #513 opening alignment and historical survey boxes."""

from pathlib import Path
from tempfile import gettempdir
import unittest
from unittest.mock import patch

import numpy as np

from scripts.lc_evidence import delivery_previous_survey as previous


def signed(value, half=0.):
    return previous.Measure(value, half, '2024-08-10 12:00', 'signed', '2024-08-10')


def historic_fixture():
    item = dict(section='book', month='2024-08', root='2024-09', opening=.2,
                published='2024-09-10 12:00', volume_release='2024-09-02 12:00',
                source='aug-stock', plan_source='aug-actual', targets=['2024-10'],
                deadline='2024-10-02 12:00')
    market = {
        '2024-08': dict(mysteel='20', published=item['published'], stock_url=item['source']),
        '2024-07': dict(mysteel='10', published='2024-08-09 12:00', stock_url='jul-stock'),
    }
    plans = {
        '2024-09': dict(prior='100', prior_half='4', forecast=item['volume_release'],
                        plan_source=item['plan_source']),
        '2024-08': dict(reported='100', actual_half='4', release=item['volume_release'],
                        report_source=item['plan_source'], prior='90', prior_half='2',
                        planned='110', plan_half='3', forecast='2024-08-02 12:00',
                        plan_source='jul-actual-and-aug-plan'),
    }
    return item, (market, plans, {}, {}, {})


def vintage_calendar():
    result = {}
    for section, source in previous.report.SOURCES.items():
        dates = {}
        for target in source.DATES:
            layer = int(target == '2026-03')
            m = previous.month_offset(target, -2 - layer)
            dates[target] = dict(date=target, month=m, layer=layer, root=previous.month_offset(m, 1),
                                 opening=.2, published='release', volume_release='volume',
                                 source='stock', plan_source='plan', deadline=target + '-01')
        result[section] = dates
    return result


class PreviousSurvey(unittest.TestCase):
    def test_previous_and_current_denominators_and_shared_rounding_vertices(self):
        stock, output = signed(20.), signed(100., 4.)
        row = previous.ratio_boxes(stock, output, [signed(10.), signed(90., 2.), signed(110., 3.)], .2)
        point, disclosed, wide = previous.VARIANTS
        self.assertEqual(row['dimensions'], list(previous.COORDS))
        self.assertEqual(row['vertices'][point], [[.1, .9, 1.1]])
        np.testing.assert_allclose(row['intervals'][disclosed]['previous_stock'], [10 / 104, 10 / 96])
        self.assertEqual(row['anchor_denominator'][disclosed], [100., 100.])
        self.assertEqual(row['anchored_intervals'][disclosed]['previous_output'], [.88, .92])
        self.assertEqual(row['anchor_denominator'][wide], [97.5, 102.5])
        np.testing.assert_allclose(row['anchored_intervals'][wide]['previous_stock'],
                                   [9.5 / 102.5, 10.5 / 97.5])
        corners = row['anchored_vertices'][wide]
        self.assertIn([9.5 / 102.5, 88 / 102.5, 107 / 102.5], corners)
        self.assertNotIn([9.5 / 102.5, 92 / 97.5, 113 / 97.5], corners)
        with self.assertRaisesRegex(ValueError, 'anchored current'):
            previous.ratio_boxes(stock, output, [signed(10.), None, None], .21)

    def test_same_vintage_observations_and_missing_bulletin(self):
        item, survey = historic_fixture()
        row = previous.observations({'2024-08': item}, survey)['2024-08']
        self.assertEqual(row['previous_month'], '2024-07')
        self.assertEqual(row['vertices']['point'], [[.1, .9, 1.1]])
        self.assertEqual(row['anchor']['cover'], .2)
        del survey[1]['2024-08']
        row = previous.observations({'2024-08': item}, survey)['2024-08']
        self.assertEqual(row['dimensions'], ['previous_stock'])
        self.assertEqual(row['missing'], {
            'previous_output': 'no_same_vintage_observation', 'plan': 'no_same_vintage_observation'
        })
        self.assertEqual(row['vertices']['point'], [[.1]])

    def test_late_replacement_cannot_supply_previous_stock_or_new_anchor(self):
        item, survey = historic_fixture()
        survey[0]['2024-07']['published'] = '2024-09-20 12:00'
        row = previous.observations({'2024-08': item}, survey)['2024-08']
        self.assertEqual(row['missing']['previous_stock'], 'later_stock_vintage')
        self.assertEqual(row['dimensions'], ['previous_output', 'plan'])
        survey[0]['2024-08']['stock_url'] = 'later-edition'
        with self.assertRaisesRegex(ValueError, 'anchored releases'):
            previous.observations({'2024-08': item}, survey)

    def test_tail_uses_point_precision_and_signed_previous_plan(self):
        def survey_row(month, value, stamp, source, metric, **extra):
            result = {'统计月': month, metric: value, '发布时点': stamp, '来源': source}
            result.update(extra)
            return result

        prod = {
            '2026-05': survey_row('2026-05', '100', '2026-06-03 12:00', 'may-q',
                                  '调研产量吨', 下月='2026-06', 下月计划吨='101'),
            '2026-04': survey_row('2026-04', '91.2', '2026-05-03 12:00', 'apr-q',
                                  '调研产量吨', 下月='2026-05', 下月计划吨='109.5'),
        }
        stock = {
            '2026-05': survey_row('2026-05', '20', '2026-06-07 12:00', 'may-h', '数量吨'),
            '2026-04': survey_row('2026-04', '10', '2026-05-07 12:00', 'apr-h', '数量吨'),
        }
        clocks = {z['来源']: dict(period=z['统计月'], shown=z['发布时点'], screened='1',
                                  plan_month=z.get('下月'), safe_day=z['发布时点'][:10])
                  for z in [*prod.values(), *stock.values()]}
        item = dict(section='tail', month='2026-05', root='2026-06', opening=.2,
                    stock='may-h', source='may-h', plan_source='may-q', published='2026-06-07 12:00',
                    volume_release='2026-06-03 12:00', targets=['2026-07'], deadline='2026-07-03 12:00')
        data = ({}, {}, prod, stock, clocks)
        row = previous.observations({'2026-05': item}, data)['2026-05']
        point, disclosed, wide = previous.VARIANTS
        self.assertEqual(row['vertices'][point], row['vertices'][disclosed])
        self.assertEqual(row['vertices'][point], [[.1, .912, 1.095]])
        self.assertEqual(row['anchored_intervals'][wide]['previous_stock'], [.095, .105])
        self.assertEqual(row['anchored_intervals'][wide]['plan'], [1.095, 1.095])
        clocks['apr-q']['safe_day'] = '2026-07-04'
        row = previous.observations({'2026-05': item}, data)['2026-05']
        self.assertEqual(row['missing'], {'previous_output': 'not_before_scoring_bulletin',
                                          'plan': 'not_before_scoring_bulletin'})

    def test_opening_month_calendar_deduplicates_only_the_signed_delayed_target(self):
        calendar = vintage_calendar()
        groups = previous.opening_groups(calendar)
        self.assertEqual(len(groups), 26)
        self.assertEqual(groups['2025-12']['targets'], ['2026-02', '2026-03'])
        self.assertEqual(groups['2025-12']['deadline'], '2026-02-01')
        calendar['book']['2026-03']['month'] = '2026-01'
        with self.assertRaisesRegex(ValueError, 'dated opening'):
            previous.opening_groups(calendar)

    def test_panel_rejects_cross_replica_observation_substitution(self):
        location = Path(gettempdir()).resolve()
        item, survey = historic_fixture()
        replica = historic_fixture()[1]
        replica[0]['2024-07']['mysteel'] = '11'
        with (
            patch.object(previous, 'verify_book', return_value=({'2024-08': item}, {})),
            patch.object(previous, 'read_survey', side_effect=[(survey, {}), (replica, {})]),
        ):
            with self.assertRaisesRegex(ValueError, 'Independent replicas'):
                previous.panel(location, location)

    def test_private_output_rejects_repository_before_reading_sources(self):
        with patch.object(previous, 'panel') as panel:
            with self.assertRaisesRegex(ValueError, 'Private output'):
                previous.run(None, None, previous.ROOT / 'local' / 'survey')
        panel.assert_not_called()


if __name__ == '__main__':
    unittest.main()
