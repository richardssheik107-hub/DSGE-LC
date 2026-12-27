from datetime import date
from decimal import Decimal

import pytest

from scripts.lc_evidence import dispatch_ore_clock as ore


def point(end, value, part=None, *, start=None, shown=None, safe=None, firms='', selected=True):
    d = date.fromisoformat
    return ore.Point(d(start or end), d(end), d(shown or end), d(safe or shown or end), firms,
                     tuple(Decimal(v) for v in ([value] if part is None else [value, part])), selected)


def test_trader_pair_separates_saleable_and_gap_without_linking_sample_break():
    rows = [point('2026-05-07', '10.00', '4.00', firms='32'),
            point('2026-05-14', '11.00', '6.00', firms='32'),
            point('2026-05-21', '12.00', '8.00', firms='33'),
            point('2026-05-28', '12.01', '8.00', firms='33')]
    changes = ore.adjacent('trader', rows)
    a = changes[date(2026, 5, 14)]
    b = changes[date(2026, 5, 28)]
    assert (a.total, a.part, a.gap) == (1, 1, -1)
    assert date(2026, 5, 21) not in changes
    assert (b.part, b.gap) == (0, 0)
    assert ore.difference_interval(Decimal('1.00'), Decimal('1.00'))[0] == 0


def test_same_week_shipment_is_distinct_from_lag_and_availability():
    raw = {
        'trader': [point('2026-05-14', '11.00', '6.00', firms='32'),
                   point('2026-05-21', '12.00', '6.00', firms='32')],
        'port': [point('2026-05-07', '5.00', safe='2026-05-21'),
                 point('2026-05-14', '6.00'), point('2026-05-21', '5.00')],
        'ship': [point('2026-05-10', '3.00', start='2026-05-04'),
                 point('2026-05-17', '4.00', start='2026-05-11', shown='2026-05-19'),
                 point('2026-05-24', '3.00', start='2026-05-18'),
                 point('2026-06-01', '8.00', start='2026-05-25')],
    }
    series, changes = ore.comparisons(raw)
    assert changes == dict(port=2, trader=1, ship=2)
    for key in ('gap_vs_port_same_week', 'gap_vs_ship_same_week'):
        assert ore.aggregate(series[key])['opposite'] == 1
    assert ore.aggregate(series['gap_vs_ship_prior_guarded'])['same'] == 1
    assert ore.aggregate(series['gap_vs_port_prior_printed'])['same'] == 1
    assert ore.aggregate(series['gap_vs_port_prior_guarded'])['windows'] == 0


def test_upgrade_enlarges_paired_count_without_picking_favorable_signs():
    trader = [point('2026-05-07', '10.00', '4.00', firms='33'),
              point('2026-05-14', '11.00', '5.00', firms='33'),
              point('2026-05-21', '10.00', '6.00', firms='33')]
    before = trader[:2]+[point('2026-05-21', '10.00', '6.00', firms='33', selected=False)]
    summary, pairs = ore.analyze(dict(before=dict(trader=before, port=[], ship=[]),
                                     after=dict(trader=trader, port=[], ship=[])))
    paired = summary['comparisons']['spot_vs_saleable']
    assert paired['before']['windows'] == 1 and paired['after']['windows'] == 2
    assert paired['shared'] == 1 and paired['lost'] == 0
    assert paired['newly_eligible']['opposite'] == 1 and len(pairs) == 3


def test_source_upgrade_preserves_every_number_and_requires_body_confirmation():
    old = {'统计日': '2026-05-14', '发布时点': '2026-05-14 12:00', '样本家数': '32',
           '现货万吨': '4.13', '可售万吨': '3.50', '证据': '仅页面摘要，待核'}
    new = dict(old, 证据='已核对登录正文')
    transcript = {'单位': '万吨', '标示发布时点': old['发布时点'], '正文统计日': old['统计日'],
                  '正文区间终日': '', '正文样本家数': '32', '正文数值': '4.13 / 3.50'}
    assert ore.grade_change('trader', old, new, transcript)
    with pytest.raises(ValueError, match='preserve'):
        ore.grade_change('trader', old, dict(new, 可售万吨='3.51'), transcript)
    with pytest.raises(ValueError, match='matching article'):
        ore.grade_change('trader', old, new, None)
