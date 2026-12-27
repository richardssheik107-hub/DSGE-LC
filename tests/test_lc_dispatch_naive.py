from copy import deepcopy
from datetime import date

import pytest

from scripts.lc_evidence import dispatch_naive as naive


def cell(value, day, name, safe=None):
    return naive.Cell(value, day+' 09:00', name, date.fromisoformat(safe or day))


def inputs():
    q = {'2025-06': cell(100., '2025-07-03', 'june_actual'),
         '2025-07': cell(120., '2025-08-03', 'august_issue'),
         '2025-08': cell(140., '2025-09-03', 'august_actual')}
    stock = {'2025-05': cell(40., '2025-06-07', 'may_stock'),
             '2025-06': cell(45., '2025-07-07', 'june_stock'),
             '2025-07': cell(42., '2025-08-08', 'july_stock', safe='2025-08-14'),
             '2025-08': cell(50., '2025-09-07', 'august_stock')}
    plan = {'2025-08': cell(130., '2025-08-03', 'august_issue')}
    rank10 = {'2025-08': date(2025, 8, 14)}
    return q, stock, plan, rank10


def test_release_cutoffs_choose_own_donor_and_guard_same_day_stock():
    result = naive.one_date('2025-08', inputs())
    first = result['announcement_printed_latest_known']
    quote = result['rank10_printed_latest_known']
    guard = result['rank10_guarded_latest_known']
    assert (first['lag'], quote['lag'], guard['lag']) == (2, 1, 2)
    assert result['announcement_printed_fixed_lag1']['plan_constant'] is None
    assert result['rank10_guarded_fixed_lag1']['status'] == 'historical_exit_unavailable'
    assert first['net_exit'] == pytest.approx(95.)
    assert first['plan_constant'] == pytest.approx((130.-95.)/120.)
    assert first['prior_daily'] == pytest.approx((120.-95.*31/30)/120.)
    assert first['actual'] == pytest.approx(8./120.)
    assert quote['net_exit'] == pytest.approx(123.)
    assert result['lag1_hindsight']['plan_constant'] == quote['plan_constant']
    assert result['lag1_hindsight']['status'] == 'retrospective'


def test_future_quantities_change_only_the_scored_outcome():
    original = inputs()
    changed = deepcopy(original)
    changed[0]['2025-08'] = cell(1000., '2025-09-03', 'august_actual')
    changed[1]['2025-08'] = cell(100., '2025-09-07', 'august_stock')
    a, b = (naive.one_date('2025-08', sample) for sample in (original, changed))
    for scenario in a:
        before, after = a[scenario], b[scenario]
        assert before.pop('actual') != after.pop('actual')
        assert before == after


def test_a_missing_input_clock_cannot_be_backfilled_and_comparison_is_paired():
    q, stock, plans, rank10 = inputs()
    original = stock['2025-05']
    stock['2025-05'] = naive.Cell(original.value, original.shown, original.source, None)
    report, _ = naive.replay(['2025-08'], (q, stock, plans, rank10))
    assert report['ledgers']['announcement_guarded_latest_known']['available'] == 0
    assert report['ledgers']['announcement_printed_latest_known']['available'] == 1
    assert report['common_printed_and_hindsight']['months'] == 1
    assert report['ledgers']['announcement_printed_latest_known']['performance']['flat']['ties_flat'] == 1


def test_only_the_same_bulletin_can_supply_prior_production_on_the_cutoff_day():
    q, stock, plans, rank10 = inputs()
    stock['2025-07'] = cell(42., '2025-08-02', 'july_stock')
    confirmed = naive.one_date('2025-08', (q, stock, plans, rank10))
    assert confirmed['announcement_guarded_fixed_lag1']['lag'] == 1
    stock['2025-07'] = cell(42., '2025-08-03', 'unrelated_same_day_stock')
    excluded = naive.one_date('2025-08', (q, stock, plans, rank10))
    assert excluded['announcement_guarded_fixed_lag1']['lag'] is None
    assert excluded['announcement_guarded_latest_known']['lag'] == 2
