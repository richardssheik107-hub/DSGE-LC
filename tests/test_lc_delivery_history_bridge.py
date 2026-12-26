from copy import deepcopy
from itertools import chain

import pytest

from scripts.lc_evidence import delivery_history_bridge as bridge


def receipt(missing=()):
    details, missed, series, failures = {}, {}, {}, {}
    for j, date in enumerate(bridge.history.DATES):
        layer = 3 if date == bridge.history.storage.DELAYED else 2
        year, m = map(int, date.split('-'))
        py, pm = divmod(12*year+m-1-layer, 12)
        opening = f'{py:04d}-{pm+1:02d}'
        if date in missing:
            missed[opening] = 'independent_recheck'
            failures[date] = dict(month=opening, reason=missed[opening])
            continue
        stock = details.setdefault(opening, {'stock': dict(id=536, measured_month=opening, denom='ratio',
                                                          targets={})})['stock']
        flex = -.02 if j % 2 else .01
        protected = .01 if j % 2 else -.02
        series[date] = dict(month=opening, child_layer=layer, remaining=5-layer,
                            branches=8**layer, mean=[.1234, .2345, .31579, .4])
        stock['targets'][date] = dict(parent_layer=layer-1, child_layer=layer, future_layer=layer+1,
                                      parent_nodes=8**(layer-1), nodes=8**layer, log_physical=.31579,
                                      change_per_anchor_output=dict(physical=flex+protected,
                                                                    flexible=flex, protected=protected),
                                      euler_maxima=dict.fromkeys(bridge.KKT, 0.),
                                      parent_corners=0, corners=0)
    model = dict(series=series, coverage=dict(expected=22, n=len(series), missing=failures))
    return dict(id=538, ix=1, mode='free', denom='ratio', details=details, missing=missed,
                scored=dict(id=535, policy='i1_free', denominator='ratio', values=bridge.MARKET_FIELDS,
                            models={'532': model}))


def stock_row(data, target):
    market = data['scored']['models']['532']['series'][target]
    return data['details'][market['month']]['stock']['targets'][target]


def leaves(tree):
    return chain.from_iterable(leaves(child) for child in tree.values()) if isinstance(tree, dict) else [tree]


def test_whole_window_uses_level_directions_and_counts_each_target_once():
    a = receipt()
    delayed = stock_row(a, bridge.history.storage.DELAYED)
    delayed['parent_corners'] = 2
    delayed['corners'] = 5
    delayed['euler_maxima']['raw_kkt'] = 2*bridge.history.storage.RAW
    original = deepcopy(a)
    result = bridge.summary(a)
    assert a == original
    assert result['window_months'] == 22
    assert result['mean_level_direction']['physical'] == {'down': 22, 'up': 0, 'flat': 0}
    assert result['mean_level_direction']['flexible'] == {'down': 11, 'up': 11, 'flat': 0}
    assert result['mean_level_direction']['protected'] == {'down': 11, 'up': 11, 'flat': 0}
    assert all(result[key] == 1 for key in bridge.COUNTS)
    assert all(type(x) is int for x in leaves(result))


def test_incomplete_window_has_only_null_statistics_but_still_checks_witnesses():
    a = receipt([bridge.history.DATES[0]])
    assert all(x is None for x in leaves(bridge.summary(a)))
    stock_row(a, bridge.history.DATES[1])['log_physical'] = .31
    with pytest.raises(ValueError, match='mean log physical'):
        bridge.summary(a)


def test_five_tail_targets_do_not_enter_or_block_the_market_summary():
    a = receipt()
    expected = bridge.summary(a)
    for m in range(7, 12):
        opening, target = f'2026-{m-2:02d}', f'2026-{m:02d}'
        tail = deepcopy(stock_row(a, bridge.history.DATES[0]))
        tail['change_per_anchor_output'].update(physical=.2, flexible=.1, protected=.1)
        tail['euler_maxima']['raw_kkt'] = 2*bridge.history.storage.RAW
        tail['corners'] = 1
        a['details'][opening] = {'stock': dict(id=536, measured_month=opening, denom='ratio',
                                               targets={target: tail})}
    assert len(a['details']) == 26
    assert sum(len(item['stock']['targets']) for item in a['details'].values()) == 27
    assert bridge.summary(a) == expected


@pytest.mark.parametrize('field,value', [('nodes', 64), ('parent_layer', 1), ('future_layer', 3)])
def test_delayed_transition_requires_exact_same_clock_and_node_counts(field, value):
    a = receipt()
    stock_row(a, bridge.history.storage.DELAYED)[field] = value
    with pytest.raises(ValueError, match='same transition and compressed support'):
        bridge.summary(a)


def test_missing_stock_target_with_accepted_market_target_is_an_error():
    a = receipt()
    target = bridge.history.DATES[0]
    market = a['scored']['models']['532']['series'][target]
    del a['details'][market['month']]['stock']['targets'][target]
    with pytest.raises(ValueError, match='different accepted target months'):
        bridge.summary(a)
