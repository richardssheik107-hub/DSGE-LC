from copy import deepcopy

import numpy as np
import pytest

from scripts.lc_evidence import delivery_lag_paths as support
from scripts.lc_evidence.delivery_history_release import validate_counts


def example(initial=-1.):
    series, panel = {}, {}
    for d in support.DAYS:
        delayed = d == support.sequence.news.DELAYED
        n = 512 if delayed else 64
        series[d] = [np.full((n*8**j, 4), initial) for j in range(3-int(delayed))]
        panel[d] = dict(spot=1., primary=1., steel=1., stock=1., basis=1., g=0., prev=0., signal=0.)
    return series, panel


def test_window_counts_and_leave_one_direction_are_available_in_both_scopes():
    trees, panel = example(1.)
    for row in panel.values():
        row['steel'] = -1.
    summary = support.summarize(trees, panel)
    validate_counts(summary)
    assert support.validate_summary(summary) is summary
    assert [summary['primary'][str(h)]['windows'] for h in (1, 2, 3)] == [22, 20, 17]
    for h, row in summary['primary'].items():
        for metric in support.METRICS:
            assert set(row[metric]) == set(support.GROUPS)
            assert set(row[metric].values()) == {row['windows']}
            steel = summary['steel'][h][metric]
            assert steel['all'] == steel['output'] == steel['drop_spot'] == 0
            assert steel['drop_output'] == row['windows']


def test_missing_ancestry_is_distinct_from_marginal_and_reset_support():
    trees, panel = example()
    first, second, third = support.sequence.cohorts()[3][0]
    trees[first][0][0] = 1.
    trees[first][1][8] = 1.       # A valid second step on a different root.
    trees[first][2][64] = 1.
    trees[first][1][0] = [1., 1., 1., -1.]
    trees[first][2][0] = [1., 1., 1., -1.]
    for d in (second, third):
        trees[d][0][0] = 1.
    result = support.summarize(trees, panel)
    for scope in support.SCOPES:
        chain = result[scope]['3']
        assert chain['path']['all'] == 0
        assert chain['marginal']['all'] == chain['reset']['all'] == 1
        assert chain['path']['drop_premium'] == chain['path']['pqi'] == 1
        assert chain['path']['drop_output'] == 0

    # Removing a separate root's first-step match invalidates only the reset comparator.
    trees[second][0][0] = -1.
    chain = support.summarize(trees, panel)['primary']['3']
    assert chain['marginal']['all'] == 1 and chain['reset']['all'] == 0
    assert chain['path']['drop_premium'] == 1


def test_incomplete_calendar_or_delayed_terminal_slice_is_rejected():
    trees, panel = example()
    delayed = support.sequence.news.DELAYED
    trees[delayed].append(np.zeros((32768, 4)))
    with pytest.raises(ValueError, match='nonterminal'):
        support.summarize(trees, panel)
    trees[delayed].pop()
    del trees[delayed]
    with pytest.raises(ValueError, match='22 target'):
        support.summarize(trees, panel)


def test_portable_validator_rejects_broken_bounds_and_nesting():
    trees, panel = example(1.)
    good = support.summarize(trees, panel)
    bad = deepcopy(good)
    bad['primary']['2']['path']['drop_stock'] -= 1
    with pytest.raises(ValueError, match='Omitting'):
        support.validate_summary(bad)
    bad = deepcopy(good)
    bad['primary']['2']['marginal']['all'] -= 1
    with pytest.raises(ValueError, match='single matching ancestry'):
        support.validate_summary(bad)
    bad = deepcopy(good)
    bad['primary']['1']['reset']['all'] = 22.0
    with pytest.raises(ValueError, match='aggregate counts'):
        support.validate_summary(bad)
