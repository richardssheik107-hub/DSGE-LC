from copy import deepcopy

import numpy as np
import pytest

from scripts.lc_evidence import delivery_update_support as update


def point(plan, premium):
    return np.log(np.array([[plan, plan], [premium, premium]]))


@pytest.mark.parametrize('method', update.METHODS)
def test_separate_support_does_not_imply_common_weight(method):
    z = update.feasibility(np.array([[1., 1.], [2., 2.]]), np.ones((2, 2)), point(1., 2.), method)
    assert z['plan']['status'] == z['premium']['status'] == 'inside'
    assert z['joint']['status'] == 'outside'
    assert 0. < z['joint']['lower'] <= z['joint']['upper']


def test_log_mixing_and_level_ratios_can_have_different_joint_support():
    numerator = np.array([[1., 2.], [4., 4.]])
    denominator = np.array([[1., 2.], [1., 1.]])
    observed = point(2., 2.)
    log = update.feasibility(numerator, denominator, observed, 'log')
    level = update.feasibility(numerator, denominator, observed, 'levels')
    assert log['joint']['status'] == 'inside'
    assert log['joint']['weights'] == pytest.approx([.5, .5])
    assert level['plan']['status'] == level['premium']['status'] == 'inside'
    assert level['joint']['status'] == 'outside'


def test_execution_weights_and_plan_precision_are_different_relaxations():
    parent = [[1., 1., 1., 1.]]
    realized = [[1., 1., 1., 1., 3., 3., 3., 3.]]
    z = update.support(parent, realized, point(3., 1.))
    band = np.log(np.array([[1., 3.], [1., 1.]]))
    wider = update.support(parent, realized, band)
    for method in update.METHODS:
        assert z[method]['parent_plan']['joint']['status'] == 'outside'
        assert z[method]['execution_fixed_children']['joint']['status'] == 'outside'
        assert z[method]['execution_free_children']['joint']['status'] == 'inside'
        assert wider[method]['parent_plan']['joint']['status'] == 'inside'
        assert wider[method]['execution_fixed_children']['joint']['status'] == 'inside'


def test_published_counts_hide_partial_window_and_witnesses():
    dates = [str(d) for d in range(22)]
    assessed = update.support([[1., 1., 1., 1.]], [[1.]*8], point(1., 1.))
    one = dict(status='accepted', conditions={o: assessed for o in update.OPTIONS})
    full = dict.fromkeys(dates, one)
    for option in update.OPTIONS:
        assert update.summarize(full, dates)['support'][option]['log']['parent_plan']['joint'] == {
            'inside': 22, 'outside': 0, 'uncertain': 0}
    partial = deepcopy(full)
    partial['0'] = dict(status='missing_verified_root_pairs')
    assert update.summarize(partial, dates)['window_months'] is None
    assert all(v is None for v in
               update.summarize(partial, dates)['support']['point']['log']['parent_plan']['joint'].values())
