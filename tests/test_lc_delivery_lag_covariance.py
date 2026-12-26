import numpy as np
import pytest

from scripts.lc_evidence import delivery_lag_covariance as covariance
from scripts.lc_evidence.delivery_history_release import validate_counts


def scored(observed, old, new):
    days = covariance.DAYS
    panel, dated = {}, {}
    arms = {key: {'series': {}} for key in covariance.MODELS}
    for i, d in enumerate(days):
        b, p_residual, g, q_residual = observed[i]
        panel[d] = dict(prev=b, spot=b+p_residual, g=g, steel=g+q_residual,
                        primary=-(g+q_residual), signal=-p_residual)
        dated[d] = dict(target=[g, b], models={})
        for key, x in zip(covariance.MODELS, (old, new), strict=True):
            basis, relative, plan, execution = x[i]
            arms[key]['series'][d] = {'mean': [basis+relative, plan+execution, 0., -basis]}
            dated[d]['models'][key] = dict(mean_moments=[plan, basis],
                                           output_identity=dict(planned_growth=plan, execution=execution,
                                                                realized_growth=plan+execution))
    return dict(id=559, family=571, coverage=dict(targets=22, dates=list(days), missing={}),
                market=panel, conditioning_fit=dict(n=22, monthly=dated), arms=arms)


def test_symmetric_decomposition_and_each_single_replacement():
    a = np.arange(6)
    observed = np.outer(a, [2., 1., 1., 2.])
    model = np.outer(a, [1., 0., 0., 1.])
    result = covariance.comparison(observed, model)
    v = a.var()
    assert result['observed'] == pytest.approx(9*v)
    assert result['model'] == pytest.approx(v)
    assert result['gap'] == pytest.approx(8*v)
    assert list(result['contribution'].values()) == pytest.approx([2*v]*4)
    assert list(result['replaced_covariance'].values()) == pytest.approx([2*v]*4)
    assert result['largest_absolute'] == 'tie'


def test_public_whole_window_and_masks_use_steel_and_all_four_sign_partitions():
    a = np.arange(22)/100
    observed = np.outer(a, [2., 1., 3., 1.])
    base = np.outer(a, [2., 1., -2., 1.])
    current = observed.copy()
    leave_one = [np.arange(22) != j for j in range(22)]
    lag = [np.arange(22) >= 16]
    result = covariance.summarize(scored(observed, base, current),
                                  dict(leave_one=leave_one, clock_six=lag, empty=[]))
    validate_counts(result)
    whole = result['whole_window']
    assert whole['covariance'] == {'observed': 'positive', '544': 'negative', '571': 'positive'}
    model = whole['models']['544']
    assert model['gap'] == 'positive'
    assert model['contribution'] == dict(prior_basis='zero', relative_price='zero',
                                        plan_growth='positive', execution='zero')
    assert model['replaced_covariance'] == dict(prior_basis='negative', relative_price='negative',
                                               plan_growth='positive', execution='negative')
    assert model['largest_absolute']['plan_growth'] == 1 and model['largest_absolute']['tie'] == 0
    assert whole['models']['571']['largest_absolute']['tie'] == 1
    for name, n in [('leave_one', 22), ('clock_six', 1), ('empty', 0)]:
        group = result['mask_groups'][name]
        assert group['masks'] == n and group['models']['571']['largest_absolute']['tie'] == n
        assert group['models']['544']['gap'] == {'positive': n, 'negative': 0, 'zero': 0}
        assert group['covariance']['544'] == {'positive': 0, 'negative': n, 'zero': 0}


def test_clock_masks_recompute_covariance_and_winners_on_the_retained_months():
    n = 22
    a = np.arange(n)/100
    observed = np.outer(a, [2., 1., 1., 1.])
    old = observed.copy()
    old[:6, 2] += 3*a[:6]
    old[-6:, 3] -= 3*a[-6:]
    first, last = np.arange(n) < 6, np.arange(n) >= n-6
    counts = covariance.summarize(scored(observed, old, observed),
                                  {'clock_six': [first, last]})['mask_groups']['clock_six']
    assert counts['models']['544']['gap'] == {'positive': 1, 'negative': 1, 'zero': 0}
    assert counts['models']['544']['largest_absolute'] == {
        'prior_basis': 0, 'relative_price': 0, 'plan_growth': 1, 'execution': 1, 'tie': 0}


def test_incomplete_window_wrong_condition_target_and_undersized_masks_fail_closed():
    a = np.zeros((22, 4))
    bundle = scored(a, a, a)
    with pytest.raises(ValueError, match='retaining at least five'):
        covariance.summarize(bundle, {'clock': [np.arange(22) < 4]})
    with pytest.raises(ValueError, match='boolean'):
        covariance.summarize(bundle, {'clock': [np.ones(22, dtype=int)]})
    first = covariance.DAYS[0]
    bundle['conditioning_fit']['monthly'][first]['target'] = [.1, 0.]
    with pytest.raises(ValueError, match='same observed plan'):
        covariance.summarize(bundle, {})
    bundle['coverage']['dates'].pop()
    with pytest.raises(ValueError, match='Complete relabeled'):
        covariance.summarize(bundle, {})
