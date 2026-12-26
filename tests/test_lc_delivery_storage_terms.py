from dataclasses import replace

import numpy as np
import pytest

from scripts.lc_evidence import delivery_storage_terms as storage


def synthetic():
    anchor = storage.Anchor(2., 1., 1.)
    rule = storage.Rule(survival=.95, share=.2, linear=.4536, convex=.3,
                        adjustment=.4, beta=.96, gamma=2., output=2.)
    return rule, anchor


def test_anchor_contributions_are_zero():
    rule, anchor = synthetic()
    now = {k: np.array([v]) for k, v in dict(spot=2., U=1., inv=1., producer_c=1.).items()}
    future = {k: np.repeat(v[:, None], 2, axis=1) for k, v in now.items()}
    result = storage.split(rule, anchor, now['inv'], now, future, np.array([.5, .5]))
    assert abs(result['anchor_gap']) < 1.e-14
    assert set(result['contributions']) == set(storage.TERMS)
    assert all(abs(v[0]) < 1.e-14 for v in result['contributions'].values())
    assert not result['corner'][0]


def test_interior_decline_and_binding_floor_with_nonconstant_sdf():
    rule, anchor = synthetic()
    old = np.array([1.2, .4])
    now = dict(spot=np.array([0., 0.]), U=np.array([1.2, .8]), inv=np.array([.9, 0.]),
               producer_c=np.array([1.1, 1.2]))
    future = dict(spot=np.array([[2., 3.], [2.4, 1.8]]),
                  U=np.array([[1.5, 1.], [1., .9]]), inv=np.array([[.8, 1.1], [.5, .6]]),
                  producer_c=np.array([[1.05, 1.2], [1.15, 1.4]]))
    probs = np.array([.25, .75])
    for n, desired_gap in enumerate((0., .35)):
        marginal_future = 0.
        for j, prob in enumerate(probs):
            sdf = .96*(now['producer_c'][n]/future['producer_c'][n, j])**2
            marginal_future += prob*sdf*(.95*(future['spot'][n, j]+.8*future['U'][n, j])
                                          + .4*(future['inv'][n, j]-now['inv'][n]))
        now['spot'][n] = (desired_gap+marginal_future+.2*now['U'][n]-.4536
                          -.3*now['inv'][n]-.4*(now['inv'][n]-old[n]))
    result = storage.split(rule, anchor, old, now, future, probs)
    np.testing.assert_allclose(result['gap'], [0., .35], atol=1.e-14)
    np.testing.assert_allclose(result['multiplier'], [0., .35], atol=1.e-14)
    np.testing.assert_array_equal(result['corner'], [False, True])
    np.testing.assert_allclose(sum(result['contributions'].values()), [-.15, -.2], atol=1.e-14)
    assert result['contributions']['future_spot'][0] > 0.
    assert result['contributions']['current_spot'][0] < 0.
    assert result['contributions']['future_stock_adjustment'][0] > 0.
    np.testing.assert_allclose(result['contributions']['equation_error'], 0., atol=1.e-14)
    shifted = storage.split(replace(rule, linear=rule.linear+.1), anchor, old, now, future, probs)
    np.testing.assert_array_equal(shifted['contributions']['linear_storage'], 0.)
    np.testing.assert_allclose(sum(shifted['contributions'].values()), [-.15, -.2], atol=1.e-14)


def test_family_495_fails_before_signed_data_access(tmp_path):
    with pytest.raises(ValueError, match='reserved #495 adapter'):
        storage.run(tmp_path/'missing study', tmp_path/'missing signed base',
                    tmp_path/'missing output', '495')
