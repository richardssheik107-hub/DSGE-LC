"""#664 arithmetic on synthetic histories with distinct prior orders and production."""
import unittest

import numpy as np

from scripts.lc_evidence import dispatch_advance_compare as audit
from tests.test_lc_dispatch_defer_compare import allocate, sample, successors


def projected(x, v):
    if v.shape[1] == 33:
        v = v.copy()
        v[:, 32] = np.clip(v[:, 32], 0., .5625*x[:, 5]/2.)
    return allocate(x, v)


def announced(j, change=True):
    p, x, v, _, _, _ = sample(j, False)
    p.j, p.start, p.allocation = j, x[0].copy(), projected
    X, V = [x[0].copy()], [a.copy() for a in v]
    V[j] = np.column_stack((V[j], np.zeros(8**j)))
    if change:
        if j == 2:
            V[0][0, 0] += .6
        V[j-1][:, :5] += [.4, .25, .1, .07, -.05]
        V[j][:, :5] += [.15, .1, .2, -.02, .05]
        # Negative, interior and above the box. xi itself cannot be measured as tons.
        V[j][:, 32] = np.resize([-.2, .125, 2.], 8**j)
        V[j+1][:, 1] += (np.arange(8**(j+1))%8)*.1
    for i in range(4):
        z = projected(X[i], V[i])
        y = successors(X[i], z)[:, 1::2].reshape(-1, 27)
        if i == j:
            y = np.column_stack((y, np.repeat(z['defer'], 8)))
        X.append(y)
    return p, x, v, X, V


class AdvanceCompare(unittest.TestCase):
    def test_target_market_uses_own_parent_but_changes_share_the_old_unit(self):
        for j in (1, 2):
            p, x, v, X, V = announced(j)
            before, after, table = audit.paths(p, x, v, X, V)
            self.assertEqual(tuple(table), audit.KEYS+audit.EXTRA)
            self.assertTrue(all(a.shape == (8**j,) for a in table.values()))
            baseline, f = audit.market.path(p.inner, x, v, j)
            np.testing.assert_array_equal(before, baseline[0])
            np.testing.assert_array_equal(table['old_ratio'], f['physical'])
            parent, target = (projected(X[i], V[i]) for i in (j-1, j))
            prior = {k: np.repeat(a, 8) for k, a in parent.items()}
            scale = x[j][:, 4]
            self.assertTrue(np.all(prior['q'] != scale))
            for i, k in enumerate(('spot', 'q', 'plant_stock')):
                np.testing.assert_allclose(after[:, i], np.log(target[k]/prior[k]), atol=1.e-14)
            np.testing.assert_allclose(after[:, 3], .09)
            np.testing.assert_allclose(after[:, 0]-before[:, 0], -.09)
            np.testing.assert_allclose(table['logspot'], -.02)
            np.testing.assert_allclose(table['prev_logspot'], .07)
            np.testing.assert_allclose(table['prev_logbasis'], -.05)
            np.testing.assert_allclose(table['new_base'], prior['plant_stock']/prior['q'])
            np.testing.assert_allclose(table['new_scale'], prior['q']/scale)
            np.testing.assert_allclose(table['new_ratio'],
                                       (target['plant_stock']-prior['plant_stock'])/prior['q'])
            np.testing.assert_allclose(table['stock_change'],
                                       table['new_ratio']*table['new_scale']-table['old_ratio'], atol=1.e-14)
            np.testing.assert_allclose(table['prev_c'], .4/scale)
            np.testing.assert_allclose(table['prev_move'], (.6 if j == 2 else 0.)/scale)
            np.testing.assert_allclose(table['prev_planned'], .44/scale)
            np.testing.assert_allclose(table['next_flex'], .35/scale)

    def test_projected_deferral_and_two_endogenous_cohorts(self):
        for j in (1, 2):
            args = announced(j)
            _, _, table = audit.paths(*args)
            scale = args[1][j][:, 4]
            move = np.resize([0., .25, .5625*4.4], len(scale))
            np.testing.assert_allclose(table['defer'], move/scale)
            np.testing.assert_allclose(table['next_backlog'], move/scale)
            pickup = .65625*.4+(.25+.9*.09375)*(.6 if j == 2 else 0.)-move
            np.testing.assert_allclose(table['picked'], pickup/scale)
            np.testing.assert_allclose(table['next_picked'], (.65625*.15+(.25+.9*.09375)*.4+move)/scale)

    def test_same_paths_with_no_changes(self):
        before, after, table = audit.paths(*announced(2, False))
        np.testing.assert_array_equal(before, after)
        for k in audit.KEYS:
            np.testing.assert_array_equal(table[k], np.zeros(64))
        np.testing.assert_array_equal(table['new_scale'], np.ones(64))

    def test_spliced_prefix_or_reversal_is_rejected(self):
        for i, col in ((0, 5), (1, 17), (2, 19), (3, 27)):
            args = announced(2)
            args[3][i][0, col] += .1
            with self.subTest(layer=i, column=col), self.assertRaises(ValueError):
                audit.paths(*args)

    def test_opposite_misstatements_before_averaging(self):
        args = announced(2)
        def corrupt(x, v):
            z = projected(x, v)
            if x.shape[1] == 28:
                z['batch_new'][:2] += [.04, -.04]
            return z
        args[0].allocation = corrupt
        with self.assertRaises(ValueError):
            audit.paths(*args)


if __name__ == '__main__':
    unittest.main()
