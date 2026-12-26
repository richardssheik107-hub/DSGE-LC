from types import SimpleNamespace

import numpy as np
import pytest

from scripts.lc_evidence import delivery_history_stock as history


class SyntheticTree:
    ns, nu = 27, 32
    prob = np.full(8, .125)

    def __init__(self):
        p = SimpleNamespace(inventory_survival=.95, storage_linear=.4536,
                            storage_quadratic=.3, beta=.96, gamma=(2., 2.))
        self.m = SimpleNamespace(p=p, c0=SimpleNamespace(q=2., spot=2., commitment=1.),
                                 loss=.95, share=.2, kI=.4, factor=.4, e=.19,
                                 qref=2., pref=2., nu=26, conditions=self.conditions)
        self.center = np.zeros(27)
        self.center[[18, 19]] = [1., 1.]

    def start(self, x):
        v = np.zeros((len(x), 32))
        v[:, :6] = [2., 1., 1., .12, .08, 2.]
        return v

    @staticmethod
    def allocation(x, v):
        spot, urgency, free, earmarked, client, output = v[:, :6].T
        physical = free+earmarked+client
        return dict(spot=spot, U=urgency, inv=free, earmarked=earmarked, client=client, q=output,
                    physical=physical, consumption=np.ones((len(x), 3)),
                    physical_delivery=.95*(x[:, 18]+.2*x[:, 19])+output-physical)

    @staticmethod
    def move(x, z):
        nxt = np.zeros_like(x)
        nxt[:, 18] = z['inv']
        nxt[:, 19] = (z['earmarked']+z['client'])/.2
        return np.repeat(nxt, 8, axis=0)

    @staticmethod
    def conditions(x, z, f, scaled, probabilities):
        gap = (z['spot']-.2*z['U']+.4536+.3*z['inv']+.4*(z['inv']-x[:, 18])
               -.96*((.95*(f['spot']+.8*f['U'])+.4*(f['inv']-z['inv'][:, None]))
                      @ probabilities))
        values = np.zeros((len(x), 26))
        values[:, 19] = gap/2. if scaled else gap
        return values


def fixture():
    tree = SyntheticTree()
    path = [np.zeros((8**j, 27)) for j in range(6)]
    path[0][0, [18, 19]] = [1.55, 1.5]
    decisions = [tree.start(level) for level in path]
    for j, v in enumerate(decisions):
        v[:, 2:6] = [1.5-.1*j, .14-.01*j, .12+.006*j, 2.5]
        z = tree.allocation(path[j], v)
        if j+1 < len(path):
            path[j+1] = tree.move(path[j], z)
    for j in range(4, -1, -1):
        v, future = decisions[j:j+2]
        i, i_future = v[0, 2], future[0, 2]
        v[:, 0] = (.2-.4536-.3*i-.4*(i-path[j][0, 18])
                   +.96*(.95*(future[0, 0]+.8)+.4*(i_future-i)))
    return tree, path, decisions


def test_full_parent_tree_matches_both_target_layers_and_complete_euler_account():
    tree, x, v = fixture()
    target = {'amount': 1.76/2.5, 'dates': ['2026-02', '2026-03']}
    out = history.inspect(tree, x, v, '2025-12', target, 'ratio')
    assert out['denom'] == 'ratio'
    for key, j in [('2026-02', 2), ('2026-03', 3)]:
        row = out['targets'][key]
        assert (row['parent_layer'], row['child_layer'], row['future_layer']) == (j-1, j, j+1)
        assert row['nodes'] == 8**j and row['parent_nodes'] == 8**(j-1)
        assert row['corners'] == row['parent_corners'] == row['positive_multipliers'] == 0
        assert row['level_change']['physical'] == pytest.approx(-.104)
        assert row['level_change']['flexible'] == pytest.approx(-.1)
        assert row['level_change']['protected'] == pytest.approx(-.004)
        assert row['level_change']['earmarked'] == pytest.approx(-.01)
        assert row['level_change']['client'] == pytest.approx(.006)
        assert sum(row['euler_terms'].values()) == pytest.approx(-.05)
        assert max(row['euler_maxima'].values()) < 1.e-14


def test_parent_end_bridge_keeps_ratio_and_level_denominators_separate():
    tree, x, v = fixture()
    z = tree.allocation(x[0], v[0])
    ratio = history.parent_bridge(tree, z, 1.76/2.5, 'ratio')
    level = history.parent_bridge(tree, z, 1.76/2., 'level')
    for item in (ratio, level):
        account = item['bridge']
        assert item['parent_end_532']['flexible'] == pytest.approx(1.5)
        assert account['protected_difference'] == pytest.approx(.06)
        assert account['cover_equation_residual'] == pytest.approx(0.)
        assert account['flexible_difference'] == pytest.approx(
            account['denominator_term']-account['protected_difference'])
    assert ratio['bridge']['denominator_term'] == pytest.approx(.352)
    assert level['bridge']['denominator_term'] == 0.


def test_wrong_clock_incomplete_tree_and_inconsistent_cover_are_rejected():
    tree, x, v = fixture()
    with pytest.raises(ValueError, match='parent clock'):
        history.inspect(tree, x, v, '2026-01', {'amount': 1.76/2.5, 'dates': ['2026-02']}, 'ratio')
    with pytest.raises(ValueError, match='all five steps'):
        history.inspect(tree, x[:-1], v[:-1], '2025-12',
                        {'amount': 1.76/2.5, 'dates': ['2026-02']}, 'ratio')
    with pytest.raises(ValueError, match='cover condition'):
        history.inspect(tree, x, v, '2025-12', {'amount': 1.76/2., 'dates': ['2026-02']}, 'ratio')
