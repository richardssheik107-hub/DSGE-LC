"""Synthetic tests of the frozen-choice F financial decomposition."""

from copy import deepcopy
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from scripts.lc_evidence import delivery_worker_finance as finance
from scripts.lc_evidence.delivery_history_release import validate_counts


KEY = dict(cover=.7, sign=5, ratio=1.3, delta=[0., 0.])


class Tree:
    ns = 27

    def __init__(self, rho=.8):
        p = SimpleNamespace(shock_persistence=(.4, .3, .2, rho),
                            shock_scales=(.02, .03, .05, .1), collateral_bar=.2)
        self.m = SimpleNamespace(p=p, eps=finance.SIGN_ORDER.copy(),
                                 now=.5, later=.5, end=0., primitive=(.04, .03, .05, .1))
        self.m.successors = self.successors
        self.s = self.opening(KEY['sign'])

    def opening(self, sign):
        state = np.zeros(self.ns)
        state[:4] = self.m.eps[sign] * self.m.p.shock_scales
        state[11] = -2.
        state[16] = 1.
        return state

    def allocation(self, x, v):
        inherited_f = -x[:, 11:14].sum(axis=1)
        old_f = -x[:, 14:16].sum(axis=1)
        wealth = inherited_f + old_f * (v[:, 4] - x[:, 16])
        next_f = wealth - v[:, 10]
        zz = np.zeros(len(x))
        h = np.column_stack([v[:, 24:26], -v[:, 24:26].sum(axis=1)])
        return dict(spot=v[:, 4], forward=v[:, 5], bond_price=np.ones(len(x)),
                    next_bonds=np.column_stack([-next_f, zz, zz, next_f]), h=h,
                    collateral=.2 * np.exp(x[:, 3]), consumption=v[:, 7:11])

    def successors(self, x, z):
        y = np.repeat(x[:, None], 16, axis=1)
        y[:, :, :4] = x[:, None, :4] * self.m.p.shock_persistence + self.m.eps * self.m.p.shock_scales
        y[:, :, 11:14] = z['next_bonds'][:, None, :3]
        y[:, :, 14:16] = z['h'][:, None, :2]
        y[:, :, 16] = z['forward'][:, None]
        return y

    def move(self, x, z):
        return self.successors(x, z)[:, 1::2]


def saved_tree(t, v, sign):
    result = [t.opening(sign)[None, :]]
    for u in v[:-1]:
        last = result[-1]
        result.append(t.move(last, t.allocation(last, u)).reshape(-1, 27))
    return result


def fixtures(initial_h, *, old_strike_loss=False, rho=.8):
    t = Tree(rho)
    v = [np.zeros((8**j, 32)) for j in range(finance.H + 1)]
    for u in v:
        u[:, 4:6] = 1.
        u[:, 7:11] = .2
    v[0][0, 24] = initial_h
    if old_strike_loss:
        v[1][0, 4] = 2.
    x = saved_tree(t, v, KEY['sign'])
    checks = []
    for sign in (KEY['sign'], KEY['sign'] - 1):
        minima = {'collateral': np.inf, 'wealth': np.inf}

        def review(states, choices):
            z = t.allocation(states, choices)
            old_f = -states[:, 11:14].sum(axis=1)
            due = (z['spot'] - states[:, 16]) * -states[:, 14:16].sum(axis=1)
            requirement = z['collateral'] * z['spot'] * abs(z['h'][:, 2])
            minima['wealth'] = min(minima['wealth'], float((old_f + due).min()))
            minima['collateral'] = min(minima['collateral'], float((z['next_bonds'][:, 3] - requirement).min()))

        levels = saved_tree(t, v, sign)
        for j,(a,u) in enumerate(zip(levels,v,strict=True)):
            review(a,u)
            if j < finance.H:
                review(t.successors(a,t.allocation(a,u)).reshape(-1,27), np.repeat(v[j+1],2,axis=0))
        bad = {k: w for k, w in minima.items() if w <= 0.}
        scan = dict(branches=9360, minimum=min(minima.values()), bad=bad, failed={})
        checks.append(dict(sign=sign, limit=0., passed=not bad, scan=scan,
                           margins=[dict(nonpositive=0, over=0, worker_over=0,
                                         worker_old_over=0, worker_negative=0)]))
    return t,x,v,checks


class WorkerFinanceTests(unittest.TestCase):
    def inspect(self, t, x, v, checks):
        with patch.object(finance.verified.memory, 'root', side_effect=lambda t, cover, sign, ratio, d: t.opening(sign)), \
             patch.object(finance.ck.timed, 'transition', side_effect=lambda t, x, z: t.successors(x, z)):
            result = finance.inspect(t,x,v,KEY,checks)
        validate_counts(result)
        return result

    def test_high_only_collateral_is_repaired_at_zero_margin_and_low_path_survives(self):
        t,x,v,checks = fixtures(9.8)
        self.assertEqual([q['passed'] for q in checks], [False,True])
        orig = t.s
        for a in (*x,*v):
            a.flags.writeable = False
        result = self.inspect(t,x,v,checks)
        self.assertEqual(result['collateral_failure'], 1)
        self.assertEqual(result['wealth_failure'], 0)
        self.assertEqual(result['zero_margin_repairs_all_collateral'], 1)
        self.assertEqual(result['zero_margin_still_financial_failure'], 0)
        self.assertEqual(result['minimum_collateral_path_checked'], 1)
        self.assertEqual(result['minimum_collateral_path_still_fails'], 0)
        self.assertEqual(result['layers']['layer_0']['first_collateral_failure'], 1)
        self.assertTrue(all(not q['first_wealth_failure'] for q in result['layers'].values()))
        self.assertIs(t.s,orig)

    def test_lowest_possible_collateral_can_still_fail_with_positive_unencumbered_cash(self):
        t,x,v,checks = fixtures(11.)
        result = self.inspect(t,x,v,checks)
        self.assertEqual(result['minimum_collateral_path_collateral_failure'], 1)
        self.assertEqual(result['minimum_collateral_path_wealth_failure'], 0)
        self.assertEqual(result['zero_margin_repairs_all_collateral'], 1)

    def test_settlement_turns_positive_inherited_bonds_negative_and_carries_forward(self):
        t,x,v,checks = fixtures(2.,old_strike_loss=True)
        result = self.inspect(t,x,v,checks)
        self.assertEqual(result['wealth_failure_settlement_needed'], 1)
        self.assertEqual(result['wealth_failure_inherited_nonpositive'], 1)
        self.assertEqual(result['zero_margin_still_collateral_failure'], 1)
        self.assertEqual(result['zero_margin_still_financial_failure'], 1)
        self.assertEqual(result['minimum_collateral_path_wealth_failure'], 1)
        self.assertEqual(result['layers']['layer_0']['wealth_failure'], 0)
        self.assertEqual(result['layers']['layer_1']['first_wealth_failure'], 1)
        self.assertEqual(result['layers']['layer_1']['worst_wealth_settlement_needed'], 1)
        self.assertEqual(result['layers']['layer_2']['worst_wealth_inherited_nonpositive'], 1)
        self.assertEqual(result['layers']['layer_2']['wealth_failure_without_negative_settlement'], 1)

    def test_negative_persistence_withholds_lowest_path_claim(self):
        t,x,v,checks = fixtures(11.,rho=-.5)
        result = self.inspect(t,x,v,checks)
        self.assertEqual(result['collateral_failure'], 1)
        self.assertEqual(result['minimum_collateral_path_checked'], 0)
        self.assertEqual(result['minimum_collateral_path_still_fails'], 0)

    def test_zero_cash_at_a_nonworst_path_still_fails_the_strict_gate(self):
        # The worst margin is driven by the haircut. Another failing path
        # remains at the disallowed zero cash boundary after removing margin.
        assets = np.array([[-10., 2., 1., 2., 0., 55.], [-1., 1., 0., 1., 0., 5.]])
        flags = finance._flags(assets)
        self.assertEqual(flags['zero_margin_still_collateral_failure'], 1)
        self.assertEqual(flags['worst_collateral_fails_at_zero_margin'], 0)
        self.assertEqual(flags['zero_margin_repairs_all_collateral'], 0)

    def test_rejects_mismatched_receipt_cash_account_and_numerical_failure(self):
        t,x,v,checks = fixtures(11.)
        changed = deepcopy(checks)
        changed[1]['scan']['bad']['collateral'] -= .01
        changed[1]['scan']['minimum'] -= .01
        with self.assertRaisesRegex(ValueError,'Reproduced #574'):
            self.inspect(t,x,v,changed)
        changed = deepcopy(checks)
        changed[0]['limit'] = 1.e-6
        with self.assertRaisesRegex(ValueError,'numerically closed'):
            self.inspect(t,x,v,changed)
        root, policy = x[0],v[0]
        wrong = t.allocation(root,policy)
        wrong['next_bonds'] += np.array([[.01,0.,0.,-.01]])
        with self.assertRaisesRegex(ValueError,'cash identity'):
            finance._assets(t,root,policy,wrong)


if __name__ == '__main__':
    unittest.main()
