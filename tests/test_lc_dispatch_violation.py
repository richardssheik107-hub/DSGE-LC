"""Small synthetic checks of the #637 reduced-path diagnostics."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from scripts.lc_evidence import dispatch_violation as violation


def layers(depth):
    states = [np.column_stack((np.full(8**j, j), np.arange(8**j))) for j in range(depth+1)]
    controls = [np.column_stack((x[:, 0]+10, x[:, 1]+100)) for x in states]
    return states, controls


def issue(rows, worst, minimum):
    return dict(rows=rows, worst=worst, minimum=minimum)


class ViolationTest(unittest.TestCase):
    def test_describe_reconstructs_reduced_branches_and_ancestors(self):
        x, v = layers(3)
        self.assertEqual(violation.describe(x, v, 3, 0o537), dict(
            position=0o537, branches=[5, 3, 7],
            states=[[0, 0], [1, 0o5], [2, 0o53], [3, 0o537]],
            controls=[[10, 100], [11, 105], [12, 100+0o53], [13, 100+0o537]],
        ))
        self.assertEqual(violation.describe(x, v, 3, 0o027)['branches'], [0, 2, 7])
        self.assertEqual(violation.describe(x, v, 0, 0),
                         dict(position=0, branches=[], states=[[0, 0]], controls=[[10, 100]]))
        for j, k in ((-1, 0), (4, 0), (2, -1), (2, 64)):
            with self.subTest(j=j, k=k), self.assertRaisesRegex(ValueError, 'Tree address'):
                violation.describe(x, v, j, k)

    def test_summarize_counts_shared_positions_once_per_sign_and_layer(self):
        a = dict(sign=3, issues={'net_fee': {'1': issue([0, 7], 7, -.25), '2': issue([1], 1, -.5)}})
        b = dict(sign=2, issues={'net_fee': {'2': issue([1, 9], 9, -.75)},
                                  'wealth': {'0': issue([0], 0, 0.)}})
        self.assertEqual(violation.summarize([a, b]), {
            'net_fee': {'1': dict(positions=2, signs=1, minimum=-.25),
                        '2': dict(positions=3, signs=2, minimum=-.75)},
            'wealth': {'0': dict(positions=1, signs=1, minimum=0.)},
        })
        self.assertEqual(violation.summarize([dict(sign=3, issues={})]), {})

    def test_summarize_rejects_worst_address_not_certified_as_violating(self):
        for row in (issue([1, 3], 2, -.5), issue([1, 3], 8, -.5),
                    issue([1, 1], 1, -.5), issue([1, 3], 3, .5)):
            record = dict(sign=1, issues={'net_fee': {'1': row}})
            with self.subTest(row=row), self.assertRaisesRegex(ValueError, 'Complete violation index'):
                violation.summarize([record])

    def test_scan_preserves_terminal_only_violations_and_true_worst_across_batches(self):
        depth = 4
        x, v = layers(depth)

        def accounting_detail(t, states, allocation):
            j, pos = int(states[0, 0]), states[:, 1]
            net_fee = np.ones(len(states))
            collateral = np.ones(len(states))
            if j == depth:
                net_fee[pos == 639] = 0.
                net_fee[pos == 640] = -.25
                net_fee[pos == 1702] = -.75
                net_fee[pos == 2050] = -.75
                collateral[pos == 640] = -.125
            excluded = np.full(len(states), -5.)
            return {'margins': dict(urgency=excluded, inv=excluded, debt_D=excluded,
                                    net_fee=net_fee, collateral=collateral)}

        t = SimpleNamespace(allocation=lambda states, controls: None)
        with patch.object(violation.screen.accounts, 'detail', side_effect=accounting_detail):
            actual = violation.scan(t, x, v)
        fee = dict(issue([639, 640, 1702, 2050], 1702, -.75),
                   paths=[violation.describe(x, v, depth, k) for k in (639, 1702)])
        collateral = dict(issue([640], 640, -.125),
                          paths=[violation.describe(x, v, depth, 640)])
        self.assertEqual(actual, dict(minimum=-.75,
                                     issues={'net_fee': {'4': fee}, 'collateral': {'4': collateral}}))
        self.assertEqual(violation.summarize([dict(sign=1, **actual)])['net_fee'],
                         {'4': dict(positions=4, signs=1, minimum=-.75)})


if __name__ == '__main__':
    unittest.main()
