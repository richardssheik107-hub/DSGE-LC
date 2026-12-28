"""Synthetic sign, calendar, and archive checks for the #695 reader."""

from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

from scripts.lc_evidence import dispatch_signal_inputs as s
from tests.test_lc_delivery_memory_score import LogTree, tree


class SignalInputsTest(unittest.TestCase):
    def setUp(self):
        self.t = LogTree()
        self.t.mode = 'near'
        self.base = Path('synthetic-study/old')
        self.root = object()
        self.days = s.DAYS
        self.first = self.days[0]
        self.slopes = {}
        self.panel = {}
        self.sealed = {}
        self.change = [.02, -.01]
        self.visits = []
        self.invalid_layer = False
        self.invalid_shift = False
        for i, d in reversed(list(enumerate(self.days))):
            request = [.1+i*.001, -.2+i*.002]
            baseline = [0., .01]
            self.slopes[d] = dict(request=request, unchanged=baseline,
                                  gap=np.subtract(request, baseline).tolist(),
                                  response=dict(nearest=dict(control=self.change)))
            self.panel[d] = dict(g=request[0], prev=request[1], spot=0., primary=0.,
                                 steel=0., stock=0., basis=0., signal=0.)
            for k in range(8):
                self.sealed[d, k] = dict(passed=True, receipt=f'{d}/pair{k}')
        for obj, name, args in (
            (s.lag, 'prepare', dict(return_value=(self.t, self.source, {'id': 571}, {}, self.slopes))),
            (s.release, 'attest', dict(return_value=(self.sealed, []))),
            (s.market.seq.market, 'panel', dict(return_value=self.panel)),
            (s, 'digest', dict(side_effect=lambda p: '/'.join(p.parts[-3:-1]))),
            (s.lag.prev, 'load', dict(side_effect=self.load_pair)),
        ):
            mock = patch.object(obj, name, **args)
            mock.start()
            self.addCleanup(mock.stop)

    def source(self, d, k):
        self.visits.append((d, k))
        month, target = s.market.opening(d)
        j = target-1
        if self.invalid_layer and d == self.first and k == 0:
            j += 1
        key = dict(id=571, day=d, month=month, layer=j, sign=2*k+1, delta=self.change)
        return key, *tree(self.t, 1., k, .03)

    def load_pair(self, t, folder, key):
        d, j = key['day'], key['layer']
        k = (key['sign']-1)//2
        shift = [.03, -.01] if self.invalid_shift else self.change
        x, v = tree(t, 1., k, .03, shift)
        parent = v[j-1]
        branch = np.arange(len(parent))
        parent[:, 16] = parent[:, 0]+.03+.001*self.days.index(d)+.01*k+.02*branch
        parent[:, 5] = parent[:, 4]-.02+.008*k-.015*branch
        for i in range(j-1, len(x)-1):
            x[i+1] = t.move(x[i], t.allocation(x[i], v[i])).reshape(-1, 27)
        return dict(passed=True), (x, v)

    def test_order_and_mean_of_parent_logs(self):
        terms, solved = s.load(self.base, self.root, 'B')
        self.assertEqual(tuple(terms), self.days)
        self.assertEqual(self.visits, [(d, k) for d in self.days for k in range(8)])
        expected = []
        for i, d in enumerate(self.days):
            average_branch = (8**(s.market.opening(d)[1]-2)-1)/2
            expected.append([.03+.001*i+.035+.02*average_branch, -.02+.028-.015*average_branch])
        self.assertEqual(solved.shape, (22, 2))
        np.testing.assert_allclose(solved, expected, atol=1.e-12, rtol=0.)
        s.lag.prepare.assert_called_once_with(self.base.resolve(), 1, 'near', 'B')
        s.release.attest.assert_called_once_with(
            self.base.resolve()/'前期载荷571', 1, 'near', {'id': 571})

    def test_wrong_target_layer_rejected(self):
        self.invalid_layer = True
        with self.assertRaisesRegex(ValueError, 'target layer'):
            s.load(self.base, self.root, 'A')

    def test_changed_quote_rejected(self):
        self.panel[self.first]['prev'] += .01
        with self.assertRaisesRegex(ValueError, 'observed plan and basis'):
            s.load(self.base, self.root, 'A')

    def test_missing_pair_rejected(self):
        self.sealed.pop((self.first, 7))
        with self.assertRaisesRegex(ValueError, 'Complete #571 cohort'):
            s.load(self.base, self.root, 'A')

    def test_changed_root_shift_rejected(self):
        self.invalid_shift = True
        with self.assertRaises((ValueError, AssertionError)):
            s.load(self.base, self.root, 'A')


if __name__ == '__main__':
    unittest.main()
