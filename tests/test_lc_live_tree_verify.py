"""Portable checks for the read-only tree review. Optional --local reads one completed case."""
from itertools import product
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

import numpy as np

from scripts.lc_evidence import live_tree_verify as check


class Review(unittest.TestCase):
    def test_fixed_sample_and_retained_violation(self):
        a = check.indices(5, {})
        b = check.indices(5, dict(first=721, tight=1208))
        self.assertTrue({0, 8**5//2, 8**5-1}.issubset(a.tolist()))
        self.assertEqual(len(a), 32)
        self.assertEqual(sorted(set(a.tolist()) | {721, 1208}), b.tolist())
        self.assertEqual(check.indices(0, {}).tolist(), [0])
        self.assertEqual(check.indices(1, {}).tolist(), list(range(8)))
        with self.assertRaises(ValueError):
            check.indices(1, dict(first=8))

    def test_terminal_gain_is_only_excess(self):
        rng = np.random.default_rng(371)
        m = SimpleNamespace(npositive=25, scale=np.ones(28), c0=SimpleNamespace(wage=2., output=4.))
        h = np.array([1., 2., -3.])
        policy = np.zeros((25, 28))
        policy[0, 12], policy[2, 13] = .2, -.1
        t = SimpleNamespace(m=m, h=h, center=np.zeros(28), policy=policy, closure='worker')
        x = rng.standard_normal((2, 28))
        x[:, 14:16] = [h[:2], [3., -1.]]
        x[:, 16] = .9
        original = x.copy()
        z = {'spot': np.array([1., 1.])}
        v = np.column_stack((x@policy.T, np.tile(h[:2], (2, 1))))
        v[1, 0] += .04
        v[1, 2] += .03
        v[:, [3, 4, 7]] = .1
        r, s, _, gain = check.terminal(t, x, v, z, np.zeros((2, 3)))
        np.testing.assert_allclose(gain, [0., .3])
        np.testing.assert_array_equal(x, original)
        np.testing.assert_allclose(r, 0., atol=1.e-14)
        np.testing.assert_allclose(r, s)
        t.closure = 'financier'
        other, _, _, _ = check.terminal(t, x, v, z, np.zeros((2, 3)))
        self.assertAlmostEqual(abs(other).max(), .1)
        v[0, -1] += .15
        _, _, err, _ = check.terminal(t, x, v, z, np.zeros((2, 3)))
        self.assertAlmostEqual(err['terminal_h'][0], .15)

    def test_full_transition_and_queue(self):
        p = SimpleNamespace(shock_persistence=[.8, .7, .6, .5], shock_scales=[.1, .2, .03, .01],
                            depreciation=.1)
        m = SimpleNamespace(eps=np.array(list(product((-1., 1.), repeat=4))), p=p, late=.4, ns=28)
        x = np.zeros((1, 28))
        x[0, [0, 23, 24, 6, 7, 8, 9, 10, 25, 26]] = [.15, .05, .2, 1., 2., 3., 4., 5., 6., 7.]
        z = dict.fromkeys(('q', 'j', 'c', 'planned', 'forward', 'a_sc', 'a_mica', 'a_salt', 'inv', 'down'),
                          np.array([2.]))
        z.update(next_bonds=np.zeros((1, 4)), h=np.zeros((1, 3)), raw_buy=np.array([[.9, .8]]),
                 raw_use=np.ones((1, 2)))
        y = check.transition(m, x, z, True)[0]
        self.assertEqual(y.shape, (16, 28))
        np.testing.assert_allclose(y[0, 6:11], [5.4, 3., 2., 2., 3.6])
        np.testing.assert_allclose(y[0, 23:], [.52, .1, 5.9, 6.8, 2.])
        np.testing.assert_allclose(y[:, 0]-y[:, 23], m.eps[:, 0]*.1)
        self.assertAlmostEqual(y[0, 19], 1.2)
        other = np.arange(28) != 3
        np.testing.assert_array_equal(y[::2, other], y[1::2, other])
        self.assertTrue(np.all(y[1::2, 3] > y[::2, 3]))

    def test_economic_failure_and_independence_are_different(self):
        err = dict(ledger=np.array([0., 0.]), raw=np.array([1.e-13, 1.e-12]))
        z = check.summarize([0, 19], err, dict(transition=np.zeros(2)), np.array([1., -.001]), ['a', 'b'])
        self.assertTrue(z['verified'])
        self.assertFalse(z['passed'])
        self.assertEqual(z['first']['index'], 19)
        self.assertEqual(z['first']['constraint'], 'b')
        wrong = check.summarize([0, 19], err, dict(transition=np.array([0., 1.e-4])), np.ones(2), ['a', 'b'])
        self.assertFalse(wrong['verified'])
        err['settlement'] = np.array([2.e-12, 0.])
        again = check.summarize([0, 19], err, dict(slack=np.zeros(2)), np.ones(2), ['a', 'b'])
        self.assertEqual(again['first']['reasons'], ['settlement'])


def local(run, parts, folder):
    from scripts.lc_evidence.live_tree import Tree
    from scripts.lc_evidence.record import read, require
    meta = read(folder/'audit.json')
    tree = Tree(run, parts, 5, meta['case'], meta['closure'])
    record = check.verify(tree, folder)
    require(record['verified'], 'Independent reconstruction differs')
    json.dumps(record, allow_nan=False)
    print({k: record[k] for k in ['case', 'closure', 'depth', 'sampled', 'expanded',
                                  'recorded_passed', 'sample_passed', 'verified', 'first']})


if __name__ == '__main__':
    if sys.argv[1:2] == ['--local']:
        local(*map(Path, sys.argv[2:]))
    else:
        unittest.main()
