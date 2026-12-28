"""Synthetic root and two-sign support for the #670 renewal diagnostic."""
from contextlib import contextmanager
from itertools import product
import json
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from scripts.lc_evidence import dispatch_renew_root as renew
from tests.lc_live_highs import setUpModule


S = renew.screen
ROUTES = ('sc', 'mica', 'salt')


class Synthetic:
    ix, mode, closure, ns, nu = 1, 'near', 'worker', 27, 32

    def __init__(self):
        p = SimpleNamespace(beta=.5, gamma=[1., 1., 1., 1.],
                            shock_scales=np.array([.1, .05, .02, .03]),
                            shock_persistence=np.array([.5, .7, .3, .4]))
        self.m = SimpleNamespace(p=p, title_excluded=0., e=.25, late=.25,
                                 pickup_r=.09375, flex_k=1., u=1., marginal_scale=2.,
                                 eps=np.array(list(product((-1., 1.), repeat=4))),
                                 successors=self.successors)
        self.s = np.zeros(27)
        self.s[:4] = self.m.eps[9]*p.shock_scales
        self.s[[0, 1, 23]] += [.07, -.08, .07]

    def allocation(self, x, u):
        n = len(x)
        c = np.ones((n, 4))
        c[:, 1] = u[:, 0]
        fields = dict(consumption=c, bond_price=np.full(n, .5), planned=np.ones(n))
        fields.update({'entry_'+k: np.zeros(n) for k in ROUTES})
        fields.update({'change_'+k: u[:, i+1] for i, k in enumerate(ROUTES)})
        return fields

    def successors(self, x, z):
        m = self.m
        p = m.p
        y = np.repeat(x[:, None, :], 16, axis=1)
        base = x[:, None, :4]*p.shock_persistence
        y[:, :, :4] = base + m.eps*p.shock_scales
        y[:, :, 23] = base[:, :, 0]
        y[:, :, 17] = z['planned'][:, None]
        return y

    def move(self, x, z):
        return self.successors(x, z)[:, 1::2]

    def equations(self, x, z, f, scaled):
        weights = .5*z['consumption'][0, 1]/f['consumption'][:, 1]
        result = np.zeros((1, 32))
        result[:, 7] = .5-weights.mean()
        for j, key in enumerate(ROUTES):
            result[:, 21+j] = -np.mean(weights*f['change_'+key])
        if scaled:
            result[:, 7] /= .5
            result[:, 21:24] /= 2.
        return result

    def data(self):
        opening = self.s[None].copy()
        root = np.zeros((1, 32))
        root[0, 0] = 1.
        old = np.repeat(root, 8, axis=0)
        state1 = self.move(opening, self.allocation(opening, root))[0].copy()
        x = [opening, state1, *[np.broadcast_to(0., (8**j, 27)) for j in range(2, 7)]]
        v = [root, old, *[np.broadcast_to(0., (8**j, 32)) for j in range(2, 7)]]
        new = old.copy()
        new[::2, 0] = 1.25
        new[1::2, 1] = -.4
        return x, v, new


def controls(t, x, v):
    return t.allocation(x, v), {'budget': 0.}, {'strict': 1.}


def parent(t, x, z, y, v, terminal):
    assert not terminal
    f = t.allocation(y, v)
    return {**{k: S.peak(t.equations(x, z, f, s))
               for k, s in (('raw', False), ('scaled', True))},
            'fold_raw': 0., 'fold_scaled': 0.}, {'collateral': 1.}


def margins(t, x, v):
    return [dict(month=j, n=len(state), net=1., over=0, nonpositive=0) for j, state in enumerate(x)]


@contextmanager
def installed(t):
    with (patch.object(S.accounts, 'controls', controls),
          patch.object(S.timed, 'center'),
          patch.object(S.timed, 'transition', side_effect=lambda model, x, z: t.successors(x, z)),
          patch.object(S, 'parent', side_effect=parent) as calls,
          patch.object(S.arrival.s.d, 'margins', margins)):
        yield calls


class RenewRootTests(unittest.TestCase):
    def test_positive_control_and_joint_certificate_on_both_signs(self):
        t = Synthetic()
        x, v, fresh = t.data()
        with installed(t) as calls:
            result = renew.audit(t, x, v, fresh)
        self.assertEqual(result['stage'], 'root_rejected')
        self.assertEqual(calls.call_count, 4)
        for i, call in enumerate(calls.call_args_list):
            np.testing.assert_array_equal(call.args[4], v[1] if i < 2 else fresh)
            self.assertAlmostEqual(call.args[1][0, 3], .03 if i % 2 == 0 else -.03)
            self.assertAlmostEqual(call.args[3][0, 3], .042 if i % 2 == 0 else .018)
        for original, renewed in zip(result['original'], result['renewed'], strict=True):
            self.assertTrue(original['passed'])
            self.assertFalse(renewed['passed'])
            self.assertEqual(renewed['branches'], 16)
            self.assertEqual(len(renewed['raw_rows']), 32)
            self.assertAlmostEqual(renewed['raw_rows'][7], .05)
            self.assertAlmostEqual(renewed['raw_rows'][21], .1)
            self.assertAlmostEqual(renewed['scaled_rows'][7], .1)
            self.assertAlmostEqual(renewed['scaled_rows'][21], .05)
        self.assertEqual([r['sign'] for r in result['renewed']], [9, 8])
        bounds = result['bounds']
        self.assertEqual(bounds['bond']['stage'], 'compatible')
        self.assertEqual(bounds['lines']['stage'], 'compatible')
        self.assertEqual(bounds['joint']['stage'], 'excluded')
        self.assertAlmostEqual(bounds['joint']['low'], .1)
        self.assertAlmostEqual(bounds['joint']['high'], .1)
        np.testing.assert_array_equal(t.s, x[0][0])
        json.dumps(result, allow_nan=False)

    def test_rejects_changed_branch_order_and_aborts_before_renewal_if_control_fails(self):
        t = Synthetic()
        x, v, fresh = t.data()
        with installed(t) as calls:
            with self.assertRaisesRegex(ValueError, 'child order'):
                renew.audit(t, [x[0], x[1][::-1], *x[2:]], v, fresh)
            self.assertEqual(calls.call_count, 0)
            with self.assertRaisesRegex(ValueError, 'positive control'):
                renew.audit(t, x, [v[0], fresh, *v[2:]], v[1])
            self.assertEqual(calls.call_count, 2)

    def test_missing_successor_rejected_and_unchanged_controls_pass(self):
        t = Synthetic()
        x, v, fresh = t.data()
        with installed(t):
            with self.assertRaisesRegex(ValueError, 'support'):
                renew.audit(t, x, v, fresh[:-1])
            result = renew.audit(t, x, v, v[1].copy())
        self.assertEqual(result['stage'], 'consistent')
        self.assertEqual(result['original'], result['renewed'])
        self.assertEqual(result['bounds']['joint']['high'], 0.)


if __name__ == '__main__':
    unittest.main()
