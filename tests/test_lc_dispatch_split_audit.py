"""Synthetic address and timing faults for the #785 independent audit."""
from dataclasses import asdict, replace
from types import SimpleNamespace
from unittest.mock import patch
import unittest

import numpy as np

from model.dsge.parameters import Parameters
from scripts.lc_evidence import dispatch_split_audit as audit


class Wrapper(SimpleNamespace):
    def __getattr__(self, key):
        return getattr(self.base_model, key)


def fixture():
    p = Parameters()
    b = SimpleNamespace(p=p, now=1., later=0., end=0., primitive=p.shock_scales,
                        eps=audit.SIGNS.copy(), prob=np.full(16, 1./16.), u=.2)
    m = Wrapper(base_model=b, positive_anchor=np.ones(24), pickup_r=.09375,
                flex_k=b.u, title_excluded=0., link=0.)
    t = SimpleNamespace(m=m, clock=m, id=6, ix=1, mode='near', kind='near', depth=4,
                        closure='worker', consumption=9, extra=False, ns=27, nu=32,
                        adjust=1., lam=1., policy=np.zeros((24, 27)), h=np.zeros(3),
                        center=np.zeros(27), unit=.1, volume=1., var=.2, prob=np.full(8, 1./8.),
                        fixed=np.delete(np.arange(26), [3, 4, 7]), free=np.array([3, 4, 7]),
                        change=np.ones(2), artifact='i1', origin='both', place=1, n=8)
    key = dict(id=571, ix=1, mode='near', layer=2, day='2026-03', sign=9,
               delta=[.002, -.003], ratio=1.1)
    x = np.zeros(27)
    x[:4] = audit.SIGNS[9]*b.primitive
    x[[0, 23]] += key['delta'][0]
    x[1] += key['delta'][1]
    x[17] = key['ratio']
    twin = x.copy()
    twin[3] *= -1.
    frozen = dict(key=key.copy(), starts=[x, twin], params=asdict(p),
                  primitive=b.primitive, base={}, cache=audit._cache(t))
    b.now = b.later = .5
    b.p = replace(p, shock_scales=(.5*b.primitive[0], *b.primitive[1:]))
    t.s = x.copy()
    t.s[0] = (x[0]+x[23])/2.
    controls = [np.zeros((8**j, 32)) for j in range(5)]
    for j, v in enumerate(controls):
        v[:, 16] = .001*(j+1)+np.arange(len(v))*.0001
    return t, key, frozen, controls


def propagate(t, v):
    """Recover delayed news from the parent state as in the economic kernel."""
    states = [t.s[None].copy()]
    for j in range(4):
        parent = states[-1]
        y = np.zeros((len(parent), 8, 27))
        y[:, :, :4] = parent[:, None, :4]*t.m.p.shock_persistence
        y[:, :, 0] += parent[:, 0, None]-parent[:, 23, None]
        y[:, :, 23] = y[:, :, 0]
        y[:, :, :4] += audit.KEPT*t.m.p.shock_scales
        y[:, :, 4] = np.exp(v[j][:, 0, None])
        y[:, :, 17] = np.exp(v[j][:, 16, None])
        states.append(y.reshape(-1, 27))
    return states


class SplitAudit(unittest.TestCase):
    def test_original_half_news_and_unmodified_historical_demand(self):
        t, _, f, v = fixture()
        x = propagate(t, v)
        self.assertAlmostEqual(t.s[23], .002)
        self.assertAlmostEqual(t.s[0]-.002, .5*f['primitive'][0])
        self.assertLess(audit._path(x, v, f, 0, t.m.positive_anchor), 1.e-13)
        for column in (0, 1, 17, 23):
            faulty = x[0].copy()
            faulty[0, column] *= .5
            with self.assertRaisesRegex(ValueError, 'opening innovation'):
                audit._path([faulty]+x[1:], v, f, 0, t.m.positive_anchor)

    def test_every_lag_sign_raw_scale_and_plan_including_the_leaf(self):
        t, _, f, v = fixture()
        x = propagate(t, v)
        for j in range(1, 5):
            for column in (0, 1, 2, 3, 4, 17, 23, 24):
                with self.subTest(layer=j, column=column):
                    x[j][-1, column] += .0001
                    with self.assertRaisesRegex(ValueError, 'Addressed'):
                        audit._path(x, v, f, 0, t.m.positive_anchor)
                    x[j][-1, column] -= .0001
        # Swapping all siblings with opposite demand signs preserves their mean.
        x[4][[0, 4]] = x[4][[4, 0]]
        with self.assertRaisesRegex(ValueError, 'Addressed'):
            audit._path(x, v, f, 0, t.m.positive_anchor)

    def test_disallow_outer_shadow_even_if_values_agree(self):
        t, _, f, _ = fixture()
        self.assertEqual(audit._cache(t), f['cache'])
        for field in ('now', 'later', 'end', 'p', 'primitive', 'eps'):
            setattr(t.m, field, getattr(t.m, field))
            with self.assertRaisesRegex(ValueError, 'Unshadowed'):
                audit._cache(t)
            delattr(t.m, field)

    def test_original_primitive_versus_timed_shock_and_boundary(self):
        t, _, f, _ = fixture()
        b = t.m.base_model
        with patch.object(audit.old.par, 'values', return_value={}):
            audit._kernel(t, f)
            for obj, field, value in (
                    (b, 'p', Parameters()), (b, 'later', 0.), (b, 'primitive', b.p.shock_scales),
                    (b, 'p', replace(b.p, beta=.97)), (t, 'ix', 3), (t, 'lam', .5)):
                with patch.object(obj, field, value), self.assertRaises(ValueError):
                    audit._kernel(t, f)
            for field in ('policy', 'h', 'center', 'prob', 'change'):
                a = getattr(t, field)
                old = a.flat[0]
                a.flat[0] += .001
                with self.assertRaises(ValueError):
                    audit._kernel(t, f)
                a.flat[0] = old

    def test_fully_reopen_both_signs_and_preserve_failure(self):
        t, key, f, v = fixture()
        x = propagate(t, v)
        original = t.s

        def verdict(tree, states, controls, metadata, sign, expected):
            np.testing.assert_array_equal(states[0][0], expected)
            return dict(sign=sign, passed=sign == 9, branches=9360, maxima=dict(transition=0.))

        with patch.object(audit.old.par, 'values', return_value={}), patch.object(
                audit.old.arrival.b, 'states', side_effect=propagate), patch.object(
                audit.old, '_sign', side_effect=verdict):
            rows = audit.verify(t, x, v, key, f)
            self.assertEqual([(r['sign'], r['passed']) for r in rows], [(9, True), (8, False)])
            self.assertIs(t.s, original)
            x[3][10, 18] = .0001
            with self.assertRaisesRegex(ValueError, 'collateral'):
                audit.verify(t, x, v, key, f)
            self.assertIs(t.s, original)

    def test_late_freeze_and_changed_historical_key_rejected(self):
        t, key, f, v = fixture()
        with self.assertRaisesRegex(ValueError, 'Unsplit'):
            audit.freeze(t, t.s, key)
        with self.assertRaisesRegex(ValueError, 'Same #571'):
            audit.verify(t, propagate(t, v), v, dict(key, delta=[0., 0.]), f)
