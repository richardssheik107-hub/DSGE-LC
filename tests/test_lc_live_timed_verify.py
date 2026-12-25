"""#385. Synthetic demand and holdings tests without licensed files or a nonlinear solve."""
from itertools import product
from types import SimpleNamespace
import unittest

import numpy as np

from scripts.lc_evidence import live_timed_verify as check


SIGNS = np.array(list(product((-1., 1.), repeat=4)))


class TimedChecks(unittest.TestCase):
    def test_weights_applied_once(self):
        signs = SIGNS[:, 0]
        for shares in [(1, 0, 0), (.5, .5, 0), (.25, .5, .25), (.5, 0, .5)]:
            x = np.zeros((2, 27))
            x[:, 23] = [.11, -.19]
            x[:, 24] = [.05, .07]
            before = np.array([.23, -.41])
            x[:, 0] = x[:, 23]+shares[0]*before
            d, known, queued = check.signal(x, .71, shares, .36, signs)
            np.testing.assert_allclose(known, .71*x[:, 0]+shares[1]*before+x[:, 24])
            np.testing.assert_allclose(queued, shares[2]*before)
            np.testing.assert_allclose((d-known[:, None])/shares[0],
                                       np.tile(.36*signs, (2, 1)), atol=1e-13)
        with self.assertRaises(ValueError):
            check.signal(x, .7, (0, 1, 0), .1, signs)
        with self.assertRaises(ValueError):
            check.signal(x, .7, (.5, .5, .25), .1, signs)

    def test_no_preloaded_deferred_news(self):
        x = np.zeros((1, 28))
        d, first, later = check.signal(x, 0., (.5, .5, 0.), .2, np.array([1.]))
        self.assertAlmostEqual(float(d[0, 0]), .1)
        x[:, 0], x[:, 23], x[:, 24] = d[:, 0], first, later
        d, first, later = check.signal(x, 0., (.5, .5, 0.), .2, np.array([-1.]))
        self.assertAlmostEqual(float(d[0, 0]), 0.)
        self.assertAlmostEqual(float(first[0]), .1)
        self.assertAlmostEqual(float(later[0]), 0.)
        x[:, 0], x[:, 23], x[:, 24] = d[:, 0], first, later
        d, first, _ = check.signal(x, 0., (.5, .5, 0.), .2, np.array([1.]))
        self.assertAlmostEqual(float(first[0]), -.1)

    def test_16_signs_and_positions(self):
        p = SimpleNamespace(shock_persistence=[.3, .4, .5, .6], depreciation=.12,
                            shock_scales=[.2, .07, .08, .09])
        for extra in (False, True):
            m = SimpleNamespace(p=p, now=.5, later=.5, end=0., primitive=[.4, .07, .08, .09],
                                eps=SIGNS, late=.22, ns=27+int(extra))
            t = SimpleNamespace(m=m, extra=extra)
            x = np.zeros((1, m.ns))
            x[:, 14:16] = [.77, -.32]
            z = {k: np.ones(1) for k in ("q", "c", "j", "forward", "planned", "inv",
                                          "a_sc", "a_mica", "a_salt", "down")}
            z.update(next_bonds=np.array([[.2, .1, .3, -.6]]),
                     h=np.array([[-.1, -.25, .35]]), raw_buy=np.ones((1, 2)),
                     raw_use=np.array([[.8, .95]]))
            y = check.transition(t, x, z)[0]
            self.assertEqual(y.shape, (16, m.ns))
            np.testing.assert_allclose(y[:, :4], SIGNS*p.shock_scales)
            np.testing.assert_allclose(y[:, 14:16], np.tile(z["h"][:, :2], (16, 1)))
            np.testing.assert_allclose(y[:, 25:27], np.tile([.2, .05], (16, 1)))
            second = np.delete(y, 3, axis=1)
            np.testing.assert_array_equal(second[::2], second[1::2])
            if extra:
                np.testing.assert_array_equal(y[:, 27], 1.)

    def test_anchor_uses_the_new_portfolio(self):
        ix = 1
        i, key, _ = check.timed.alt.CASES[ix]
        w = check.timed.alt.P["designs"][key]
        p = SimpleNamespace(shock_persistence=[.4]*4, shock_scales=[w[0]*.2, .07, .08, .09])
        center = np.zeros(27)
        center[14:16] = [.73, -.1]
        m = SimpleNamespace(now=w[0], later=w[1], end=w[2], primitive=[.2, .07, .08, .09],
                            p=p, eps=SIGNS, prob=np.ones(16)/16, center=center)
        t = SimpleNamespace(m=m, ix=ix, id=i, h=np.array([-.07, .04, .03]),
                            center=center.copy(), prob=np.ones(8)/8, policy=np.zeros((24, 27)), lam=1.)
        with self.assertRaises(ValueError):
            check.center(t)
        t.center[14:16] = t.h[:2]
        np.testing.assert_array_equal(check.center(t), t.center)
        self.assertEqual(m.center[14], .73)
        t.h[2] += .1
        with self.assertRaises(ValueError):
            check.center(t)

    def test_diagnostics_keep_worst_values(self):
        errors, minima = {}, {}
        for v in (1., .7, 1.2, 1.05):
            check.add(errors, dict(transition=v))
            check.tighten(minima, dict(collateral=v))
        self.assertEqual(errors["transition"], 1.2)
        self.assertEqual(minima["collateral"], .7)
        self.assertEqual(check.threshold("queue"), 1e-11)
        self.assertEqual(check.threshold("transfer"), 1e-12)
        self.assertEqual(check.threshold("stock"), 1e-8)
        with self.assertRaises(ValueError):
            check.add(errors, dict(raw=np.nan))


if __name__ == "__main__":
    unittest.main()
