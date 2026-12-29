"""Synthetic per-address checks for the frozen #816 reference."""
import unittest
from types import SimpleNamespace as NS
from unittest.mock import patch

import numpy as np

from scripts.lc_evidence import dispatch_v2_residuals as audit


class Reference:
    """An exact clearing point except for signed tiny order residuals."""
    ns, nu, ix, mode, closure, extra, lam = 27, 32, 1, "near", "worker", False, 1.
    volume = unit = 1.

    def __init__(self):
        p = NS(beta=1., gamma=(1.,)*4, epsilon=2., labor_weight=1., labor_elasticity_power=1.,
               depreciation=0., ramp_weights=np.array([.3, .7]), pj_bar=0., chi_j=0.,
               congestion=0., debt_floors=np.zeros(3))
        self.m = self.clock = NS(p=p, c0=NS(wage=1., q=1., spot=1., output=1.),
            nu=26, npositive=24, e=.25, late=.25, tau=.5, pickup_r=.09375, title_excluded=0.,
            loss=.99, flex_k=1., u=1., storage=True, carry=True, prob=np.full(16, .0625),
            kB=1., kR=1., pref=1., qref=1., change=0., cscale=0., chi=0., eta=2.,
            shares=np.ones(3)/3, other=np.ones(3), ded=1., mix=np.ones(3)/3, conditions=self.conditions)
        self.fixed = np.delete(np.arange(26), [3, 4, 7])
        self.prob = np.full(8, .125)
        self.s = np.zeros(27)
        self.s[[0, 6, 17]] = 1.
        self.damage = None

    def move(self, x, z):
        y = np.repeat(x[:, None], 8, axis=1)
        y[:, :, 0] *= 2.
        return y

    def allocation(self, x, v):
        n = len(x)
        z = {k: np.ones(n) for k in ("omega", "p0", "pb", "w", "nw", "planned", "q",
            "spot", "forward", "bond_price", "a_sc", "a_mica", "a_salt")}
        z.update(j=np.zeros(n), raw_bond_sum=np.zeros(n), inv=np.zeros(n), h=np.zeros((n, 3)),
            consumption=np.ones((n, 4)), shadow=np.zeros((n, 5)), raw_rho=np.zeros((n, 2)),
            raw_end=np.zeros((n, 2)), next_bonds=np.zeros((n, 3)), mult=np.zeros((n, 6)),
            space=np.ones((n, 6)), noise=v[:, 0])
        z["consumption"][:, 2] = x[:, 0]
        if self.damage == "H" and n == 512:
            z["planned"][0] += .05
        return z

    def conditions(self, x, z, f, scaled, prob):
        out = np.zeros((len(x), 26))
        out[:, 5], out[:, 8], out[:, 19] = z["noise"], .5, .25
        return out.ravel()

    def equations(self, x, z, child, scaled):
        out = np.zeros((len(x), 32))
        out[:, 5] = z["noise"]
        if self.damage == "debt":
            out[:, 8] = .5
        return out

    def residual(self, x, v, scaled):
        out = np.zeros((len(x), 32))
        out[:, 5] = v[:, 0]
        if self.damage == "leaf" and scaled:
            out[0, 7] = 1.
        return out

    def measure(self, X, V):
        raw = [1.e-10]*5
        if self.damage == "peak":
            raw[2] = 0.
        return dict(raw=raw, score=[1.e-10]*5, limit=1.e-10, merit=1.)


class TestRows(unittest.TestCase):
    def setUp(self):
        self.t = Reference()
        self.X, self.V = [], []
        for j, n in enumerate((1, 8, 64, 512, 4096)):
            x = np.tile(self.t.s, (n, 1))
            x[:, 0] = 2.**j
            self.X.append(x)
            v = np.zeros((n, 32))
            v[:, 0] = np.linspace(-1.e-10, 1.e-10, n)
            self.V.append(v)
        production = patch.object(audit.local, "_production",
            return_value=dict(production=0., production_scaled=0., order_carry=0.))
        self.production = production.start()
        self.addCleanup(production.stop)

    def test_signed_vectors_and_binding_projection(self):
        residual = audit.rows(self.t, self.X, self.V)
        self.assertEqual(residual.shape, (4681, 2, 32))
        self.assertEqual(len(set(audit.ROWS)), 32)
        self.assertEqual(len(set(audit.LEAF)), 32)
        self.assertEqual(audit.ROWS[18], "plan_H")
        self.assertEqual(audit.LEAF[16], "target_plan_H")
        self.assertEqual([len(c.args[1]) for c in self.production.call_args_list], [1, 8, 64, 512])
        for j in range(2):
            np.testing.assert_array_equal(residual[:, j, 5], np.vstack(self.V)[:, 0])
        np.testing.assert_array_equal(residual[:, :, [8, 19]], 0.)

    def test_invalid_layers_and_successor(self):
        with self.assertRaisesRegex(ValueError, "layout"):
            audit.rows(self.t, self.X, self.V[:-1])
        self.X[2][11, 17] += .01
        with self.assertRaisesRegex(ValueError, "successors"):
            audit.rows(self.t, self.X, self.V)
        self.V[4][-1, -1] = np.nan
        with self.assertRaisesRegex(ValueError, "finite"):
            audit.rows(self.t, self.X, self.V)

    def test_corruption_rejected_even_when_summary_passes(self):
        for damage, name in (("peak", "layer norms"), ("H", "Discounted plan"),
                             ("debt", "Projected"), ("leaf", "leaf labor")):
            with self.subTest(damage=damage), self.assertRaisesRegex(ValueError, name):
                self.t.damage = damage
                audit.rows(self.t, self.X, self.V)

    def test_separate_production_test(self):
        self.production.return_value["production_scaled"] = 1.e-6
        with self.assertRaisesRegex(ValueError, "#736"):
            audit.rows(self.t, self.X, self.V)

    def test_conditional_weights_are_not_constant(self):
        z = self.t.allocation(self.X[0], self.V[0])
        f = self.t.allocation(self.X[1], self.V[1])
        f["consumption"][0, 1] = 2.
        f["q"][0] += 3.
        f["raw_rho"][0, 1] = 4.
        f["shadow"][1, 2] = 3.
        H, ore, shadow, bonds, _ = audit._moments(self.t.m, z, {k: a[None] for k, a in f.items()})
        np.testing.assert_array_equal(H, [-3./16])
        np.testing.assert_array_equal(ore, [[0., -.25]])
        np.testing.assert_array_equal(shadow, [[0., 0., 3./8, 0., 0.]])
        np.testing.assert_array_equal(bonds, [[0., 1./16, .5, 0.]])
