"""Synthetic terminal, feasibility and collateral-face checks for #659."""
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from scripts.lc_evidence import dispatch_defer_faces as faces


def fixture(depth=2, roots=2):
    p = SimpleNamespace(ramp_weights=np.array([.5, .5]), debt_floors=(-.5, -.5, -.5),
                        shock_scales=(0., 0., 0., .125), shock_persistence=(0., 0., 0., .5),
                        inventory_survival=.75, storage_linear=.1, collateral_bar=.25, m_bar=1.)
    m = SimpleNamespace(p=p, late=.25, e=.25, pickup_r=.09375, title_excluded=0., tau=.5,
                        usable=1., other=np.full(3, .25), ded=.25, mix=np.full(3, 1/3),
                        flex_k=.3, share=.5, u=.05, c0=SimpleNamespace(spot=1., flexible=2.))
    t = SimpleNamespace(m=m, closure='worker', mode='near', extra=False, volume=.1)
    X, V = [], []
    for j in range(depth + 1):
        n = roots * 8 ** j
        x, v = np.zeros((n, 27 + int(j == 1))), np.zeros((n, 32 + int(j == 0)))
        x[:, 3] = .5
        x[:, 5:7] = [4., 20.]
        x[:, 11:14] = -.125
        x[:, 14:16] = [.01, .02]
        x[:, 16] = 1.
        x[:, 18:20] = [1., 4.]
        v[:, 24:26] = [.01, .02]
        X.append(x)
        V.append(v)
    lower = X[0].copy()
    lower[:, 3] -= .375 + .125 * np.arange(roots)

    def allocate(x, v):
        def field(value):
            return np.broadcast_to(value, (len(x),)).copy()

        z = {name: field(value) for name, value in dict(c=4., ds=2., held=.375, picked=4.,
                gate_out=6., plant_stock=3., inv=1., client=2/3, earmarked=2/3, planned=9.,
                spot=1., forward=1., bond_price=1., flex_price=1., w=1., pb=1., yb=12., nd=1.,
                fee=1., q=9., toll=1.5, j=1., point_price=1., advance_price=1., output=10.,
                ac=0., defer=0., backlog=0.).items()}
        z['hurry'] = field(.5 * (9. - 4/3 - 1.) - .5 * .75)
        z['U'] = m.u * z['hurry']
        for route in faces.plant.ROUTES:
            z.update({'a_' + route: field(12.), 'q_' + route: field(3.), 'toll_' + route: field(.5)})
        z.update(collateral=p.collateral_bar * np.exp(x[:, 3]),
                 space=np.full((len(x), 6), .5), mult=np.zeros((len(x), 6)),
                 h=np.tile([.01, .02, -.03], (len(x), 1)),
                 next_bonds=np.tile([-.125, -.125, -.125, .375], (len(x), 1)),
                 consumption=np.ones((len(x), 4)),
                 raw_buy=np.ones((len(x), 2)), raw_use=np.ones((len(x), 2)), raw_end=np.zeros((len(x), 2)))
        return z

    return SimpleNamespace(inner=t, lower=lower, allocation=allocate), X, V


class DispatchDeferFacesTests(TestCase):
    def test_audits_every_terminal_face_and_propagates_low_innovations(self):
        problem, X, V = fixture()
        visits = []

        def leaf(t, x, v, z):
            self.assertIs(t, problem.inner)
            self.assertEqual(v.shape[1], 32)
            visits.append(x[:, 3].copy())
            return {'leaf_match': 2.e-12}

        snapshot = [a.copy() for a in X]
        with patch.object(faces.terminal, 'leaf', side_effect=leaf):
            maxima, minima, counts = faces.audit(problem, X, V)
        self.assertEqual(counts['roots'], 2)
        self.assertEqual(counts['nodes'], 2 * 2 + 4 * (16 + 128))
        self.assertEqual(counts['terminal_nodes'], 4 * 128)
        self.assertEqual(counts['collateral_twins'], 2 * (16 + 128))
        np.testing.assert_array_equal(visits[0], np.full(128, .5))
        np.testing.assert_array_equal(visits[1], np.full(128, .25))
        np.testing.assert_array_equal(visits[2], np.repeat([.28125, .25], 64))
        np.testing.assert_array_equal(visits[3], np.repeat([.03125, 0.], 64))
        self.assertEqual(maxima['leaf_match'], 2.e-12)
        self.assertEqual(maxima['pair'], 0.)
        self.assertEqual(maxima['inherited'], 0.)
        self.assertEqual(maxima['rush'], 0.)
        self.assertGreater(min(minima.values()), 0.)
        for before, after in zip(snapshot, X, strict=True):
            np.testing.assert_array_equal(before, after)

    def test_weak_floors_can_bind_and_invalid_plant_dual_is_a_violation(self):
        problem, X, V = fixture(roots=1)
        z = problem.allocation(X[0], V[0])
        z['inv'][0] = 0.
        z['next_bonds'][0, 2] = -.5
        z['next_bonds'][0, 3] = .75
        z['mult'][0, 1] = .2
        V[0][0, 27] = .2
        maxima, minima, counts = faces._faces(problem.inner, X[0], V[0], z, 0)
        self.assertEqual(maxima['inventory_floor'], 0.)
        self.assertEqual(maxima['debt_floor'], 0.)
        self.assertEqual(counts['inventory_zero'], 1)
        self.assertEqual(counts['downstream_binding'], 1)
        self.assertEqual(maxima['capacity_dual'], 0.)
        self.assertGreater(maxima['product_own_mica'], 0.)
        self.assertGreater(min(minima.values()), 0.)

    def test_inventory_debt_and_position_faces_are_independently_visible(self):
        problem, X, V = fixture(roots=1)
        z = problem.allocation(X[0], V[0])
        z['inv'][0] = -.1
        z['next_bonds'][0, 0] = -.6
        z['h'][0, 0] += .05
        maxima, minima, _ = faces._faces(problem.inner, X[0], V[0], z, 0)
        self.assertAlmostEqual(maxima['inventory_floor'], .1)
        self.assertAlmostEqual(minima['debt_W'], -.1)
        self.assertAlmostEqual(maxima['position_columns'], .05)

    def test_rejects_wrong_extension_width_or_reversed_lower_face(self):
        problem, X, V = fixture()
        with self.assertRaisesRegex(ValueError, 'Complete finite'):
            faces.audit(problem, X, [V[0][:, :-1], *V[1:]])
        problem.lower[0, 3] = X[0][0, 3] + .1
        with self.assertRaisesRegex(ValueError, 'Ordered root'):
            faces.audit(problem, X, V)
