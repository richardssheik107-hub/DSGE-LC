"""Portable #772 derivative controls. No private fixtures or equilibrium solve."""
from types import SimpleNamespace
import unittest

import numpy as np

from scripts.lc_evidence import dispatch_buffer_linear as audit


class BufferLinearTests(unittest.TestCase):
    def test_columns_and_noncontingent_propagation(self):
        def function(rows):
            opening, order, reserve = rows.T
            use = .99*opening+order-.35*reserve
            repeated = np.repeat((.35*reserve)[:, None], 8, axis=1)
            fee = .007*reserve+.5*.1*(.35*reserve)**2
            return np.column_stack((use, fee, np.exp(use), repeated)), (order.real > .2)[:, None]

        jac, report = audit.jacobian(function, np.array([.2, .3, .4]))
        self.assertEqual((report['columns'], report['outputs']), (3, 11))
        np.testing.assert_allclose(jac[:, 0], [.99, 1., -.35])
        np.testing.assert_allclose(jac[:, 1], [0., 0., .007+.1*.35**2*.4])
        np.testing.assert_allclose(jac[:, 2], jac[:, 0]*np.exp(.99*.2+.3-.35*.4))
        np.testing.assert_allclose(jac[:, 3:], np.repeat([[0.], [0.], [.35]], 8, axis=1))

    def test_no_crossing_a_receiving_face(self):
        def function(rows):
            return rows, rows.real > .25
        with self.assertRaisesRegex(ValueError, 'kink'):
            audit.jacobian(function, np.array([.25]))

    def test_discarded_imaginary_part_fails(self):
        def function(rows):
            return rows.real**2, rows.real > 0.
        with self.assertRaisesRegex(ValueError, 'local check'):
            audit.jacobian(function, np.array([1.]))

    def test_nonfinite_column_and_wrong_deviation(self):
        for bad in (np.nan, np.inf, 1.1e-8):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                audit.peak(0., bad)
        with self.assertRaisesRegex(ValueError, 'trigger'):
            audit.audit(None, None, None, np.zeros(585))

    def test_buyer_row_both_faces_and_both_supports(self):
        # The pricing kernel and a positive corner stock cannot be replaced
        # by a bond quote, an average use price, or the sign of raw g alone.
        p = SimpleNamespace(beta=.97, gamma=(1., 1., 2., 1.),
                            storage_linear=.02, storage_quadratic=.1)
        b = object.__new__(audit.model.Buffer)
        b.m = SimpleNamespace(p=p, qref=.4, pref=.7, prob=np.ones(16)/16)
        b.prob = np.ones(8)/8
        b.core = SimpleNamespace(equations=lambda x, z, future, scale: np.zeros((len(x), 32)))
        price = np.linspace(.87, 1.13, 8)
        after = np.linspace(.95, 1.12, 8)
        mean = np.mean(.97*price/after**2)
        for count in (8, 16):
            f = dict(flex_price=np.repeat(price, count//8), consumption=np.ones((count, 4)))
            f['consumption'][:, 2] = np.repeat(after, count//8)
            def function(rows):
                N = len(rows)
                future = {key: np.concatenate([v]*N) for key, v in f.items()}
                z = dict(flex_price=rows[:, 0], buyer_stock=rows[:, 1], consumption=np.ones((N, 4)))
                raw = b.equations(np.zeros((N, 28)), z, future, False)[:, 32]
                scaled = b.equations(np.zeros((N, 28)), z, future, True)[:, 32]
                g = b.raw_gap(z, future)
                face = rows[:, 1].real/.4 < g.real/.7
                return np.column_stack((g, raw, scaled)), face[:, None]
            for point, expected in (
                ([1.2, 0.], [[1., 0., 0.], [.1, 1., 1./.4]]),
                ([.99*mean-.02-.1*.08, .08], [[1., 1., 1./.7], [.1, .1, .1/.7]]),
            ):
                jac, _ = audit.jacobian(function, np.array(point))
                np.testing.assert_allclose(jac, expected, rtol=0., atol=1.e-12)
                out, _ = function(np.array([point]))
                self.assertAlmostEqual(out[0, 0], point[0]+.02+.1*point[1]-.99*mean)

    def test_early_balance_includes_each_bill_once(self):
        p = SimpleNamespace(inventory_survival=.99, storage_linear=.02, storage_quadratic=.10,
                            adjustment_c=.5, labor_share=.3, alpha_s=.25, alpha_c=.15, beta=.97)
        m = SimpleNamespace(p=p, late=.25, e=.25, pickup_r=.09375, flex_k=.2, loss=.99,
                            c0=SimpleNamespace(flexible=.3))
        x = np.zeros((1, 28))
        x[0, [5, 11, 13, 15, 16, 19, 27]] = [.3, .4, .8, .05, .8, .2, .1]
        use = .99*.1+.4-.12
        price = 1.+.2*.1
        revenue = use*price/.25
        fee = .02*.12+.05*.12**2
        bill = .4+.75*.2*1.1+.25*(.75*.5+.25*.3)/.99*1.15
        bill += .02*.09375*.3+.1*.1**2+.25*(.5-.3)**2+fee
        debt = (.8+.05*(1.-.8)+.7*revenue-bill-.55)/.96
        worker = (.4+.9-.85)/.96
        z = {k: np.array([y]) for k, y in dict(ds=.4, buyer_stock=.12, w=1., bond_price=.96,
             c=.5, spot=1., point_price=1.1, advance_price=1.15, flex_price=price, picked=.2,
             nd=.3*revenue, nw=.9, buyer_use=use, buyer_open=.1, buyer_fee=fee, pb=1., yb=revenue,
             gate_out=.6, shadow_due=0., queue_shadow=.97*.99*.09375/.25*.15*revenue/.2).items()}
        z.update(consumption=np.array([[.85, .3, .55, .2]]),
                 next_bonds=np.array([[worker, 0., debt, -worker-debt]]))
        self.assertLess(audit._ledger(SimpleNamespace(m=m), x, z), 1.e-12)
        z['next_bonds'][0, 2] -= fee/.96
        z['next_bonds'][0, 3] += fee/.96
        with self.assertRaisesRegex(ValueError, 'local check'):
            audit._ledger(SimpleNamespace(m=m), x, z)


if __name__ == '__main__':
    unittest.main()
