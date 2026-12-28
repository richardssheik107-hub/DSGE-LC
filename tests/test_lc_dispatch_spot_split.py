"""Synthetic exact log accounts, including the two dated stock flows."""
from unittest import TestCase

import numpy as np

from scripts.lc_evidence import dispatch_spot_split as spot


def fixture():
    def period(s, prev, ds, picked, quote, wage, price_error):
        s, prev, ds, picked = (np.array(v, dtype=float) for v in (s, prev, ds, picked))
        quote, wage, price_error = (np.array(v, dtype=float) for v in (quote, wage, price_error))
        q = ds + picked + s.sum(axis=0) - .99 * prev
        return dict(spot=quote, q=q, previous_stock=prev, previous_q=q.copy(),
                    gate=ds + picked, ds=ds, picked=picked, plant_stock=s.sum(axis=0),
                    inv=s[0], client=s[1], earmarked=s[2], held=s[3],
                    batch_new=.6 * q, unassigned=.4 * q,
                    terms=dict(wage=wage, remaining=quote - wage - price_error))

    before = period([[8., 9., 13.], [3., 2., 1.], [7., 6., 9.], [2., 1., 3.]],
                    [19., 20., 24.], [3., 4., 5.], [6., 4., 6.],
                    [100., 90., 1.], [30., 30., .5], [2.e-9, 0., 0.])
    after = period([[9., 10., 14.], [2., 4., 1.], [7., 4., 7.], [3., 1., 4.]],
                   before['plant_stock'], [4., 3., 5.], [5., 3., 5.],
                   [105., 90., np.nextafter(1., 2.)], [31., 29., .5], [-3.e-9, 0., 0.])
    after['previous_q'] = before['q'].copy()
    return before, after


class SpotSplitTests(TestCase):
    def test_price_log_mean_preserves_signed_offsets_and_reports_numerical_residual(self):
        b, a = fixture()
        out = spot.split(b, a)
        self.assertEqual(tuple(out), ('price', 'quantity'))
        p = out['price']
        np.testing.assert_allclose(sum(p.values()), np.log1p((a['spot'] - b['spot']) / b['spot']),
                                   atol=1.e-15, rtol=0.)
        self.assertAlmostEqual(p['wage'][1], -1. / 90.)
        self.assertAlmostEqual(p['remaining'][1], 1. / 90.)
        first_scale = 5. / np.log(1.05)
        self.assertAlmostEqual(p['price_row_residual'][0] * first_scale, -5.e-9, delta=1.e-13)
        self.assertGreater(sum(p.values())[2], 0.)

    def test_inventory_components_include_previous_net_accumulation_and_storage_loss(self):
        b, a = fixture()
        q = spot.split(b, a)['quantity']
        growth = np.log1p((a['q'] - b['q']) / b['q'])
        np.testing.assert_allclose(sum(q.values()), growth, atol=1.e-15, rtol=0.)
        scale = (a['q'] - b['q']) / growth
        for key, change in (
                ('flex', [1., -1., 0.]), ('picked', [-1., -1., -1.]),
                ('free', [1., 1., 1.]), ('client', [-1., 2., 0.]),
                ('earmarked', [0., -2., -2.]), ('held', [1., 0., 1.]),
                ('prior_stock_change', [-1., 2., -2.]), ('storage_loss_change', [.01, -.02, .02])):
            np.testing.assert_allclose(q[key] * scale, change, atol=1.e-14, rtol=0.)

    def test_manufacturing_account_is_parallel_to_gate_account(self):
        b, a = fixture()
        out = spot.production_split(b, a)
        self.assertEqual(tuple(out), ('batch', 'unassigned'))
        np.testing.assert_allclose(sum(out.values()), sum(spot.split(b, a)['quantity'].values()))
        a['batch_new'][0] += .1
        with self.assertRaisesRegex(ValueError, 'Current manufacturing'):
            spot.production_split(b, a)

    def test_rejects_wrong_title_opening_and_unexplained_price(self):
        b, a = fixture()
        b['previous_stock'] = b['previous_stock'] + [.01, -.01, 0.]
        with self.assertRaisesRegex(ValueError, 'physical stock do not balance'):
            spot.split(b, a)
        b, a = fixture()
        for row in (b, a):
            row['terms']['remaining'] -= .01
        with self.assertRaisesRegex(ValueError, 'original tolerance'):
            spot.split(b, a)
