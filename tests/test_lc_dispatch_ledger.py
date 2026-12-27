"""Synthetic custody flows and disclosed survey balances only."""
from copy import deepcopy
import unittest

import numpy as np

from scripts.lc_evidence import dispatch_ledger as ledger


def fixture(layer=1):
    n = 8**(layer-1)
    def blocks(q, free, reserve, nxt):
        return dict(q=q, inv=free, earmarked=.75*reserve, client=.25*reserve,
                    physical=free+reserve, due_next=nxt)
    scale = np.arange(1., n+1.)
    parent = blocks(2.*scale, .8*scale, .2*scale, .4*scale)
    copies = np.repeat(scale, 8)
    child = blocks(2.2*copies, .6*copies, .25*copies, .5*copies)
    child.update(due=.4*copies, ds=1.85*copies, physical_delivery=2.25*copies)
    x = np.zeros((n*8, 27))
    x[:, 4] = 2.*copies
    x[:, 18] = .8*copies
    x[:, 19] = .4*copies
    return parent, child, x, .9, .45, .25


class DispatchLedgerTest(unittest.TestCase):
    def test_prior_denominator_and_replenishment(self):
        for j in (1, 2):
            row = ledger.balance(*fixture(j))
            self.assertEqual(row['change'].shape, (8**j,))
            for k, v in dict(release=.09, reserve_loss=.01, free_loss=.04, new_reserve=.125,
                             fresh=.11, free_change=-.1, reserve_change=.025, change=-.075,
                             exit=1.175, output=1.1, delivery=1.125).items():
                np.testing.assert_allclose(row[k], v, rtol=0., atol=1.e-13)

    def test_signed_shares_and_implicit_exit(self):
        row = ledger.balance(*fixture())
        z = ledger.observe([row]*8, dict(steel=0., stock=np.log(1.1), cover=1.1), .25)
        self.assertTrue(z['observed_up'])
        self.assertEqual(z['checks']['unresolved'], 1)
        self.assertAlmostEqual(z['survey']['change'], .1)
        self.assertAlmostEqual(z['survey']['implied_exit'], .9)
        agg = ledger.aggregate([z])
        self.assertAlmostEqual(agg['net_draw_share']['free'], 4./3)
        self.assertAlmostEqual(agg['net_draw_share']['protected'], -1./3)
        self.assertAlmostEqual(agg['model_less_survey']['change'], -.175)
        self.assertEqual(agg['down']['reserve_change'], 0)
        self.assertEqual(agg['gross_reserve_replenishment_above_release'], 1)

    def test_shares_use_ratio_of_means_even_with_stock_build(self):
        row = ledger.balance(*fixture())
        z = ledger.observe([row]*8, dict(steel=0., stock=0., cover=1.1), .25)
        other = deepcopy(z)
        m = other['model']
        for k in ('free1', 'closing', 'change', 'free_change', 'output'):
            m[k] += .1
        self.assertIsNone(ledger.aggregate([other])['net_draw_share'])
        self.assertAlmostEqual(ledger.aggregate([other, z])['net_draw_share']['free'], 2.)
        self.assertEqual(ledger.aggregate([]), dict(n=0))

    def test_pairwise_drift_cannot_cancel(self):
        args = fixture()
        args[1]['physical_delivery'][:2] += [.02, -.02]
        with self.assertRaisesRegex(ValueError, 'Delivery split'):
            ledger.balance(*args)
        args = fixture(2)
        args[2][:, 4] = np.roll(args[2][:, 4], 8)
        with self.assertRaisesRegex(ValueError, 'Previous output'):
            ledger.balance(*args)

    def test_wrong_due_and_client_split(self):
        args = fixture()
        args[0]['due_next'][0] += .05
        with self.assertRaisesRegex(ValueError, 'Scheduled commitment'):
            ledger.balance(*args)
        args = fixture()
        args[1]['client'][0] -= .01
        args[1]['earmarked'][0] += .01
        with self.assertRaisesRegex(ValueError, 'Current client'):
            ledger.balance(*args)

    def test_missing_support_never_averaged(self):
        row = ledger.balance(*fixture())
        with self.assertRaisesRegex(ValueError, 'Complete support'):
            ledger.observe([row]*7, dict(steel=0., stock=0., cover=1.), .25)
        with self.assertRaisesRegex(ValueError, 'Complete support'):
            ledger.observe([row]*7+[ledger.balance(*fixture(2))], dict(steel=0., stock=0., cover=1.), .25)
