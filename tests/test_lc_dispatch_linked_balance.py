from unittest import TestCase

import numpy as np

from scripts.lc_evidence import dispatch_linked_balance as balance


def paths(q=((10., 10.), (10., 10.)), orders=((3., 3.), (3., 3.)), prior_q=(9., 11.),
          back=(4., 5.), old=(5., 6.), plan=((9., 9.), (9., 9.)), held=False):
    q, orders, back, old, plan = (np.array(a) for a in (q, orders, back, old, plan))
    recent = np.column_stack((back, orders[:, 0]))
    previous = np.column_stack((old, back))
    # The previous cohorts are split into normal arrivals and returned held
    # material, using a physical warehouse account independent of compare.
    due = .75*recent+.25*previous
    withheld = .09375*recent
    returned = .99*.09375*previous
    picked = due-withheld+returned
    flex = np.array([[2., 4.], [3., 2.]])
    gate = flex+picked
    first_free = np.array([6., 7.])
    prior_stock = first_free+.25*due[:, 0]/.99+.09375*old
    prior, stock = np.empty_like(q), np.empty_like(q)
    for i in (0, 1):
        prior[:, i] = prior_stock
        stock[:, i] = .99*prior_stock+q[:, i]-gate[:, i]
        prior_stock = stock[:, i]
    free = stock-.25/.99*(.75*orders+.25*recent)-withheld
    row = dict(q=q, prev_q=np.column_stack((prior_q, q[:, 0])), orders=orders, plan=plan,
               physical=stock, prev_physical=prior, free=free,
               prev_free=np.column_stack((first_free, free[:, 0])), gate=gate, flex=flex, picked=picked)
    if held:
        row['held'] = withheld
    return row


class LinkedBalanceTests(TestCase):
    def test_two_date_paired_amounts_use_one_original_denominator(self):
        d = paths(prior_q=(2., 4.))
        b = paths()
        a = paths(q=((12., 8.), (7., 11.)), plan=((11., 8.), (7., 10.)))
        result = balance.compare(a, b, d)
        self.assertEqual(set(result), {'q', 'orders', 'plan', 'execution', 'picked', 'flex', 'gate',
                                       'change', 'recent', 'older'})
        self.assertEqual(result['q'], dict(mean0=.125, mean1=-.375, abs0=.875, abs1=.625,
                                          abs_sum=.25, reverse=1.))
        self.assertEqual(result['execution'], dict(mean0=-.125, mean1=-.25, abs0=.125, abs1=.25,
                                                  abs_sum=.375, reverse=0.))
        self.assertAlmostEqual(result['change']['mean0'], .125)
        self.assertAlmostEqual(result['change']['mean1'], -.37625)

    def test_pickup_shipments_distinguish_new_and_older_orders(self):
        b = d = paths(prior_q=(2., 2.))
        a = paths(orders=((5., 3.), (5., 3.)), back=(5., 6.), old=(7., 8.), held=True)
        result = balance.compare(a, b, d)
        recent = result['recent']
        older = result['older']
        self.assertAlmostEqual(recent['mean0'], (.75-.09375)/2.)
        self.assertAlmostEqual(recent['mean1'], (.75-.09375))
        self.assertAlmostEqual(older['mean0'], .25+.99*.09375)
        self.assertAlmostEqual(older['mean1'], (.25+.99*.09375)/2.)
        for field in ('mean0', 'mean1'):
            self.assertAlmostEqual(result['picked'][field], recent[field]+older[field])

    def test_equal_and_below_reversal_threshold(self):
        b = d = paths(prior_q=(2., 2.))
        a = paths(q=((10.+1.e-10, 9.), (10.001, 9.)))
        result = balance.compare(a, b, d)
        self.assertEqual(result['q']['reverse'], .5)
        self.assertTrue(all(v == 0. for item in balance.compare(d, d, d).values() for v in item.values()))

    def test_checks_links_stock_and_pickup_separately(self):
        b = d = paths()
        a = paths()
        a['prev_q'][0, 1] += .01
        with self.assertRaisesRegex(ValueError, 'two-date q carry'):
            balance.compare(a, b, d)
        a = paths()
        a['gate'][0, 1] += .01
        a['flex'][0, 1] += .01
        with self.assertRaisesRegex(ValueError, 'stock-flow'):
            balance.compare(a, b, d)
        a = paths()
        a['picked'][0, 1] += .01
        a['flex'][0, 1] -= .01
        with self.assertRaisesRegex(ValueError, 'Pickup from'):
            balance.compare(a, b, d)
        a = paths(held=True)
        a['held'][0, 0] += .01
        with self.assertRaisesRegex(ValueError, 'Paid inventory carry'):
            balance.compare(a, b, d)

    def test_rejects_invalid_shape_and_common_scale(self):
        b = paths()
        a = dict(b, orders=b['orders'][:, :1])
        with self.assertRaisesRegex(ValueError, 'aligned two-date orders'):
            balance.compare(a, b, b)
        d = paths(prior_q=(0., 2.))
        with self.assertRaisesRegex(ValueError, 'common original denominator'):
            balance.compare(b, b, d)
