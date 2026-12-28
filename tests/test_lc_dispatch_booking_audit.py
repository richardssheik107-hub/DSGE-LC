"""Synthetic #703 signed audits. The uncorrected controls are deliberately off solution."""
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from scripts.lc_evidence import dispatch_booking_audit as audit
from tests.test_lc_dispatch_booking_identity import cleared
from tests.test_lc_dispatch_defer_problem import factory


class BookingAudit(TestCase):
    def test_incremental_charge_and_borrowing_capacity(self):
        t, x, z, v, h = cleared([-.001, .001])
        original = t.allocation
        with patch.object(t, 'allocation', return_value=z):
            _, errors, low, *_ = audit.accounts.controls(t, x, v)
        self.assertIs(t.allocation, original)
        self.assertGreater(errors['ledger'], 1.e-8)
        self.assertGreater(errors['credit_cash'], 1.e-8)
        audit._delivery(t, x, z, v, h, errors, low)
        for name in ('budget', 'resources', 'ledger', 'credit_cash', 'booking_identity', 'booking_link'):
            self.assertLess(errors[name], 1.e-12, name)
        self.assertAlmostEqual(low['consumption_cap'],
                               min(audit.accounts.capacity(t.m, x, z)-z['booking_cost']))
        self.assertLess(max(audit._prices(t.m, z, x[:, 5]).values()), 1.e-12)
        bad = dict(z, dispatch_bill=z['dispatch_bill']+z['booking_cost'])
        audit._delivery(t, x, bad, v, h, errors, low)
        self.assertGreater(errors['booking_identity'], 1.e-8)
        self.assertGreater(errors['ledger'], 1.e-8)

    def test_buyer_sdf_full_and_compact_foc_and_fixed_reference(self):
        t = SimpleNamespace(prob=np.full(8, .125))
        t.m = SimpleNamespace(u=3., pref=.4, prob=np.full(16, 1./16), c0=SimpleNamespace(flexible=1.),
                              p=SimpleNamespace(beta=.97, gamma=[1., 2., 3., 4.]))
        z = dict(consumption=np.ones((2, 4)))
        ds = np.linspace(.8, 1.3, 16).reshape(2, 8)
        future = np.ones((32, 4))
        future[:, 2] = np.repeat(ds.ravel(), 2)
        f = dict(ds=future[:, 2].copy(), consumption=future)
        h = np.average(ds, axis=1, weights=ds**-3)
        self.assertLess(max(audit._order(t, z, f, h).values()), 1.e-12)
        f['ds'][0] += .04
        self.assertGreater(audit._order(t, z, f, h)['booking_twins'], 1.e-5)
        fixed = audit._order(t, z, f, h, True)
        self.assertAlmostEqual(fixed['booking_raw'], 3.*max(abs(h-1.)))
        self.assertAlmostEqual(fixed['booking_scaled'], fixed['booking_raw']/.4)
        self.assertEqual(max(audit._order(t, z, f, np.ones(2), True).values()), 0.)

    def test_two_sign_replay_both_dates_and_tampered_booking(self):
        t = factory()
        t.ix = 1
        m = t.m
        m.now, m.later, m.end = 1., 0., 0.
        m.primitive = np.asarray(m.p.shock_scales)
        m.successors = lambda x, z: audit.timed.transition(t, x, z)
        t.move = lambda x, z: m.successors(x, z)[:, 1::2]
        def opening(tree, cover, sign):
            x = tree.center.copy()
            x[:4] = tree.m.eps[sign]*m.primitive
            x[18] = cover*m.c0.q-m.e*m.c0.commitment/m.loss
            return x
        def root(tree, cover, sign, ratio, delta):
            x = opening(tree, cover, sign)
            x[17] = ratio*m.c0.q
            return x
        with (audit.model.installed(t, 'both'), patch.object(audit.old, 'root', root),
              patch.object(audit.signed, '_opening', opening)):
            for j in (1, 2):
                key = dict(cover=.8, sign=5, ratio=1., delta=[0., 0.], layer=j)
                t.s = audit.model.opening(m, root(t, key['cover'], 5, 1., key['delta']))
                initial = t.s
                v = [np.zeros((8**i, 32+int(i == j-1))) for i in range(5)]
                v[j-1][:, 32] = m.c0.flexible/m.qref
                x = audit._rebuild(t, v, j)
                result = audit.verify(t, x, v, key, j, fixed=j == 2)
                self.assertIs(t.s, initial)
                self.assertFalse(result['passed'])
                self.assertEqual(result['edges'], 18720)
                self.assertEqual([r['sign'] for r in result['signs']], [5, 4])
                self.assertEqual(result['maxima']['booking_link'], 0.)
                self.assertLess(result['maxima']['booking_twins'], 1.e-12)
                self.assertIn('leaf_raw', result['maxima'])
                self.assertGreater(result['minima']['booking_price'], 0.)
                x[j][-1, 27] += .01
                with self.assertRaises((ValueError, AssertionError)):
                    audit.verify(t, x, v, key, j)
                self.assertIs(t.s, initial)
                self.assertNotIn('_dispatch_booking_active', vars(t))
