"""Small independent checks, without saved policies or survey observations."""
import unittest

import numpy as np

from scripts.lc_evidence import contingent as c, contingent_audit as ca

fa = ca.fa


def fixture():
    for spec in fa.fj.CASES.values():
        if spec['storage']:
            m = fa.fj.model(spec)
            yield m, m.center[None].copy(), m.positive_anchor[None].copy(), np.zeros((1, 3))


class ContingentAudit(unittest.TestCase):
    def test_original_and_shared_inactive(self):
        for m, x, y, h in fixture():
            z = m.recover(x, y, h)
            orig = fa.detail(m, x, z)
            for rule in (z, c.recover(m, x, y, h, np.zeros(3), 0.)):
                t = ca.detail(m, x, rule)
                self.assertLess(t['peak'][0], 1.e-13)
                self.assertGreater(t['floor'][0], 0.)
                for k in ('net_mc', 'entry', 'rent', 'prepaid', 'gain', 'U'):
                    np.testing.assert_allclose(t[k], orig[k], atol=2.e-14, rtol=0.)
            # A nonpositive rush gap alone is not a physical violation.
            x[:, 18] += .06
            y[:, 17] += .06
            z = m.recover(x, y, h)
            self.assertLess(fa.detail(m, x, z)['floor'][0], 0.)
            t = ca.detail(m, x, z)
            self.assertLess(t['rush_gap'][0], 0.)
            self.assertGreater(t['floor'][0], 0.)
            self.assertEqual(t['U'][0], 0.)

    def test_two_regimes_and_unused_priority_window(self):
        for m, x, y, h in fixture():
            x, y, h = [np.repeat(k, 4, axis=0) for k in (x, y, h)]
            loss = [[0., 0., 0.], [.15, 0., 0.], [.2, .2, .2], [.2, .2, .2]]
            z = c.recover(m, x, y, h, loss, [0., .02, .06, 1.])
            t = ca.detail(m, x, z)
            self.assertLess(t['error'].max(), 1.e-13)
            self.assertGreater(t['floor'].min(), 0.)
            self.assertGreater(t['peak'].max(), 1.e-5)  # unchanged controls are not a solution
            np.testing.assert_array_equal((t['temporary'] > 0.).sum(1), [0, 1, 3, 3])
            self.assertTrue(np.all(t['U'][:2] > 0.))
            np.testing.assert_array_equal(t['U'][2:], 0.)
            self.assertAlmostEqual(t['window_used'][1], .02)
            self.assertAlmostEqual(t['window_used'][2], t['window_used'][3])
            self.assertLess(t['window_used'][2], .06)
            for k in ('U', 'point_price', 'advance_price', 'extra', 'next_bonds'):
                np.testing.assert_array_equal(z[k][2], z[k][3])
            for k in ('I', 'D'):
                self.assertLess(abs(t['errors']['E33.budget_'+k]).max(), 1.e-13)
            np.testing.assert_allclose(t['errors']['E33.budget_F'],
                                       -t['errors']['E38.final_resources_redundant_audit'], atol=1.e-13)
            np.testing.assert_allclose(m.successors(x, z)[:, 0, 20:23], y[:, 19:22])

    def test_envelopes_at_fixed_ore_shadow(self):
        for m, x, y, h in fixture():
            x[:, 1] = .004
            y[:, 22:24] = np.exp([.001, -.002])
            loss = [.18, .07, .02]

            def amount(x, y):
                z = c.recover(m, x, y, h, loss, .01)
                # The augmented cost uses the shadow of own ore consumption.
                # Neither that multiplier nor diverted arrivals are paid twice.
                return (z['line_expense']+(z['m']-m.p.m_bar)*z['q']-z['raw_cost']
                        +(z['raw_rho']*m.feed0*z['raw_use']).sum(1))[0]

            z = c.recover(m, x, y, h, loss, .01)
            t = ca.detail(m, x, z)
            self.assertLess(t['error'][0], 1.e-13)
            self.assertEqual(np.count_nonzero(t['temporary']), 1)
            step = 2.e-7
            def derivative(i):
                dy = np.zeros_like(y)
                dy[0, i] = step
                return (amount(x, y+dy)-amount(x, y-dy))/(2*step)
            mu = t['net_mc'][0]-m.p.m_bar+m.theta*m.xi*(z['toll']-m.theta*z['q'])[0]
            self.assertAlmostEqual(derivative(0), mu, 8)
            dt = m.tau*m.e*(1-m.late)/m.p.inventory_survival
            self.assertAlmostEqual(derivative(2), dt*z['seg_fee'][0], 8)
            for j in range(3):
                self.assertAlmostEqual(derivative(19+j), m.shares[j]*t['entry'][0, j], 8)
            dx = np.zeros_like(x)
            dx[0, 6] = step
            self.assertAlmostEqual((amount(x+dx, y)-amount(x-dx, y))/(2*step), -t['rent'][0], 8)

    def test_independent_successor_audit_and_tampering(self):
        for m, x, y, h in fixture():
            x[:, :4] += m.eps[6]*m.p.shock_scales
            z = c.recover(m, x, y, h, [.17, .01, .05], .05)
            nxt = m.successors(x, z)
            yy, hh = [np.repeat(k, 16, axis=0) for k in (y, h)]
            f = m.recover(nxt[0], yy, hh)
            f['settlement_error'] = np.zeros(16)  # explicit controls, no implicit settlement
            r = ca.audit(m, x, z, nxt, f)[0]['raw']
            self.assertLess(r['reduced_crosscheck'], 1.e-13)
            self.assertLess(r['six_cells_next'], 1.e-13)
            self.assertGreater(abs(r['E09.production_foc']), 1.e-4)
            f['entry_sc'][3] += .001
            self.assertGreater(ca.audit(m, x, z, nxt, f)[0]['raw']['six_cells_next'], .0009)
            for k in ('temporary', 'wedge', 'point_price', 'advance_price', 'standby_cost',
                      'activation', 'delta_MC', 'dispatch_rent', 'raw_raise', 'rush_gap', 'extra'):
                bad = dict(z)
                bad[k] = z[k]+.001
                self.assertGreater(ca.detail(m, x, bad)['error'][0], .0009, k)
            bad = dict(z)
            bad.pop('wedge')
            with self.assertRaises(ValueError):
                ca.detail(m, x, bad)

    def test_installed_capacity_is_hard(self):
        for m, x, y, h in fixture():
            z = c.recover(m, x, y, h, [.8, .8, .8], 0.)
            detail = ca.detail(m, x, z)
            self.assertLess(detail['idle'].max(), 0.)
            self.assertLess(detail['floor'][0], 0.)


if __name__ == '__main__':
    unittest.main()
