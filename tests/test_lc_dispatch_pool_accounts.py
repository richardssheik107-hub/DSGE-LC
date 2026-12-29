"""#803 synthetic accounts. No tree solve or private inputs."""
import unittest

import numpy as np
from numpy.testing import assert_allclose

from scripts.lc_evidence import dispatch_pool_accounts as ledger, dispatch_pool_model as model
from tests.test_lc_dispatch_accounts import synthetic


def system(alpha, n=3):
    core, x, v, _ = synthetic(n, r=.09375)
    m, p = core.m, core.m.p
    core.clock, core.ix, core.lam, core.s = m, 1, 1., x[0].copy()
    core.prob = np.full(8, .125)
    m.flex_k, m.title_excluded = m.u, 0.
    t = model.Pool(core, alpha)
    # Set a synthetic CES weight and close the redundant budget via
    # worker consumption. No other first-order condition is imposed.
    v[:, 7] = 0.
    z = t.allocation(x, v)
    basic, battery = (z[k]**(1.-p.epsilon) for k in ('p0', 'pb'))
    om = (1.-basic)/(battery-basic)
    x[:, 0] = np.log(om*(1.-p.omega_bar)/((1.-om)*p.omega_bar))
    z = t.allocation(x, v)
    v[:, 7] = np.log1p(z['bond_price']*z['raw_bond_sum']/z['consumption'][:, 0])
    return t, x, v


def children(t, x, v, z):
    y = x.copy()
    y[:, 5], y[:, 19], y[:, 18] = z['c'], z['due_next'], z['inv']
    y = np.repeat(y, 8, axis=0)
    u = np.repeat(v, 8, axis=0)
    u[:, 17] += np.linspace(-.0004, .0007, len(u))
    f = t.allocation(y, u)
    f['consumption'][:, 1] *= np.linspace(.89, 1.12, len(u))
    f['consumption'][:, 2] *= np.linspace(1.16, .84, len(u))
    return f


class PoolLedger(unittest.TestCase):
    def test_budgets_and_zero_nesting(self):
        for alpha in (0., .4, 1.):
            t, x, v = system(alpha)
            z, errors, low, pay, margin, signed = ledger.controls(t, x, v)
            self.assertLess(max(errors.values()), 2.e-12)
            self.assertGreater(low['dispatch_strict'], 0.)
            self.assertGreater(ledger.update_strict(t, x, z, low)['strict'], 0.)
            self.assertEqual((pay.shape, margin.shape, signed.shape), ((3, 3), (3,), (3,)))
            rows = ledger.detail(t, x, z)['errors']
            old = ledger.old.detail(t.core, x, z)['errors']
            for key in old:
                if alpha == 0. or key not in ledger.REPLACED:
                    assert_allclose(old[key], rows[key], atol=2.e-14)
            if alpha == 1.:
                assert_allclose(z['pool_marginal_l'], z['flex_price'])
                self.assertGreater(np.max(abs(old['flex'])), 1.e-7)

    def test_tampering(self):
        t, x, v = system(.57)
        z = t.allocation(x, v)
        for k in ('pool_marginal_f', 'pool_marginal_l', 'pool_use', 'gate_out', 'picked',
                  'held', 'dispatch_bill', 'yb', 'pb', 'nw', 'queue_shadow', 'charge'):
            bad = dict(z, **{k:z[k].copy()})
            bad[k][-1] += .001
            acc = ledger.detail(t, x, bad)['acc']
            self.assertLess(acc[:-1].max(), 2.e-12)
            self.assertGreater(acc[-1], 1.e-6, k)
        for i, owner in enumerate('WIDF'):
            bad = dict(z, next_bonds=z['next_bonds'].copy())
            bad['next_bonds'][-1, i] += .01
            rows = ledger.detail(t, x, bad)['errors']
            assert_allclose(rows['E33.budget_'+owner][-1], .01*z['bond_price'][-1])
        bad = dict(z, output=z['output']-.01)
        assert_allclose(ledger.detail(t, x, bad)['errors']['E38.final_resources_redundant_audit'], -.01)

    def test_order_rows_twins_and_untrusted_fields(self):
        for alpha in (0., .31, 1.):
            t, x, v = system(alpha)
            z = t.allocation(x, v)
            f = children(t, x, v, z)
            rows = ledger.dynamic(t, x, z, f)
            full = {k:np.repeat(a, 2, axis=0) for k, a in f.items()}
            expected = t.order_rows(x, z, full, scaled=False)
            for key, target in zip(('E05', 'E20'), expected):
                assert_allclose(rows[key], target, atol=1.e-13)
            full = {k:a.reshape(len(x), 16, *a.shape[1:]) for k, a in full.items()}
            for k in ('pool_marginal_l', 'picked', 'point_price', 'U'):
                full[k] += .4
            check = ledger.dynamic(t, x, dict(z, advance_price=z['advance_price']+.3), full)
            for k in rows:
                assert_allclose(rows[k], check[k], atol=1.e-13)
            full['consumption'][:, ::2, 2] *= 1.04
            changed = ledger.dynamic(t, x, z, full)
            self.assertGreater(np.max(abs(changed['E20']-rows['E20'])), 1.e-6)
            assert_allclose(changed['E18'], rows['E18'], atol=1.e-13)

    def test_stock_cost_derivative_and_projection(self):
        t, x, v = system(1.)
        z = t.allocation(x, v)
        f = children(t, x, v, z)
        m, p = t.m, t.m.p
        a, k = m.loss, m.factor*m.c0.spot/m.c0.q
        I = z['inv']
        weights = p.beta*(np.repeat(z['consumption'][:, 1], 8)/f['consumption'][:, 1])**p.gamma[1]

        def objective(i):
            def rush(row, before, after):
                free_q = row['q']-m.e*row['due_next']/a
                short = m.share*(free_q-after)-(1.-m.share)*a*before
                return .5*m.u*np.maximum(short, 0.)**2
            here = ((z['spot']+p.storage_linear)*i+.5*p.storage_quadratic*i**2
                    +.5*k*(i-x[:, 18])**2 + rush(z, x[:, 18], i))
            prev = np.repeat(i, 8)
            later = (.5*k*(f['inv']-prev)**2-a*f['spot']*prev+rush(f, prev, f['inv']))
            return here+(later*weights).reshape(len(x), 8).mean(1)

        step = 1.e-6
        numerical = (objective(I+step)-objective(I-step))/(2.*step)
        g = ledger.dynamic(t, x, z, f)['E18']
        assert_allclose(g, numerical, atol=2.e-9, rtol=0.)
        errors = ledger.dynamic_errors(t, x, z, f)
        self.assertAlmostEqual(errors['E18_product'], max(abs(I*g)))
        self.assertAlmostEqual(errors['E18_scaled'], max(abs(np.minimum(I/m.qref, g/m.pref))))
        empty = dict(z, inv=np.zeros_like(I), spot=z['spot']+10.)
        self.assertTrue(np.all(ledger.dynamic(t, x, empty, f)['E18'] > 0.))
        self.assertEqual(ledger.dynamic_errors(t, x, empty, f)['E18_raw'], 0.)


if __name__ == '__main__':
    unittest.main()
