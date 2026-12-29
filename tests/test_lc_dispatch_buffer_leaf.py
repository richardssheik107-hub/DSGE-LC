"""Portable, synthetic checks of the independent #772 terminal audit."""
import unittest
from unittest.mock import patch

import numpy as np
from numpy.testing import assert_allclose

from scripts.lc_evidence import (dispatch_accounts, dispatch_buffer_accounts,
                                 dispatch_buffer_leaf, dispatch_buffer_model,
                                 dispatch_leaf, dispatch_model)
from tests.test_lc_dispatch_leaf import tree


def setup(n=1):
    core, x, v = tree(n)
    core.ix, core.mode, core.adjust, core.id = 1, 'near', 1., 607
    core.prob = np.full(8, .125)
    core.volume, core.unit = core.m.c0.q, core.m.c0.spot/core.m.c0.q
    return core, np.column_stack((x, np.zeros(n))), np.column_stack((v, np.zeros(n)))


class DispatchBufferLeafTest(unittest.TestCase):
    def test_zero_buyer_stock_preserves_the_original_leaf(self):
        core, x, v = setup(2)
        v[:, 0] = [-.007, .01]
        v[1, 29] = .0003
        with dispatch_model.installed(core, 'both'):
            m = dispatch_buffer_model.Buffer(core)
            legacy = dispatch_leaf.leaf(core, x[:, :27], v[:, :32],
                                        core.allocation(x[:, :27], v[:, :32]))
            errors = dispatch_buffer_leaf.leaf(m, x, v)
        self.assertTrue(set(legacy) <= set(errors))
        self.assertLess(max(abs(errors[name]-legacy[name]) for name in legacy), 1.e-11)
        self.assertLess(errors['leaf_match'], 1.e-11)
        for name in ('leaf_buyer_book', 'leaf_buyer_inputs', 'leaf_buyer_technology',
                     'leaf_buyer_terminal'):
            self.assertLess(errors[name], 1.e-11, name)

    def test_leaf_consumes_surviving_inherited_material_without_a_new_storage_bill(self):
        core, x, v = setup(3)
        x[:, 27] = [0., .01, .02]
        v[:, 0] = [-.01, 0., .012]
        with dispatch_model.installed(core, 'both'):
            m = dispatch_buffer_model.Buffer(core)
            z = m.allocation(x, v)
            old = core.allocation(x[:, :27], v[:, :32])
            errors = dispatch_buffer_leaf.leaf(m, x, v, z)
            for name in ('ds', 'picked', 'dispatch_bill', 'flex_price'):
                assert_allclose(z[name], old[name], atol=1.e-13, rtol=0.)
        assert_allclose(z['buyer_use'], z['ds']+.99*x[:, 27], atol=1.e-13, rtol=0.)
        assert_allclose(z['buyer_fee'], np.zeros(3), atol=0., rtol=0.)
        self.assertGreater(z['yb'][2], old['yb'][2])
        self.assertLess(errors['leaf_match'], 1.e-11)
        self.assertEqual(errors['leaf_buyer_terminal'], 0.)

    def test_nonzero_closing_reports_both_terminal_units_and_single_cost(self):
        core, x, v = setup(2)
        x[:, 27] = [.013, .019]
        v[:, 32] = [.016, .027]
        with dispatch_model.installed(core, 'both'):
            m = dispatch_buffer_model.Buffer(core)
            z = m.allocation(x, v)
            errors = dispatch_buffer_leaf.leaf(m, x, v, z)
            physical = core.m.qref*v[:, 32]
            p = core.m.p
            fee = p.storage_linear*physical+.5*p.storage_quadratic*physical**2
            old_cap = dispatch_accounts.capacity(core.m, x[:, :27], z)
            updated_cap = dispatch_buffer_accounts.capacity(core.m, x, z)
            original = dispatch_accounts.detail(core, x[:, :27], z)['errors']
            updated = dispatch_buffer_accounts.detail(m, x, z)['errors']
            assert_allclose(z['buyer_fee'], fee, atol=1.e-13, rtol=0.)
            assert_allclose(old_cap-updated_cap, fee, atol=1.e-13, rtol=0.)
            assert_allclose(updated['E33.budget_D']-original['E33.budget_D'], fee,
                            atol=1.e-13, rtol=0.)
            row = 'E38.final_resources_redundant_audit'
            assert_allclose(original[row]-updated[row], fee, atol=1.e-13, rtol=0.)
            assert_allclose(m.residual(x, v, scaled=False)[:, 32], physical,
                            atol=1.e-13, rtol=0.)
            assert_allclose(m.residual(x, v, scaled=True)[:, 32], v[:, 32],
                            atol=1.e-13, rtol=0.)
        self.assertLess(errors['leaf_match'], 1.e-11)
        self.assertEqual(errors['leaf_buyer_terminal'], max(physical.max(), v[:, 32].max()))

    def test_detects_wrong_buyer_account_or_scaled_terminal_row(self):
        core, x, v = setup()
        x[:, 27] = .015
        with dispatch_model.installed(core, 'both'):
            m = dispatch_buffer_model.Buffer(core)
            z = m.allocation(x, v)
            for key in ('buyer_open', 'buyer_stock', 'buyer_use', 'buyer_fee'):
                bad = dict(z, **{key: z[key]+.001})
                errors = dispatch_buffer_leaf.leaf(m, x, v, bad)
                self.assertGreater(errors['leaf_buyer_book'], .0009, key)
            self.assertLess(dispatch_buffer_leaf.leaf(m, x, v, z)['leaf_match'], 1.e-11)
            residual = m.residual

            def corrupted(state, choice, scaled=True):
                result = residual(state, choice, scaled=scaled)
                if scaled:
                    result[:, 32] += .003
                return result

            with patch.object(m, 'residual', side_effect=corrupted):
                errors = dispatch_buffer_leaf.leaf(m, x, v, z)
            self.assertAlmostEqual(errors['leaf_match'], .003)

    def test_borrowing_ceiling_uses_the_buffer_ledger(self):
        core, x, v = setup()
        x[:, 27], v[:, 32] = .01, .023
        with dispatch_model.installed(core, 'both'):
            m = dispatch_buffer_model.Buffer(core)
            z = m.allocation(x, v)
            capacity = dispatch_buffer_accounts.capacity(core.m, x, z)
            x[:, 13] += .85*core.m.positive_anchor[9]-capacity
            v[:, 9] = np.log(.85)
            errors = dispatch_buffer_leaf.leaf(m, x, v)
            for name in ('leaf_cap', 'leaf_complement', 'leaf_projection', 'leaf_row', 'leaf_match'):
                self.assertLess(errors[name], 1.e-11, name)
            v[:, 9] += .002
            invalid = dispatch_buffer_leaf.leaf(m, x, v)
            self.assertGreater(invalid['leaf_cap'], 1.e-6)
            self.assertGreater(invalid['leaf_complement'], 1.e-6)


if __name__ == '__main__':
    unittest.main()
