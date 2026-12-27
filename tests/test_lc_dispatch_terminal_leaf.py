"""#638 small synthetic accounts and terminal debt-face controls."""
from types import MethodType
import unittest

from scripts.lc_evidence import (dispatch_leaf, dispatch_model, dispatch_terminal_leaf as check,
                                 live_worker, live_worker_verify)
from tests.test_lc_dispatch_leaf import tree


def install(t):
    t.prior_residual = t.residual
    t.residual = MethodType(live_worker.terminal, t)


def bind(t, x, v):
    z = t.allocation(x, v)
    cash = z['bond_price']*(z['next_bonds'][:, 0]-t.m.p.debt_floors[0])
    x[:, 11] -= cash
    # Lower F's target without changing its actual consumption.
    t.policy[10, 11] = .05*t.m.scale[11]/cash[0]
    return t.allocation(x, v)


class TerminalLeaf(unittest.TestCase):
    def test_interior_retains_dispatch_rows_and_dispatch_bill(self):
        t, x, v = tree(3)
        v[:, 0] = [-.015, .008, .019]
        v[:, 19:22] = [[-.001, .002, -.003], [.001, 0., 0.], [.003, .002, .001]]
        v[0, 27], v[2, 31] = .0004, .0002
        x[:, 5] *= [.9, 1.03, 1.08]
        with dispatch_model.installed(t, 'both'):
            z = t.allocation(x, v)
            old = dispatch_leaf.leaf(t, x, v, z)
            install(t)
            result = check.leaf(t, x, v, z)
            self.assertEqual(set(result), set(old) | set(check.WORKER_KEYS))
            for k in old:
                self.assertAlmostEqual(result[k], old[k], places=12, msg=k)
            self.assertLess(max(result[k] for k in check.WORKER_KEYS), 1.e-12)
            self.assertLess(result['leaf_match'], 1.e-12)
            self.assertGreater(result['leaf_activity'], 1.e-5)
            altered = dict(z, dispatch_bill=z['dispatch_bill']+.01)
            self.assertGreater(check.leaf(t, x, v, altered)['leaf_resources'], .009)

    def test_exact_binding_at_identity_matches_worker_reference(self):
        t, x, v = tree()
        install(t)
        with dispatch_model.installed(t, 'identity'):
            z = bind(t, x, v)
            self.assertAlmostEqual(z['next_bonds'][0, 0], t.m.p.debt_floors[0])
            result = check.leaf(t, x, v, z)
            reference = live_worker_verify.leaf(t, x, v, z)
            self.assertLess(max(result.values()), 1.e-12)
            for k in reference:
                self.assertAlmostEqual(result[k], reference[k], places=12, msg=k)

    def test_binding_dispatch_uses_f_absorption_and_rejects_old_equality(self):
        t, x, v = tree()
        install(t)
        with dispatch_model.installed(t, 'both'):
            z = bind(t, x, v)
            actual = check.leaf(t, x, v, z)
            self.assertLess(max(actual[k] for k in check.WORKER_KEYS), 1.e-12)
            self.assertLess(actual['leaf_match'], 1.e-12)
            self.assertGreater(dispatch_leaf.leaf(t, x, v, z)['leaf_fixed'], .049)
            t.residual = t.prior_residual
            wrong = check.leaf(t, x, v, z)
            self.assertGreater(wrong['worker_row'], .049)
            self.assertGreater(wrong['leaf_match'], .049)

    def test_sign_complementarity_and_budget_are_independent(self):
        t, x, v = tree(2)
        install(t)
        with dispatch_model.installed(t, 'both'):
            v[:, 10] = [-.02, .03]
            z = t.allocation(x, v)
            actual = check.leaf(t, x, v, z)
            self.assertGreater(actual['worker_leaf_error'], .029)
            self.assertGreater(actual['worker_absorption'], 0.)
            self.assertLess(actual['worker_row'], 1.e-12)
            self.assertLess(actual['worker_budget'], 1.e-12)
            bonds = z['next_bonds'].copy()
            bonds[0, 0] += .01
            changed = check.leaf(t, x, v, dict(z, next_bonds=bonds))
            self.assertAlmostEqual(changed['worker_cash'], .01)
            self.assertAlmostEqual(changed['worker_budget'], .01*z['bond_price'][0])

    def test_worker_overspending_and_static_or_scaled_row_damage(self):
        t, x, v = tree()
        install(t)
        with dispatch_model.installed(t, 'both'):
            bind(t, x, v)
            x[:, 11] -= .005
            z = t.allocation(x, v)
            e = check.leaf(t, x, v, z)
            self.assertGreater(e['worker_leaf_error'], .004)
            self.assertGreater(e['worker_absorption'], .004)
            self.assertLess(e['worker_row'], 1.e-12)
            self.assertLess(e['worker_budget'], 1.e-12)
            original = t.residual
            def corrupt(a, b, scaled=True):
                output = original(a, b, scaled=scaled)
                output[:, 10 if scaled else 2] += .02 if scaled else .03
                return output
            t.residual = corrupt
            wrong = check.leaf(t, x, v, z)
            self.assertAlmostEqual(wrong['worker_row'], .02)
            self.assertAlmostEqual(wrong['leaf_match'], .03)

    def test_reject_swapped_owner_order(self):
        t, x, v = tree()
        install(t)
        with dispatch_model.installed(t, 'both'):
            t.fixed[[6, 7]] = t.fixed[[7, 6]]
            with self.assertRaises(ValueError):
                check.leaf(t, x, v, t.allocation(x, v))
