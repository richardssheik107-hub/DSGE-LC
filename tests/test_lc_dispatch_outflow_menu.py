"""Small synthetic panels for the independent #694 menu check."""
from itertools import product
from unittest import TestCase

import numpy as np

from scripts.lc_evidence.dispatch_contingent_rows import FIELDS
from scripts.lc_evidence.dispatch_outflow_menu import check


def panel(n, axis):
    signs = np.tile(np.array(list(product((-1., 1.), repeat=3)))[:, axis], n//8)
    plan = np.repeat(2.+np.arange(n//8), 8)
    menu = np.resize(np.repeat([-.25, 0., .125, .5], 8), n)*plan
    picked = .3*plan
    flex = .8+.01*np.arange(n)+.05*signs
    z = {k: np.ones(n) for k in FIELDS}
    z.update(plan=plan, menu=menu, selected=plan+signs*menu,
             picked=picked, flex=flex, gate=picked+flex,
             q=plan+flex, forecast=2.*plan-.3*signs)
    return z


class OutflowMenu(TestCase):
    def test_signed_groups_and_equal_parent_averages(self):
        for n, axis in product((64, 512), (0, 1)):
            z = panel(n, axis)
            uplift, magnitude = check(z, axis)
            self.assertAlmostEqual(magnitude, (.25+.125+.5)/4)
            self.assertAlmostEqual(uplift, -np.log((1-.25**2)*(1-.125**2)*(1-.5**2))/8)
            for k in ('q', 'forecast'):
                self.assertAlmostEqual(uplift, np.log(z[k]/z['selected']).mean()
                                       - np.log(z[k]/z['plan']).mean())
            with self.assertRaises(ValueError):
                check(z, 1-axis)

    def test_positive_innovation_can_select_lower_target(self):
        z = panel(64, 0)
        z['selected'][:8] = z['selected'][:8][::-1].copy()
        # The distribution and both Jensen averages still agree.
        with self.assertRaises(ValueError):
            check(z, 0)

    def test_parent_common_values_even_when_monthly_errors_cancel(self):
        for k in ('plan', 'menu', 'prev_physical', 'prev_q', 'prev_orders', 'picked'):
            z = panel(64, 1)
            z[k][[0, 8]] += [.1, -.1]
            z['gate'] = z['picked']+z['flex']
            with self.assertRaisesRegex(ValueError, 'Common parent'):
                check(z, 1)
        z = panel(64, 1)
        z['gate'][0] += .1
        with self.assertRaisesRegex(ValueError, 'gate accounting'):
            check(z, 1)

    def test_zero_tiny_and_nearly_degenerate_menus(self):
        z = panel(64, 0)
        z['plan'].fill(1.)
        signs = np.tile(np.repeat([-1., 1.], 4), 8)
        for m in (0., 1.e-12, -.9999999999999999):
            z['menu'].fill(m)
            z['selected'] = 1.+signs*m
            uplift, width = check(z, 0)
            self.assertEqual(width, abs(m))
            self.assertEqual(uplift > 0., m != 0.)
            self.assertAlmostEqual(uplift, -.5*np.log((1.-m)*(1.+m)))

    def test_invalid_fields_addresses_axes_and_log_levels(self):
        z = panel(64, 0)
        for axis in (True, -1, 2, .5):
            with self.assertRaises(ValueError):
                check(z, axis)
        for invalid in ({k: a[:56] for k, a in z.items()},
                        {k: a for k, a in z.items() if k != 'picked'},
                        dict(z, q=z['q'].reshape(8, 8)), dict(z, menu=z['plan'])):
            with self.assertRaises(ValueError):
                check(invalid, 0)
        for k, value in (('q', 0.), ('forecast', -1.), ('selected', 0.), ('gate', np.nan)):
            broken = panel(64, 0)
            broken[k][0] = value
            with self.assertRaises(ValueError):
                check(broken, 0)
