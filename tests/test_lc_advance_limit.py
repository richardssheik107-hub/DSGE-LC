import copy
import unittest

from scripts.lc_evidence import advance_limit as stock


class AdvanceLimitTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report = stock.validate(stock.read(stock.OUT))

    def test_levels_and_corner(self):
        data = self.report
        summary = data['comparison']
        self.assertEqual(summary['positive_free'], 28)
        self.assertEqual(summary['e_at_grid_max'], 1.)
        self.assertEqual(len(data['grid']), 41)
        self.assertAlmostEqual(summary['grid_max'], .39236974935749624)
        self.assertLess(data['bracket'][0], .68073)
        self.assertGreater(data['bracket'][1], .68073)
        self.assertTrue(all(a['implied_e_at_endpoint'] > 1. and a['shortfall'] > 0.
                            for a in summary['surveys'].values()))

    def test_new_anchor(self):
        for idx in (0, 27, 28, 40):
            result = stock.anchor(idx/40)
            stock.check_point(result)
            recorded = self.report['grid'][idx]
            self.assertEqual(result['branch'], recorded['branch'])
            for key in ('order', 'q', 'total', 'customer', 'reserved', 'free', 'gap'):
                self.assertAlmostEqual(result[key], recorded[key], places=11)

    def test_custody_and_dual(self):
        row = self.report['grid'][-1]
        # Preserve total inventory while changing ownership, or reverse the dual sign.
        for changed in (dict(row, customer=row['customer']+.001, reserved=row['reserved']-.001),
                        dict(row, gap=-row['gap']), dict(row, physical=.001)):
            with self.assertRaises(ValueError):
                stock.check_point(changed)

    def test_reject_changed_target(self):
        altered = copy.deepcopy(self.report)
        altered['comparison']['surveys']['monthly']['observed'] += .001
        with self.assertRaises(ValueError):
            stock.validate(altered)

    def test_reject_ambiguous_switch(self):
        repeated = self.report['grid'] + [self.report['grid'][0]]
        with self.assertRaises(ValueError):
            stock.transition(repeated)
