"""No licensed observations required for these unit and publication checks."""
import math
import unittest
from copy import deepcopy

from scripts.lc_evidence import outlook_levels as exp
from scripts.lc_evidence.record import read


class LevelComparisonTests(unittest.TestCase):
    def test_units_and_adjacent_month(self):
        self.assertEqual(exp.quantity('预计1月产量为12,345吨，较12月'),(12345.,.5,'吨'))
        self.assertEqual(exp.quantity('产量约1.02万吨，'),(10200.,50.,'万吨'))
        with self.assertRaises(ValueError):
            exp.quantity('预计约为120，')
        self.assertEqual(exp.quantity('预计约为120，',True),(120.,.5,None))

    def test_tonnes_do_not_force_a_compatible_base(self):
        self.assertFalse(exp.overlaps((100,.5),(120,.5),10.,.5))
        self.assertTrue(exp.overlaps((109,.5),(120,.5),10.,.5))
        self.assertFalse(exp.overlaps((100,.5),exp.quantity('产量120万吨，'),20.,.5))

    def test_no_quantity_error_despite_growth_miss(self):
        r = exp.changes(100,(120,.5),(120,.5),(10.,.5),(20.,.5))
        self.assertEqual(r['quantity_gap'],0.)
        self.assertAlmostEqual(r['base_gap'],math.log(1.1/1.2))
        self.assertTrue(r['base_gap_hi']<0)
        self.assertTrue(r['quantity_gap_lo']<0<r['quantity_gap_hi'])

    def test_unequal_groups_and_mean_shift(self):
        pool = [dict(month=str(i),gap=float(i*i),published=float(i),real=float(i+1)) for i in range(5)]
        panel = [dict(**r,quantity_gap=r['gap']+.2,base_gap=-.2) for r in pool[:2]]
        v = exp.coverage(pool,panel,'real')
        self.assertAlmostEqual(v['pooled'],4.)
        self.assertAlmostEqual(v['inside']+v['outside']+v['between'],v['pooled'])
        self.assertAlmostEqual(v['inside'],v['quantity'])
        self.assertGreater(v['between'],0.)

    def test_aggregate_checks(self):
        v = exp.validate(read(exp.OUT))
        self.assertEqual(v['studies']['clear']['real']['n'],19)
        broken = deepcopy(v)
        broken['coverage']['split']['clear']['post']['inside'] += .01
        with self.assertRaises(ValueError):
            exp.validate(broken)


if __name__=='__main__':
    unittest.main()
