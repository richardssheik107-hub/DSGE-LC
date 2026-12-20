"""Plant vs client aggregation tests. No issuer quantities are required for the fixtures."""
import copy
import unittest

from scripts.lc_evidence import tolling as t


class Tolling(unittest.TestCase):
    def test_same_plant_and_combined_changes_can_disagree(self):
        out = t.bridge(20,29,30,10)
        self.assertGreater(out['own_change'],0)
        self.assertAlmostEqual(out['combined_change'],-11/50)
        self.assertAlmostEqual(out['break_even_weight'],9/20)
        self.assertAlmostEqual(out['own_add']+out['toll_add'],out['combined_change'])

    def test_moving_toll_completions_earlier(self):
        out = t.bridge(11,17,13,4,half=.02)
        self.assertAlmostEqual(out['upper_change_t'],-3+6*.02)
        for z in (13,14,16,17):
            self.assertLessEqual(17+(17-z)-11-z,out['upper_change_t'])
        with self.assertRaisesRegex(ValueError,'Declining'):
            t.bridge(11,17,4,13)

    def test_unresolved_balance_rejected(self):
        with self.assertRaises(ValueError):
            t.summarize([dict(produced=7,toll=8,accepted=13)],[13,15,1],{})

    def test_single_table_row(self):
        rule = '数量'+t.NUM+'万吨'
        self.assertEqual(t.numbers('数量11.00万元数量12.00万吨','数量'+t.NUM+'万元数量'+t.NUM+'万吨'),[11,12])
        with self.assertRaisesRegex(ValueError,'Unique'):
            t.numbers('数量11.00万吨数量12.00万吨',rule)

    def test_public_reconciliation(self):
        rec = t.read(t.OUT)
        c = t.validate(rec)
        self.assertGreater(c['own_share_end'],c['own_share_start'])
        self.assertTrue(0<c['break_even_weight']<1)
        self.assertGreater(c['net_change'],0)
        self.assertLess(c['combined_change'],0)
        invalid = copy.deepcopy(rec)
        invalid['comparison']['toll_add'] = 0.
        with self.assertRaises(ValueError):
            t.validate(invalid)


if __name__=='__main__':
    unittest.main()
