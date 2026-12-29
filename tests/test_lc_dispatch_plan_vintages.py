"""#750 synthetic examples. No commercial articles or private values."""
import unittest

from scripts.lc_evidence import dispatch_plan_vintages as p


class PlanVintageTests(unittest.TestCase):
    def test_printed_units(self):
        self.assertEqual(p.amount('4万吨'), (40000,5000))
        self.assertEqual(p.amount('4.00万吨'), (40000,50))
        self.assertEqual(p.amount('4.10w吨'), (41000,50))
        with self.assertRaises(ValueError):
            p.amount('4400吨')

    def test_touching_boxes(self):
        self.assertEqual(p.difference((120,10),(100,10)), 0)
        self.assertEqual(p.difference((100,10),(121,10)), -1)
        self.assertEqual(p.difference((121,10),(100,10)), 1)

    def test_same_paragraph_stops_before_plan(self):
        q,h = p.split_report(['2024年8月产量。甲。2024年9月排产。乙。'],'2024-08',[0,0])
        self.assertTrue(q.endswith('甲。') and h.endswith('乙。') and '乙' not in q)
        with self.assertRaises(ValueError):
            p.split_report(['2024年8月产量。甲。'],'2024-08',[0,0])

    def test_short_narratives_and_matching(self):
        self.assertIsNone(p.overlap('甲'*19,'甲'*20))
        self.assertEqual(p.overlap('甲 '*20,'甲。'*20),dict(exact=True,long20=True,long40=False))
        self.assertEqual(p.overlap('甲'*40,'甲'*40+'乙'),dict(exact=False,long20=True,long40=True))
        self.assertFalse(p.overlap('甲'*20,'乙'*20)['long20'])

    def test_expansion_remains_separate(self):
        a = dict(time='a',url='u',actual=(80,1),next_plan=(100,1),next_text='')
        b = dict(time='b',actual=(120,1),old=(70,1),actual_text='')
        o = dict(plan_time='a',plan_url='u',prior='80',plan='100',plan_half='1')
        row = p.pair(a,b,o)
        self.assertEqual((row['gap'],row['old_gap'],row['change'],row['old_change']),(1,-1,1,-1))
        with self.assertRaises(ValueError):
            p.pair(a,b,dict(o,plan_url='v'))

    def test_portable_contract(self):
        data = p.read(p.PUBLIC)
        p.verify(data)
        with self.assertRaises(ValueError):
            p.verify(dict(data,source='changed'))
        data['examples']['2025-05']['gap']=-1
        with self.assertRaises(ValueError):
            p.verify(data)
        data = p.read(p.PUBLIC)
        data['groups']['archive']['raw']=1
        with self.assertRaises(ValueError):
            p.verify(data)


if __name__ == '__main__':
    unittest.main()
