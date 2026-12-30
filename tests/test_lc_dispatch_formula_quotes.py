"""#942 synthetic prices, no private observations or policy files."""
import unittest

from scripts.lc_evidence import dispatch_formula_quotes as f


class Quotes(unittest.TestCase):
    def test_mean_order_and_scale(self):
        self.assertEqual(f.ratio([(2,5),(8,10)]),1.5)
        self.assertEqual(f.ratio([(20,50),(80,100)]),1.5)
        for rows in [[],[(0,2)],[(1,float('nan'))],[(1,2,3)]]:
            with self.assertRaises(ValueError):
                f.ratio(rows)

    def test_clock_and_extra_dates(self):
        days = ['2000-01-%02d'%i for i in range(3,13)]
        pairs = {d:(1,2) for d in days}
        pairs[days[-1]] = (1,3)
        pairs['2000-01-02'] = (1,4)
        a = f.clocks(pairs,days,days[-1])
        self.assertEqual(a['monthly'],2.1)
        self.assertEqual(a['d10'],3)
        self.assertNotEqual(a['all_rows'],a['monthly'])
        for dates,t in [(days,days[-2]),(days[::-1],days[-1]),(days[:-1],days[-1]),
                        (days+[days[-1]],days[-1])]:
            with self.assertRaises(ValueError):
                f.clocks(pairs,dates,t)
        del pairs[days[1]]
        with self.assertRaises(ValueError):
            f.clocks(pairs,days,days[-1])

    def test_common_support_is_not_equivalence(self):
        src = {'2000-01-01':(3,1,2,3,4),'2000-01-02':(4,2,3,4,5),
               '2000-01-03':(5,3,None,5,6),'2000-01-04':(6,4,4,4,4)}
        other = {'2000-01-01':(1,4),'2000-01-02':(4,5),'2000-01-03':(3,6)}
        self.assertEqual(f.same_days(src,other,'2000-01','2000-01'),
                         dict(n_smm=3,overlap=2,lfp=1,lc=2,both=1))

    def test_material_labels_not_storage_or_cell(self):
        head = '单位2000-01-152000-01-08涨跌幅电池级碳酸锂（99.5%）元/吨11,23410,678'
        text = head+'磷酸铁锂(动力型)元/吨22,22221,111'
        self.assertEqual(f.reported('F044',text)[0],('2000-01-15',22222,11234))
        for bad in [text.replace('动力型','储能型'),text.replace('元/吨','元/Wh'),text+text]:
            with self.assertRaises(ValueError):
                f.reported('F044',bad)


if __name__=='__main__':
    unittest.main()
