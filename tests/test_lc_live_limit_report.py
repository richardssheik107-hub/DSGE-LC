import unittest
from scripts.lc_evidence import live_limit_report as score


class Limits(unittest.TestCase):
    def test_every_scale(self):
        x = score.validate(score.read(score.OUT))
        self.assertEqual(sum(row['active'] for row in x['cases']),38)
        for row in x['cases']:
            for k in ('statistics','impulse','histories','distance_change'):
                self.assertLess(row[k],1e-8)
            self.assertEqual(set(row['medians']),{'17','22','26'})

    def test_position_and_real_response(self):
        x = score.read(score.OUT)
        near,strip = [next(a for a in x['cases'] if a['case']==[16,f,'median']) for f in ['near','strip']]
        self.assertGreater(near['prior'],9.)
        self.assertLess(near['scale'],.44)
        self.assertGreater(strip['scale'],8.)
        self.assertGreater(abs(near['effect']-strip['effect']),1.e-5)
        self.assertAlmostEqual(near['gap'],strip['gap'],places=9)
        self.assertEqual(near['face'],[-1,0,0])

    def test_do_not_omit_failures(self):
        x = score.read(score.OUT)
        x['cases'].pop()
        with self.assertRaises((RuntimeError,ValueError,AssertionError)):
            score.validate(x)
