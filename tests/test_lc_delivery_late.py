import unittest
from scripts.lc_evidence import delivery_late as late


class PhysicalExtension(unittest.TestCase):
    def test_revision_not_in_first_solve(self):
        dates = late.old.a.tail.DATES
        info,news = {},{}
        for i,d in enumerate(dates):
            m = str(i)
            info[m] = dict(where='tail',dates=[d],first='root',amount=0.75)
            news[d] = dict(month=m,first='root',cover=.75,ratio=1.01,revision=1.07)
        earlier = late.calendar(info,news)
        self.assertNotIn('revision',earlier['0'])
        news[dates[0]]['revision'] = 1.21
        self.assertEqual(earlier,late.calendar(info,news))
        news[dates[0]]['actual'] = .02
        with self.assertRaises(ValueError):
            late.calendar(info,news)
        del news[dates[0]]
        with self.assertRaises(ValueError):
            late.calendar(info,news)
