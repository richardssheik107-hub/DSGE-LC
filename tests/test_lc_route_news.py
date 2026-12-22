import copy
import unittest

import numpy as np

from scripts.lc_evidence import route_news as n


class RouteNewsTest(unittest.TestCase):
    def test_clock_exception_and_rollover(self):
        jan = n.clocks(dict(month='2025-01',issue='2025-01-26 17:50'))
        self.assertEqual(jan['planned'],jan['first_full'])
        self.assertEqual(jan['second_full'],'2025-03')
        dec = n.clocks(dict(month='2023-12',issue='2024-01-10 16:30'))
        self.assertEqual([dec[k] for k in n.CLOCKS],
                         ['2023-12','2024-01','2024-01','2024-02','2024-03'])
        with self.assertRaises(ValueError):
            n.clocks(dict(month='2024-04',issue='2024-03-15 09:00'))

    def test_quarter_weight_and_no_matching(self):
        strong = np.array([True,True,False,True,False])
        y = np.array([3.,7.,1.,8.,6.])
        dates = ['2023-01','2024-02','2025-03','2023-04','2024-05']
        groups,result = n.matched(y,strong,dates,n.season)
        self.assertEqual(groups,[dict(bin=1,counts=[2,1]),dict(bin=2,counts=[1,1])])
        self.assertAlmostEqual(result,3.)
        support,missing = n.matched(y,strong,dates,lambda t:t[5:7])
        self.assertIsNone(missing)
        self.assertEqual(support,[])
        self.assertIsNone(n.gap(y,np.ones(len(y),bool)))

    def test_exclude_entire_calendar_set(self):
        values = dict.fromkeys(['2023-02','2024-02','2025-02','2023-06'])
        b = n.calendar_control(values,['2024-02','2025-02','2023-06'])
        self.assertEqual(b,{'2024-02':['2023-02'],'2025-02':['2023-02'],'2023-06':[]})
        with self.assertRaises(ValueError):
            n.calendar_control(values,['2024-02','2024-02'])

    def test_leave_one_with_fixed_intervals(self):
        links = []
        series = np.array([[3.,1.],[5.,1.],[2.,1.],[0.,1.]])
        summary = n.contrasts(series,np.array([True,True,False,False]),[np.arange(4)],
                              ['x','y'],'quotes',links)
        self.assertEqual(summary['all']['x'],[3.,3.,1])
        self.assertEqual(summary['leave']['x'],[2.,4.,4])
        self.assertEqual(summary['leave']['y'],[0.,0.,0])
        self.assertEqual([r['drop'] for r in links],[-1,0,1,2,3])

    def test_release_overlap_and_spring(self):
        v = n.validate(n.read(n.OUT))
        timing = v['estimates']['published']['controls']['support']
        self.assertEqual(timing['wide']['exact'],[dict(bin=4,counts=[1,1])])
        self.assertEqual(v['estimates']['first_full']['controls']['support']['core']
                         ['excluding_holiday'],[6,0])
        self.assertEqual(v['estimates']['published']['controls']['other_raw']['n'],12)
        self.assertEqual(v['estimates']['first_full']['controls']['excluding_q1']['n'],12)
        bad = copy.deepcopy(v)
        bad['estimates']['published']['controls']['support']['wide']['exact'] = []
        with self.assertRaises(ValueError):
            n.validate(bad)

    def test_public_envelopes(self):
        v = n.validate(n.read(n.OUT))
        a = v['estimates']['first_full']
        self.assertEqual(a['leave']['day_ore'][-1],142)
        self.assertEqual(a['controls']['other_raw']['day_ore'][-1],16)
        self.assertEqual(a['controls']['other_adjusted']['day_ore'][-1],0)
        self.assertLess(v['two_months']['day_ore'][1],0.)
        self.assertEqual(v['estimates']['second_full']['leave']['day_three'][-1],0)
        self.assertAlmostEqual(v['estimates']['planned']['core'][-1],10.79,places=2)
        bad = copy.deepcopy(v)
        bad['estimates']['first_full']['leave']['day_ore'][2] = 160
        with self.assertRaises(ValueError):
            n.validate(bad)
