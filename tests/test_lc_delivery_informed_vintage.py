"""Synthetic #544 vintage and repeated-opening tests."""
import unittest

from scripts.lc_evidence import delivery_informed_vintage as v


def synthetic():
    calendar,market,issues = {},{},{}
    move = v.survey.month_offset
    for d in v.months('2024-07',v.DATES[-1]):
        prev,nxt = move(d,-1),move(d,1)
        issues[d] = dict(target=d,forecast=d+'-01',release=nxt+'-01',plan_source=d,
                         report_source=nxt,prior='100',planned='130',reported='100',
                         actual_half='1',prior_half='1')
    for d in v.DATES:
        layer = int(d==v.DELAYED)
        m = move(d,-2-layer)
        f = move(m,1)
        market[m] = dict(month=m,mysteel='40',stock_url='stock'+m,published=f+'-05')
        calendar[d] = dict(month=m,root=f,date=d,opening=.4,layer=layer,volume_release=f+'-01',
                           published=f+'-05',plan_source=f,source='stock'+m,deadline=d+'-01')
    return calendar,market,issues,{},{},{}


class VintageTests(unittest.TestCase):
    def test_ordinary_and_delayed_share_the_first_issue(self):
        groups = v.assemble(*synthetic())
        shared = groups['2025-12']
        self.assertEqual((shared['first'],shared['dates']),('2026-01',['2026-02','2026-03']))
        self.assertEqual(shared['layers'],{'2026-02':0,'2026-03':1})
        self.assertEqual((shared['ratio'],shared['cover']),(1.3,.4))
        summary = v.summary(groups)
        self.assertEqual((summary['openings'],summary['scores']),(21,22))
        self.assertEqual(summary['safe_unavailable'],22)
        self.assertEqual(summary['cross_window_issues'],19)

    def test_no_use_of_outcome_or_score_plan_and_one_denominator(self):
        calendar,market,issues,*other = synthetic()
        m = '2025-12'
        # Score dates can be first decisions for other trees. Only the chosen
        # earlier opening must be invariant to their subsequently announced values.
        old = v.assemble(calendar,market,issues,*other)[m]
        issues['2026-02']['planned'] = '888'
        issues['2026-03']['planned'] = '777'
        self.assertEqual(v.assemble(calendar,market,issues,*other)[m],old)
        score = dict(target='2026-03',forecast='2026-03-01',plan_source='2026-03')
        issue = dict(issues['2026-01'],prior='200')
        args = (dict(calendar['2026-03'],opening=.2),issue,market[m],
                dict(issues[m],reported='200'),score,None,None,{})
        self.assertEqual(v.one(*args)['ratio'],.65)
        self.assertEqual(v.one(*args)['cover'],.2)

    def test_score_clock_and_previous_source_integrity(self):
        calendar,market,issues,*other = synthetic()
        issues['2026-02']['forecast'] = calendar['2026-02']['deadline'] = '2026-01-05'
        with self.assertRaises(ValueError):
            v.assemble(calendar,market,issues,*other)
        parts = synthetic()
        parts[2]['2025-12']['report_source'] = 'later revision'
        with self.assertRaises(ValueError):
            v.assemble(*parts)
        parts = synthetic()
        parts[0]['2026-03']['layer'] = 0
        with self.assertRaises(ValueError):
            v.assemble(*parts)

    def test_conservative_clock_and_alternate_version_do_not_overwrite(self):
        args = synthetic()
        calendar,market,issues,production,stock,clocks = args
        m,f = '2025-12','2026-01'
        for data,stamp,src in ((production,f+'-01',f),(stock,f+'-05','stock'+m)):
            data[m] = {'统计月':m,'发布时点':stamp,'来源':src}
            clocks[src] = dict(period=m,shown=stamp,safe_day='2026-02-01',
                               screened='1',plan_month=f)
        production[m].update({'下月':f,'调研产量吨':'100','下月计划吨':'130'})
        stock[m]['数量吨'] = '40'
        paired = v.assemble(*args)[m]
        self.assertEqual(paired['safe_before'],{'2026-02':False,'2026-03':True})
        production[m]['下月计划吨'] = '150'
        revised = v.assemble(*args)[m]
        self.assertEqual(revised['overlap']['production'],'different')
        self.assertEqual(revised['ratio'],1.3)
        self.assertIsNone(revised['safe_day'])


if __name__=='__main__':
    unittest.main()
