"""#949. Release ordering, quote availability, and shared-actual printing bounds."""
from itertools import product
from math import log
from unittest import TestCase

from scripts.lc_evidence import dispatch_nest_release as m


class ReleaseChecks(TestCase):
    sessions = ['2025-01-' + day for day in ('02', '03', '06', '07', '08', '09')]

    def test_brackets_respect_session_close_and_weekend(self):
        expected = (self.sessions[:4], 'before_same_day_close')
        self.assertEqual(m.window(self.sessions, '2025-01-06 14:59'), expected)
        self.assertEqual(m.window(self.sessions, '2025-01-06 15:01'),
                         (self.sessions[1:5], 'after_day_close'))
        self.assertEqual(m.window(self.sessions, '2025-01-04 21:00'),
                         (self.sessions[:4], 'non_session'))

    def test_ambiguous_or_incomplete_windows_fail(self):
        for release in ('2025-01-06 15:00', '2025-01-02 19:00', '2025-01-09 14:00'):
            with self.subTest(release=release), self.assertRaises(ValueError):
                m.window(self.sessions, release)

    def test_bounds_keep_a_shared_actual_at_endpoints_and_breakpoints(self):
        for B,H,Q,b,h,q in ((100.,102.,110.,1.,2.,1.), (100.,110.,104.,3.,4.,10.),
                            (110.,103.,105.,4.,5.,5.)):
            values = []
            endpoints = (B-b,B+b,H-h,H+h)
            for x in [Q-q,Q+q] + [v for v in endpoints if Q-q<=v<=Q+q]:
                priors = [B-b,B+b] + [x]*(B-b<=x<=B+b)
                plans = [H-h,H+h] + [x]*(H-h<=x<=H+h)
                values.extend(100.*(abs(log(x/plan))-abs(log(x/prior)))
                              for prior,plan in product(priors,plans))
            center,lo,hi = m.absolute_error_difference(B,H,Q,b,h,q)
            self.assertAlmostEqual(center,100.*(abs(log(Q/H))-abs(log(Q/B))))
            self.assertAlmostEqual(lo,min(values))
            self.assertAlmostEqual(hi,max(values))

    def test_paired_marks_and_missing_spot(self):
        first = [dict(code=c,close=v,settle=v,active=True,in_range=True)
                 for c,v in (('LC2502',100.),('LC2503',200.))]
        second = [dict(x,close=x['close']*scale,settle=x['settle']*scale)
                  for x,scale in zip(first,(1.1,1.2),strict=True)]
        p = 100.*log(1.3)
        result = m.paired(first,second,'close',p)
        self.assertEqual(result['missing'],[])
        self.assertAlmostEqual(result['delta']['common'],50.*log(1.1*1.2))
        self.assertAlmostEqual(result['delta']['shape'],100.*log(1.2/1.1))
        self.assertAlmostEqual(result['delta']['minimax'],50.*log(1.3/1.1))
        self.assertAlmostEqual(result['delta']['spot_tracking'],100.*log(1.3/1.1))
        self.assertIsNone(m.paired(first,second,'close',None)['delta']['minimax'])

    def test_missing_marks_and_changed_codes(self):
        first = [dict(code=c,close=100.,settle=100.,active=True,in_range=True)
                 for c in ('LC2502','LC2503')]
        second = [dict(x) for x in first]
        second[0]['in_range'] = False
        self.assertEqual(m.paired(first,second,'settle',0.),dict(missing=[2],delta=None))
        self.assertEqual(m.paired(first,second,'close',0.)['missing'],[])
        first[1]['active'] = False
        self.assertEqual(m.paired(first,second,'close',0.),dict(missing=[1],delta=None))
        self.assertEqual(m.paired(first,second,'settle',0.),dict(missing=[1,2],delta=None))
        second[1]['code'] = 'LC2504'
        with self.assertRaises(ValueError):
            m.paired(first,second,'close',0.)

    def test_receipt(self):
        result = m.read(m.PUBLIC)
        m.verify(result)
        january = result['cases']['2026-01']['release']['realization']
        february = result['cases']['2026-02']['release']['plan']
        self.assertEqual(january['stamp'],february['stamp'])
        self.assertEqual(january['sessions'],february['sessions'])
        self.assertNotEqual(january['moves']['across']['close'],february['moves']['across']['close'])
