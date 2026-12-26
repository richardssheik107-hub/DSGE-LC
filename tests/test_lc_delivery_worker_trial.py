import unittest
from scripts.lc_evidence import delivery_worker_trial as t


class Trial(unittest.TestCase):
    def test_corrected_requires_guard_against_the_start(self):
        initial = dict(limit=1.,squares=2.)
        rejected = dict(limit=1.,squares=3.)
        improved = dict(limit=.6,squares=1.5)
        yes = t.flags(initial,rejected,improved,.5,.1,.2,True)
        no = t.flags(initial,rejected,improved,.5,.1,1.01,True)
        for z in (yes,no):
            t.validate(z,1)
            self.assertEqual(z['lower_merit_than_predictor'],1)
            self.assertEqual(z['numerical'],0)
        self.assertEqual(yes['rescue'],1)
        self.assertEqual(no['rescue'],0)
        with self.assertRaises(ValueError):
            t.validate(dict(no,rescue=1),1)

    def test_lost_predictor(self):
        old = dict(limit=1.,squares=2.)
        improved = dict(limit=.5,squares=1.)
        result = t.flags(old,improved,old,.5,.1,.2,True)
        self.assertEqual(result['lost'],1)
        self.assertEqual(result['rescue'],0)
        t.validate(result,1)
        with self.assertRaises(ValueError):
            t.validate(dict(result,arithmetic=1),1)

    def test_no_rerun_inside_repository(self):
        with self.assertRaises(ValueError):
            t.segment(t.ROOT,'i1_free',True)
