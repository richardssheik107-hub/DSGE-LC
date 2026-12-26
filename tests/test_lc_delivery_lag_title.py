import unittest
import numpy as np

from scripts.lc_evidence import delivery_lag_title as study


class TitleCheck(unittest.TestCase):
    def test_zero_account_and_threshold(self):
        self.assertTrue(study.possible(-study.EPS,study.EPS,0.))
        self.assertFalse(study.possible(-1.,study.EPS,1.))
        self.assertFalse(study.possible(-study.EPS,1.,-1.))
        with self.assertRaises(ValueError):
            study.possible(2.,1.,0.)

    def test_outflow_inherited_vs_flexible(self):
        def measure(due,ds,y):
            args = [np.array([a]) for a in (1.,1.,.75,.45,.15,due,ds,.05)]
            return study.average(*args,y,.1,.5)
        row = measure(1.1,.1,1.)
        self.assertEqual(row,dict(full=0,client=0,free=1,same=1,separate=1,
                                  opposite=1,unresolved=1,unresolved_scheduled=1,
                                  unresolved_flexible=0))
        self.assertEqual(measure(.1,1.1,1.)['unresolved_flexible'],1)
        self.assertEqual(measure(.7,.5,1.)['unresolved_scheduled'],0)
        self.assertEqual(measure(.7,.5,1.4)['unresolved'],0)
        with self.assertRaises(ValueError):
            measure(.2,.2,1.)

    def test_reclassification_alone(self):
        args = [np.array([a,a]) for a in (1.,1.,.75,.45,.45,.8,.4,.05)]
        q = study.average(*args,1.,.1,.2)
        self.assertEqual([q[k] for k in study.MEAN[:5]],[0,0,0,0,1])

    def test_whole_calendar_only(self):
        row = {'mean':{'k':1},'fixed':{'k':0}}
        self.assertEqual(study.summarize([row]*22),dict(mean={'k':22},fixed={'k':0}))
        with self.assertRaises(ValueError):
            study.summarize([row]*21)
