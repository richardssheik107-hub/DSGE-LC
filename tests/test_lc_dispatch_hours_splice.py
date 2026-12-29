import copy
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from scripts.lc_evidence import dispatch_hours_splice as j


class Match(unittest.TestCase):
    def test_public(self):
        doc = j.read(j.PUBLIC)
        self.assertFalse(j.verify(doc)['passed'])
        for key,value in [('count',63), ('budget',0.), ('E35',1.), ('passed',True)]:
            with self.assertRaises(ValueError):
                j.verify(dict(doc,**{key:value}))

    def test_earlier_rejected_step_preserved(self):
        doc = copy.deepcopy(j.read(j.PUBLIC))
        doc['methods'][1][0]['attempts'][0]['alpha'] = .5
        with self.assertRaises(ValueError):
            j.verify(doc)

    def test_linear_algebra(self):
        rng = np.random.default_rng(906)
        m = np.eye(288)+.002*rng.normal(size=(288,288))
        b = rng.normal(size=288)
        def local(t,x,v,w,u):
            return m @ np.r_[v.ravel(),w.ravel()]+b
        with patch.object(j.old,'local',local):
            v,w = j.dense(None,None,np.zeros((1,32)),np.zeros((8,32)),None)
        self.assertLess(np.max(abs(local(None,None,v,w,None))),1.e-11)

    def test_no_improvement(self):
        t = SimpleNamespace(m=SimpleNamespace(npositive=24),volume=.5)
        v,w = np.zeros((1,32)),np.zeros((8,32))
        with patch.object(j,'norm',return_value=1.):
            u,z,r,log = j.descend(t,None,v,w,None,v,w,1.)
        self.assertIs(u,v)
        self.assertIs(z,w)
        self.assertEqual(len(log),11)
        self.assertEqual(log[-1]['alpha'],2.**-10)
