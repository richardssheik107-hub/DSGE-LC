import unittest

import numpy as np

from scripts.lc_evidence import dispatch_commit_summary as report


class Aggregate(unittest.TestCase):
    def test_count(self):
        a = np.zeros((8,8,8),dtype=bool)
        a[0,1,:] = True
        a[1,3,0] = True
        a[1,4,0] = True
        self.assertEqual(report.counts(a),[2,3,10])
        with self.assertRaises(ValueError):
            report.counts(a[:,:,0])

    def test_equal_months(self):
        def sample(n,ok):
            block = {k:[n//64,n//8,n] if ok else [0,0,0] for k in report.NAMES}
            return dict(n=n,unrestricted=block,physical_logs=block,owner_only=0,buyer_only=0,
                        conflict=0,old_and_new=0,old_only=0,new_only=0)
        rows = {'a':sample(512,True),'b':sample(4096,False)}
        s = report.panel(rows,list(rows))['unrestricted']['joint']
        self.assertEqual(s,dict(windows=1,count=[8,64,512],weight=.5))

    def test_hinge(self):
        fn = report.run.outer.hinge
        x,y,e = np.eye(3)
        for a,b in ((-.75,.21),(.2,.72),(-.5,-.1),(0.,0.)):
            rows = []
            fn(rows,x,y,a,b)
            for t in np.linspace(a,b,20):
                self.assertLessEqual(np.max(np.array(rows)@[t,max(t,0.),1.]),1.e-12)
            self.assertGreater(np.max(np.array(rows)@[a,-.5,1.]),.1)

    def test_weighted_future_urgency(self):
        slopes,intercepts = -np.arange(1.,9.),np.linspace(-.25,1.,8)
        w = np.linspace(.1,.3,8)
        x,y,_ = np.eye(3)
        rows = []
        report.run.outer.weighted_hinges(rows,x,y,intercepts,slopes,w,-.2,.3)
        for t in np.linspace(-.2,.3,51):
            p = np.maximum(intercepts+slopes*t,0.)@w
            self.assertLessEqual(np.max(np.array(rows)@[t,p,1.]),1.e-12)
            self.assertGreater(np.max(np.array(rows)@[t,p-.2,1.]),.1)

    def test_insert_coordinates(self):
        h = np.array([[1.,2.,8.],[7.,0.,5.]])
        r = report.run.outer.expand(h,5)
        np.testing.assert_array_equal(r,[[1.,2.,0.,0.,8.],[7.,0.,0.,0.,5.]])
        np.testing.assert_array_equal(report.run.outer.expand(h[1],5),r[1])
