import unittest

import numpy as np
from scipy.optimize import linprog, OptimizeWarning
import warnings
from scripts.lc_evidence import dispatch_industry_external as e


class External(unittest.TestCase):
    def test_no_observed_change(self):
        t = np.ones(4)
        a = np.ones(3)
        use = np.array([[1,1,1],[1,2,1]],float)
        for leak,expected in [(False,[True,False]),(True,[True,True])]:
            ok,_ = e.feasible(use,t,t,a,a,np.zeros(2),np.ones(2),leak=leak)
            self.assertEqual(ok.tolist(),expected)

    def test_positive_scale_only(self):
        t = np.array([2.,3.,4.,5.])
        a = np.ones(3)
        ok,_ = e.feasible(np.ones((1,3)),t,t,a,a,np.zeros(1),np.ones(1))
        self.assertFalse(ok[0])

    def test_compare_direct_lp(self):
        rng = np.random.default_rng(846)
        for _ in range(8):
            L = 3+rng.random(4)
            U = L+.15
            a = .5+rng.random(3)
            b = a+.5
            u = .3+rng.random((5,3))
            for leak in (False,True):
                ok,_ = e.feasible(u,L,U,a,b,np.ones(5)*.35,np.ones(5)*1.6,leak)
                for i,s in enumerate(u):
                    constraints,values = [],[]
                    for j in range(3):
                        x = np.zeros(5)
                        x[j],x[j+1],x[-1] = -1,1,s[j]
                        constraints.append(x)
                        values.append(b[j])
                        if not leak:
                            z = -x
                            z[j] = .99
                            constraints.append(z)
                            values.append(-a[j])
                    with warnings.catch_warnings():
                        warnings.filterwarnings('ignore',message='Unrecognized options detected.*threads.*',category=OptimizeWarning)
                        args = dict(c=[0.]*5,A_ub=constraints,b_ub=values,bounds=list(zip(L,U))+[(.35,1.6)])
                        result = linprog(**args,options={'threads':1})
                        if result.status==4:
                            result = linprog(**args)
                    self.assertEqual(result.success,bool(ok[i]))
