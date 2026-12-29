import unittest
import numpy as np
from scipy.optimize import linprog
from scripts.lc_evidence import dispatch_industry_retention as r


class VariableLoss(unittest.TestCase):
    def test_zero_conversion(self):
        t = np.array([1.,1.1,1.2,1.3])
        data,z = r.diagnostic(-np.ones((1,3)),t,t)
        self.assertAlmostEqual(z['either']['best'],.1)
        self.assertFalse(z['either']['attained_positive'])
        self.assertEqual(z['outflow_only']['feasible'],0)

    def test_free_decay(self):
        t = np.array([1.,.99,.99,.99])
        _,z = r.diagnostic(np.zeros((1,3)),t,t)
        self.assertAlmostEqual(z['either']['best'],0.)
        self.assertEqual(z['inflow_only']['fit_positive'],1)

    def test_against_direct_lp(self):
        import warnings
        from scipy.optimize import OptimizeWarning
        rng = np.random.default_rng(847)
        for _ in range(8):
            L = 1.+rng.uniform(-.2,.2,4)
            U = L+rng.uniform(.0001,.03,4)
            b = rng.normal(size=(5,3))
            lines = r.affine(b,L,U)
            for plus,minus in r.CASES.values():
                ok,err,_ = r.fit(lines,plus,minus)
                for i,x in enumerate(b):
                    A = []
                    for j,m in enumerate(x):
                        a = np.zeros(6)
                        a[j+1],a[j],a[-2],a[-1] = 1,-1,-m,-plus
                        A.append(a)
                        a = -a
                        a[j],a[-1] = .99,-minus
                        A.append(a)
                    with warnings.catch_warnings():
                        warnings.filterwarnings('ignore',message='Unrecognized options detected.*threads.*',category=OptimizeWarning)
                        args = dict(c=[0]*5+[1],A_ub=A,b_ub=[0]*6,bounds=list(zip(L,U))+[(0,None)]*2)
                        result = linprog(**args,options={'threads':1})
                        if result.status==4:
                            result = linprog(**args)
                    self.assertEqual(result.success,bool(ok[i]))
                    if ok[i]:
                        self.assertAlmostEqual(result.fun,err[i],places=8)
