"""Portable identification checks and an optional independent private integration."""
import unittest

import numpy as np

from scripts.lc_evidence import nowcast_synthetic as s


class SyntheticQuoteTests(unittest.TestCase):
    def setUp(self):
        impulse = np.random.default_rng(610).normal(size=(s.T,4,4))
        self.raw = s.fs.raw_load(impulse)
        self.levels = np.zeros((4,s.T,2))

    def panel(self, mode):
        return s.signals(self.raw,self.levels,1.,mode)

    def test_information_sets(self):
        _,_,tags,ends = self.panel("reference")
        for i,m in enumerate(s.GRID):
            t = s.fs.WINDOW.index(m)
            base,past,plus = s.masks(tags,ends,t)
            self.assertEqual(sum(base),2*(t-1)+i+1)
            self.assertEqual(sum(past)-sum(base),i)
            self.assertEqual(sum(plus)-sum(base),i+1)
            self.assertTrue(np.all(tags[plus & ~base]=="B"))
            self.assertFalse(np.any(plus & (ends>t)))
            self.assertEqual(list(tags[plus & (ends==t)]),["S","B"])

    def test_correlation_and_variance(self):
        sd = s.fs.PLAN["errors"]["P"]
        ratio_sd = s.fs.PLAN["errors"]["B"]
        for mode in s.CASES:
            A,_,tags,_ = self.panel(mode)
            X = A[tags=="S",s.fs.SHOCKS:]
            B = A[tags=="B",s.fs.SHOCKS:]
            eye = np.eye(len(X))
            np.testing.assert_allclose(X @ X.T,sd**2*eye)
            np.testing.assert_allclose(B @ X.T,(-sd**2 if mode=="shared" else 0)*eye)
            np.testing.assert_allclose(B @ B.T,(ratio_sd**2+(sd**2 if mode!="reference" else 0))*eye)
            self.assertTrue(np.all((A[tags=="P",s.fs.SHOCKS:] @ X.T)==0))

    def test_no_month_end_leakage(self):
        a,y,tags,ends = self.panel("reference")
        t = s.fs.WINDOW.index(s.GRID[3])
        self.levels[:2,t:] = 9
        self.levels[0,t] = 0
        self.levels[2,t:] = 5
        _,z,_,_ = self.panel("reference")
        base,past,plus = s.masks(tags,ends,t)
        np.testing.assert_array_equal(y[past],z[past])
        np.testing.assert_array_equal(z[plus & ~past],[[5,5]])
        self.assertTrue(np.all(a[plus,4*(t+1):s.fs.SHOCKS]==0))

    def test_paired_standard_error(self):
        x = np.zeros((2,s.G,len(s.SCORES)))
        x[0,:,2] = np.arange(s.G)
        result = s.summary(x)
        self.assertAlmostEqual(result["se_joint"],np.std(x[0,:,2],ddof=1)/(2*np.sqrt(s.G)))
        self.assertEqual(s.summary(x-x)["se_joint"],0.0)


def integrate(A, V, t):
    """Direct normal equations and a conditional-normal integral on a half-line."""
    from scipy.integrate import quad_vec
    from scipy.special import ndtr

    W = np.linalg.solve(A @ A.T,A[:,4*t:4*t+2]).T
    errors = W @ A[:,s.fs.SHOCKS:]
    covariance = errors @ errors.T
    sigma = np.sqrt(np.diag(covariance))
    labels = s.rules.LABELS
    a,b = ((W @ V).T*labels/sigma).T
    rho = labels.prod(axis=1)*covariance[0,1]/sigma.prod()

    # In the absence of a second contemporaneous signal the two decision
    # errors lie on the same line. Integrate their intersection on that line.
    if np.min(abs(rho)) > 1-1e-12:
        values = np.where(rho>0, ndtr(np.minimum(a,b)), np.maximum(ndtr(a)-ndtr(-b),0.))
        return values.reshape(s.G,-1).mean(axis=1)

    def density(x):
        z = a-x
        return np.exp(-z*z/2)*ndtr((b-rho*z)/np.sqrt(1-rho**2))/np.sqrt(2*np.pi)

    values,error = quad_vec(density,0,np.inf,epsabs=1e-11,epsrel=1e-11)
    s.require(error<1e-9, "Independent integration")
    return values.reshape(s.G,-1).mean(axis=1)


def verify_private(home):
    result,tables = s.build(home)
    root = home/"实证准备_20261216"
    levels,_ = s.signs.panel(root/"18_逐月配对创新",s.sh.verify())
    bank,_ = s.load_bank(root/"08_参数恢复"/"线性载荷")
    direct,reported = [],[]
    for mode in s.CASES:
        A,Y,tags,ends = s.signals(s.fs.raw_load(bank[s.fs.BASE]),levels,s.solve_anchor()["choice"].spot,mode)
        for m in s.GRID:
            t = s.fs.WINDOW.index(m)
            common = ((tags=="S") & (ends<=t)) | (np.isin(tags,["P","Q"]) & (ends<t))
            rows = [v for v in tables["合成方向配对块.csv"] if (v["mode"],v["month"])==(mode,m)]
            for arm, cutoff in (("base",-1),("past",t-1),("plus",t)):
                includes = common | ((tags=="B") & (ends<=cutoff))
                direct.extend(integrate(A[includes],Y[includes,t*s.N:(t+1)*s.N],t))
                reported.extend(r[arm+"_joint"] for r in rows)
    np.testing.assert_allclose(direct,reported,rtol=0,atol=1e-10)
    print(len(direct),"block checks; maximum absolute error",max(abs(np.subtract(direct,reported))))
