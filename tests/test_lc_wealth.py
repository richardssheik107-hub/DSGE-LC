"""Portable algebra and gate tests; no policy coefficients or licensed observations needed."""
from copy import deepcopy
import unittest

import numpy as np

from model.dsge.local_projection import LocalProjection
from scripts.lc_evidence import rational, wealth_burst as burst, wealth_paths as paths
from scripts.lc_evidence import wealth_projection as proj, wealth_run as report
from scripts.lc_evidence.record import read


class Algebra(unittest.TestCase):
    def test_linear_operator(self):
        # Synthetic small coefficients exercise settlement and the full transition
        # without treating the toy rule as an equilibrium.
        a = LocalProjection()
        a.base, a.widths, a.real, a.hedges = a.center.copy(), np.ones(a.ns), [], []
        rng = np.random.default_rng(7001)
        tables = []
        for n in (7,5,3,1):
            u = np.zeros((18,len(proj.js.indices(n))))
            u[:,proj.js.addresses(1,n-1)[:,-1]] = rng.normal(size=(18,14))*1e-4
            tables.append(u)
        m = rational.Rational(a,tables)
        x = m.base[None,:].copy()
        x[0,:4] = m.eps[2] * m.p.shock_scales
        x[0,14:16] += (.001,-.002)
        lin = proj.linearize(m,x)
        np.testing.assert_allclose(proj.reduced(m,x),lin[0],atol=1e-13,rtol=0)
        design = proj.matrix(lin)
        direction = rng.normal(size=design.shape[1])
        w = proj.unroll(direction)
        delta = 2.e-7
        up, down = (proj.Candidate(m,t*delta*w) for t in (1,-1))
        fd = (proj.reduced(up,x)-proj.reduced(down,x)).ravel()/(2*delta)
        np.testing.assert_allclose(fd,design@direction,atol=2e-8,rtol=2e-7)
        z = lin[2].reshape(-1,14)
        np.testing.assert_allclose(up.evaluate(z,True).ravel(),up.evaluate(z)[:,4],atol=1e-14)
        self.assertFalse(up.weights.flags.writeable)

    def test_draws_and_arms(self):
        independent=[]
        for kind,g,seed,draws in paths.jobs():
            for seq in draws:
                self.assertEqual(len(seq),69)
                self.assertTrue(np.all((seq>=0)&(seq<16)))
                if kind=="iid":
                    independent.append(tuple(seq))
                if kind=="turn":
                    self.assertTrue(np.all(seq[:g]==seq[0]))
                    self.assertTrue(np.all(seq[g:]==15-seq[0]))
        self.assertEqual(len(independent),512)
        self.assertEqual(len(set(independent)),512)
        self.assertNotIn(2026121701,paths.PLAN["iid"])
        self.assertNotIn(2026121791,paths.PLAN["iid"])
        self.assertNotIn(paths.PLAN["suffix_seed"],paths.PLAN["iid"])
        prev={}
        for h,rep,group in burst.sequences():
            for k,seq in enumerate(group):
                self.assertTrue(np.all(seq[:h]==k))
                self.assertEqual(tuple(seq[h:]),prev.setdefault((k,rep),tuple(seq[h:])))


class Release(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rec = report.validate(read(report.RECEIPT))

    def test_scope(self):
        s=self.rec["samples"]
        self.assertEqual(sum(r["visited"] for r in s.values()),61300)
        self.assertEqual(self.rec["old"]["failures"],164)
        self.assertTrue(self.rec["original_stress_repaired"])
        self.assertFalse(self.rec["entire_design_passed"])
        self.assertEqual((s["turn"]["failures"],s["release"]["failures"]),(8,454))
        self.assertEqual(self.rec["same_state"]["groups"]["fixed"]["new_passed"],164)
        self.assertEqual(self.rec["same_state"]["groups"]["iid"]["n"],32)
        self.assertEqual(self.rec["gestation"]["both_signs_better"],180)
        self.assertEqual(self.rec["buffer"]["nonpositive_cases"],15)

    def test_no_silent_drop(self):
        for field,value in (("visited",1),("failures",0),("passed",True)):
            broken=deepcopy(self.rec)
            broken["samples"]["release"][field]=value
            with self.assertRaises(ValueError):
                report.validate(broken)
