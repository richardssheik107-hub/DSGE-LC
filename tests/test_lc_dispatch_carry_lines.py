import unittest
import numpy as np
from scripts.lc_evidence import dispatch_carry_lines as lines


class Services(unittest.TestCase):
    def test_crossing_and_nonnegative_envelope(self):
        n=5
        r={k:np.ones(n)*v for k,v in dict(qlo=.7,qhi=1.2,plo=1.,phi=1.,floor=.1,cap=.2,
            slope=.5,rush=.1,shift=.2,gtol=1.e-8,itol=1.e-8,offset=-.95).items()}
        r['slo']=np.array([0.,.1,.6,.3,1.7])
        r['shi']=r['slo']+.08
        t=dict(original=np.full(n,.2),unit=np.full(n,.5),
               index=np.tile(np.linspace(-.5,.45,8),(n,1)),weight=np.ones((n,8))*.25)
        change=lines.revised(r,t)
        for k in range(n):
            reason,gap=lines.scalar(r,t,k)
            self.assertTrue(not change['base'][k] if reason=='empty' else change[reason][k])
            self.assertAlmostEqual(change['distance'][k],gap)
        self.assertTrue(change['high'][2])
        self.assertFalse(change['base'][4])
        # At s=.18 three active successors each add .25*(.10-.04).
        # A fourth enters at index 3/70. Fixed-charge maximum is .018.
        self.assertTrue(lines.carry.analytic.bounds(r)['ok'][1])
        self.assertTrue(change['low'][1])
        self.assertAlmostEqual(change['distance'][1],.027+.25*(3./70.-.04)-1.e-8)
        self.assertTrue(change['low'][0] or not change['base'][0])

    def test_preserved_charge(self):
        rng=np.random.default_rng(20261228)
        n=80
        r={k:np.ones(n)*v for k,v in dict(qlo=.5,qhi=1.2,plo=.7,phi=1.2,floor=.2,cap=.5,
            slope=.2,rush=.6,shift=.2,gtol=1.e-8,itol=1.e-8,offset=-1.).items()}
        r['slo']=rng.random(n)
        r['shi']=r['slo']+.3
        t=dict(original=rng.random(n),unit=np.zeros(n),index=rng.normal(size=(n,8)),
               weight=rng.random((n,8)))
        fixed=lines.carry.analytic.bounds(r)
        update=lines.revised(r,t)
        for k in fixed:
            np.testing.assert_array_equal(fixed[k],update[k])
