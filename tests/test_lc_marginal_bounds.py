"""Independent clipping constructions for the plant-level KKT tests."""
import unittest
from copy import deepcopy

import numpy as np

from scripts.lc_evidence import marginal_bounds as b
from scripts.lc_evidence.record import read


class BoundChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.m = b.mr.Margins(b.mr.design('214_buffer'))
        cls.faces,cls.err = b.useful(cls.m,cls.m.shares,False)

    def check_at(self,u,dm,t):
        m = self.m
        x = m.r0+(u-m.expo*dm)/m.slopes
        q = m.other*np.clip(x,0.,m.usable)+m.mix*t
        f = ''.join('L' if y<0 else 'C' if y>m.usable else 'I' for y in x)
        self.assertIn(f,self.faces)
        val,err = b.distance(m,m.shares,self.faces[f],1.e7*q)
        self.assertLess(max(val,err),1.e-8)
        return f

    def test_feasibility(self):
        self.assertEqual(self.check_at(0.,0.,.14),'III')
        self.assertEqual(self.check_at(.10,.001,.14),'ICI')
        self.assertEqual(self.check_at(-.45,-.001,.04),'ILI')

    def test_equivalence(self):
        m = self.m
        for q in [[40500.,34420.,19000.],[380.,611.,910.],[406.,339.,257.]]:
            q = np.array(q)
            old,_ = b.lim.miss(b.lim.region(m,m.shares,False),q,5.)
            val,_ = b.distance(m,m.shares,self.faces['III'],q)
            self.assertAlmostEqual(old,val,places=9)

    def test_records(self):
        v = b.validate(read(b.OUT))
        self.assertEqual(len(v['cases']),28)
        for x in v['cases'].values():
            self.assertEqual(x['results']['main']['fixed']['rescued'],0)
            self.assertGreaterEqual(x['results']['extension']['lagged']['missed'],13)
        z = deepcopy(v)
        z['cases']['same_all']['results']['main']['fixed']['rescued'] = 1
        with self.assertRaises(ValueError):
            b.validate(z)
