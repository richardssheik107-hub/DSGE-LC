"""The buyer's stock is not the factory's paid balance."""
import unittest
import numpy as np

from scripts.lc_evidence import dispatch_support_composition as m


class Split(unittest.TestCase):
    def test_no_relabel(self):
        d,x = m.use((.4,.3),(.2,.17),.99,.02)
        self.assertAlmostEqual(x,.28)
        self.assertAlmostEqual(d,.448)
        self.assertAlmostEqual(d+x,.728)
        self.assertAlmostEqual(m.use((.4,.3),(.2,.17),.99,.02,.04)[0],d)

    def test_zero_is_single_ledger(self):
        d,x = m.use((.4,.3),(.2,.17),1.,0.)
        self.assertAlmostEqual(d,.43)
        self.assertAlmostEqual(x,.3)

    def test_old_contract_draw(self):
        d,x = m.use((.4,.3),(.2,.17),1.,-.02,.08)
        self.assertAlmostEqual(d,.41)
        self.assertAlmostEqual(x,.32)

    def test_infeasible_new_lot(self):
        with self.assertRaises(ValueError):
            m.use((.4,.3),(.2,.17),1.,.18)
        with self.assertRaises(ValueError):
            m.use((.4,.3),(.2,.17),1.,.1,.09)
        with self.assertRaises(ValueError):
            m.use((.4,.15),(.2,.17),1.,.15)

    def test_unresolved_is_not_a_bound(self):
        z = m.summary([dict(tests=[None]*3),dict(tests=[[.01,.011,.12,.02]]*3)])
        self.assertNotIn('lower',z[0])
        self.assertEqual(z[0]['unresolved'],1)

    def test_same_production_and_arrivals(self):
        r = [1.,.376,.4,.4,.62,.2,.02,.03,.12,.352,.6]
        band = np.array([[.96,.35],[1.05,.4]])
        self.assertLess(m.source(r,band,(.896,.39)),m.E)
        with self.assertRaises(ValueError):
            m.source(r,band,(.936,.37))

    def test_public(self):
        self.assertEqual(len(m.verify(m.read(m.PUBLIC))),4)
