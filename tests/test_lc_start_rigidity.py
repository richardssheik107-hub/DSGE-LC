import copy
import unittest

import numpy as np

from scripts.lc_evidence import start_overlap as ov
from scripts.lc_evidence.record import read

m = ov.sr


class StartPlanTests(unittest.TestCase):
    def test_start_price_and_queue(self):
        case = list(m.designs())[114]
        model = m.Starts(case)
        ref = m.Starts(dict(case,project=0))
        y = model.positive_anchor[None].copy()
        y[:,1] *= 1.1
        x = model.center[None].copy()
        x[:,8] *= .96
        a = model.recover(x,y,np.zeros((1,3)))
        old = ref.recover(x,y,np.zeros((1,3)))
        self.assertEqual(model.l,2)
        self.assertGreater(a['dJ'][0],0)
        self.assertAlmostEqual(a['cj'][0]-old['cj'][0],.5*model.change*(a['j'][0]-x[0,8])**2)
        nxt = model.successors(x,a)
        np.testing.assert_allclose(nxt[0,:,8],a['j'][0])
        np.testing.assert_allclose(nxt[0,:,7],x[0,8])
        np.testing.assert_allclose(a['next_bonds'].sum(1),old['next_bonds'].sum(1),atol=1e-14)
        np.testing.assert_allclose(a['raw_bond_sum']-old['raw_bond_sum'],
                                   -(a['cj']-old['cj'])/a['bond_price'],atol=1.e-14)

    def test_zero_cost_and_direction(self):
        a = ov.validate(read(ov.OUT))
        self.assertEqual(len(a['matched']),72)
        self.assertLess(max(t['peak'] for t in a['matched']),1.e-12)
        self.assertEqual([r['both'] for r in a['report']],[0,2,26,2])
        self.assertEqual([r['decreases'] for r in a['report']],[0,72,72,72])
        self.assertEqual(sum(r['above_price_scale'] for r in a['report']),0)
        with self.assertRaises(ValueError):
            ov.validate(dict(a,matched=a['matched'][:-1]))

    def test_start_scenarios(self):
        cases = m.validate(read(m.OUT))['cases']
        self.assertEqual(len(cases),288)
        self.assertEqual(sum(t['raw']['failed'] for t in cases),4608)
        self.assertEqual(sum(t['minimum']>0 for t in cases),288)
        for r in cases:
            self.assertAlmostEqual(sum(r['window']['split']),r['window']['total'])
        v = copy.deepcopy(read(m.OUT))
        v['cases'][2]['lag']['miss'] += .1
        with self.assertRaises(ValueError):
            m.validate(v)
