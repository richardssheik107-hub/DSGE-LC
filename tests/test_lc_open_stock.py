import unittest
from copy import deepcopy
from dataclasses import replace

import numpy as np

from model.dsge.economy import budgets
from model.dsge.local_projection import LocalProjection
from model.dsge.state import next_state
from scripts.lc_evidence import open_stock as v


class TestOpeningStock(unittest.TestCase):
    def test_zero_matches_existing_recovery(self):
        m=LocalProjection()
        x=m.center[None,:]
        y=np.r_[np.ones(m.npositive),.3,-.25]
        orig=m.recover(x,m.positive_anchor[None,:],np.array([[.3,-.25,-.05]])*m.c0.q)
        check=v.s.physical(m,x,0,y)
        for key in orig:
            np.testing.assert_allclose(orig[key],check[key],rtol=1e-13,atol=1e-14)

    def test_sales_are_not_production(self):
        m=LocalProjection()
        x=m.center[None,:]
        y=np.r_[np.ones(m.npositive),.3,-.25]
        d=.05*m.c0.q
        z=v.s.physical(m,x,d,y)
        st=replace(m.s0,inventory_prev=d)
        choice=v.s.frozen.unpack(m,z,0)
        self.assertEqual(choice.inventory,0.)
        self.assertEqual(choice.q,m.c0.q)
        self.assertAlmostEqual(choice.flexible+st.commitment_prev,m.c0.q+d*m.p.inventory_survival)
        self.assertAlmostEqual(choice.labor_w-choice.labor_0-choice.labor_d,m.c0.q/m.p.al)
        # Three budgets close directly, F absorbs the asset market residual outside a root.
        errors=budgets(st,choice,m.p)
        np.testing.assert_allclose(errors[:3],0.,atol=1e-14)
        self.assertAlmostEqual(errors[3],-z['raw_bond_sum'][0]/choice.gross_rate)
        implied=m.successors(x,z)[0]
        for j,eps in enumerate(m.eps):
            nxt=next_state(st,choice,eps,m.p)
            self.assertEqual(nxt.inventory_prev,0.)
            np.testing.assert_allclose(m.pack_state(nxt),implied[j],atol=1e-15)

    def test_archive_status_and_signs(self):
        r=v.read(v.OUT)
        u=v.validate(r)
        counts=u['counts']
        self.assertEqual((counts['total'],counts['current'],counts['passed']),(52,44,36))
        self.assertEqual(counts['failed_successors'],252)
        good=[x for x in u['grid'] if x['passed'] and x['ratio']>0]
        self.assertEqual(len(good),31)
        self.assertTrue(all(x['dP']<0 and x['dQ']<0 and x['dF']>0 and
                            0<x['crowdout']<1 for x in good))
        error=deepcopy(r)
        error['summary']['grid'][1]['dQ']+=1.
        with self.assertRaises(ValueError):
            v.validate(error)

    def test_failed_parent_cannot_be_rescued(self):
        r=v.read(v.OUT)
        x=next(x for x in r['summary']['extended'] if x['ratio']==.075)
        self.assertEqual(x['failed'],0)
        self.assertFalse(x['through_first'])
        self.assertFalse(x['through_second'])
        x['through_second']=True
        with self.assertRaises(ValueError):
            v.validate(r)
