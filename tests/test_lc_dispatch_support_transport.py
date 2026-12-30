"""Synthetic checks for the #979 fixed-control transport comparison."""
import unittest
from types import SimpleNamespace

import numpy as np

from scripts.lc_evidence import dispatch_support_transport as audit


class TransportTest(unittest.TestCase):
    def test_peak_and_failed_rows(self):
        result = audit.row_peak(np.array([[0.,2e-9],[-2e-8,0.],[0.,1e-8]]),('one','two'))
        self.assertEqual(result,dict(peak=2e-8,row='one',address=1,failed={'one':2e-8}))

    def test_group_leaves_and_dynamics(self):
        self.assertEqual(audit.group('target_pressure_sc',True),'leaf_operation')
        self.assertEqual(audit.group('position_D',False),'near_quotes')
        self.assertEqual(audit.group('ore_carry_sc',False),'physical_production')

    def test_transition_two_implementations_same_fixed_controls(self):
        class Tree:
            ns = 2

            @staticmethod
            def allocation(state,control):
                return state+control

            @staticmethod
            def move(state,out):
                return (out[:,None,:]+np.arange(8)[None,:,None]).reshape(-1,2)

        from unittest.mock import patch

        def dated(tree,state,out):
            return (out[:,None,:]+np.repeat(np.arange(8),2)[None,:,None]).reshape(-1,16,2)

        root = np.array([1.,2.])
        v = [np.ones((8**j,2)) for j in range(3)]
        with patch.object(audit.recorded,'transition',dated):
            path,gap = audit.exact(Tree(),root,v)
        np.testing.assert_array_equal(path[0],root[None,:])
        np.testing.assert_array_equal(path[-1][-1],[17.,18.])
        self.assertEqual(gap,[0.,0.])

    def test_stock_effect_removes_inherited_parent_term(self):
        model = SimpleNamespace(e=.8,late=.05,loss=.9,pickup_r=.03)
        coefficient = model.e*model.late/model.loss+model.pickup_r

        def allocation(state,control):
            return {'plant_stock':control+coefficient*state[:,5]}

        tree = SimpleNamespace(m=model,allocation=allocation)
        old = [np.zeros((1,6)),np.zeros((8,6))]
        new = [x.copy() for x in old]
        new[0][:,5] += .02
        new[1][:,5] += np.arange(8)*.01
        controls = [np.full(1,.5),np.full(8,.6)]
        expected = np.log(allocation(new[1],controls[1])['plant_stock']/.6) +            - np.log(allocation(new[0],controls[0])['plant_stock']/.5)
        np.testing.assert_allclose(audit.stock_change(tree,old,new,controls,1),expected,atol=1e-15)


if __name__=='__main__':
    unittest.main()
