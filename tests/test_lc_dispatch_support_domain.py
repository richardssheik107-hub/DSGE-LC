"""Synthetic guards for the fixed mixed direction and public #973 receipt."""
from copy import deepcopy
from unittest import TestCase

import numpy as np

from scripts.lc_evidence import dispatch_support_domain as m


class MixedSubmission(TestCase):
    def test_signed_normal_and_saved_rows(self):
        v = m.normal(np.array([0.,-.2,-1.]))
        np.testing.assert_array_equal(v,[0.,.2,1.])
        slopes = np.arange(18*2*3.).reshape(18,2,3)
        np.testing.assert_allclose(m.combination(slopes,[2,6,10],v),.2*slopes[6]+slopes[10])

    def test_feasibility_keeps_all_separate_gates(self):
        z = [0.]*5
        self.assertTrue(m.certify(z,z,[0.]*4,{})['usable'])
        state = m.certify(z,z,[0.,0.,0.,1.e-10],{})
        self.assertTrue(state['equations'])
        self.assertFalse(state['transition'])
        late = m.certify(z,[0.,0.,0.,0.,2.e-8],[0.]*4,{})
        self.assertTrue(late['parent'] and late['first'])
        self.assertFalse(late['usable'])
        self.assertFalse(m.certify(z,z,[0.]*4,{'leaf_flex':[3]})['usable'])

    def test_face_addresses(self):
        old = {'stock':np.array([1,1,0,1]),'trade':np.array([0,1])}
        new = {'stock':np.array([1,0,0,0]),'trade':np.array([0,1])}
        self.assertEqual(m.positions(old,new),{'stock':[1,3]})

    def test_hidden_branch_known_comparison(self):
        a,b = np.array([[0.],[1.]]),np.array([[2.],[3.]])
        x,y = m.misselection(a,b,[0])
        np.testing.assert_allclose(x,[-2.,-1.])
        np.testing.assert_allclose(y,[-1.,-2.])

    def test_portable_aggregate_rejects_partial_score(self):
        data = m.read(m.PUBLIC)
        m.verify(data)
        copy = deepcopy(data)
        row = copy['conditional']['0.001_full']
        row.update(eligible=row['total']-1,computed=True,errors={})
        copy['sha'] = m.seal({k:v for k,v in copy.items() if k!='sha'})
        with self.assertRaises(ValueError):
            m.verify(copy)
