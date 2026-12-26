"""Portable checks on the #490 joint support witnesses."""
from itertools import product
import unittest
from tests.lc_live_highs import setUpModule  # Isolate SciPy's process-wide HiGHS scheduler.

import numpy as np

from scripts.lc_evidence import delivery_parent as s


class DeliveryParent(unittest.TestCase):
    def test_marginal_matches_can_require_incompatible_weights(self):
        z = np.array([[0.,1.],[1.,0.]])
        y = np.array([[.8,.8]])
        self.assertLessEqual(s.hull(z[:,:1],y[:,:1])['upper'],s.EPS)
        self.assertLessEqual(s.hull(z[:,1:],y[:,1:])['upper'],s.EPS)
        witness = s.hull(z,y)
        self.assertAlmostEqual(witness['lower'],.3)
        self.assertAlmostEqual(witness['upper'],.3)
        model = sum(w*z[i] for i,w in witness['model_mix'])
        observed = sum(w*y[i] for i,w in witness['observed_mix'])
        self.assertAlmostEqual(np.abs(model-observed).max(),witness['upper'])
        dual = np.array(witness['direction'])
        self.assertAlmostEqual(np.min(z@dual)-np.max(y@dual),witness['lower'])

    def test_nested_box_ratios_keep_shared_denominator_and_stock(self):
        level = np.array([2.,4.,5.,6.,3.])
        half = np.array([.5,1.,0.,0.,0.])
        corners = s.observed_vertices(level,half)
        raw_box = [np.array(p) for p in product(*zip(level-half,level+half,strict=True))]
        unique = np.unique(raw_box,axis=0)
        np.testing.assert_allclose(corners,s.ratios(unique))
        test = s.ratios(np.array([[2.2,4.6,5.,6.,3.]]))
        self.assertLessEqual(s.hull(corners,test)['upper'],s.EPS)
        impossible = np.array([[corners[:,0].max(),corners[:,1].min(),
                                corners[:,2].max(),corners[:,3].max()]])
        self.assertGreater(s.hull(corners,impossible)['lower'],s.EPS)

    def test_parent_and_child_custody_choices_are_independent(self):
        row = dict(p_q=1.,p_planned=1.1,p_physical=1.2,c_physical=1.3,c_q=1.1,
                   p_client=.2,c_client=.3,p_inv=.6,p_earmarked=.4,c_inv=.7,c_earmarked=.3)
        table = [dict(row,parent=0,branch=j) for j in range(8)]
        full,wide,children = s.model(table)
        np.testing.assert_allclose(full[:,[0,3]],np.tile([1.2,.1],(8,1)))
        np.testing.assert_allclose(wide[:,[0,3]][::8],[[1.,0.],[1.,.3],[1.2,-.2],[1.2,.1]])
        np.testing.assert_allclose(children,np.full((1,8),1.1))
        table[0]['p_q'] = 2.
        with self.assertRaisesRegex(ValueError,'Same parent'):
            s.model(table)

    def test_arbitrary_child_posterior_is_more_permissive_than_physical_means(self):
        children = np.stack([np.linspace(.9,1.1,8),np.linspace(1.3,1.5,8)])
        at_child_max = s.planning([children],np.array([1.1]))
        self.assertAlmostEqual(at_child_max['single_parent_physical'],.1)
        self.assertAlmostEqual(at_child_max['single_parent_posterior'],0.)
        between_parents = s.planning([children],np.array([1.2]))
        self.assertAlmostEqual(between_parents['single_parent_posterior'],.1)
        self.assertAlmostEqual(between_parents['mixture_posterior'],0.)


if __name__=='__main__':
    unittest.main()
