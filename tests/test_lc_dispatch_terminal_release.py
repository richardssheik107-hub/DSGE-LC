"""Small public tests for the paired comparison and the no-pooling rule."""
from copy import deepcopy
import unittest
from unittest.mock import patch
import numpy as np
from scripts.lc_evidence import dispatch_terminal_release as r


class TestComparison(unittest.TestCase):
    def setUp(self):
        self.data = dict(passed=True,status='accepted',peak=1.e-12,strict_min=.2,worker_peak=1.e-12,
                         active=dict(retained=5,freed=1,previous=6,added=3,bound=8,floor_error=1.e-12),
                         bindings=[8,8],original_positions=6,
                         levels=[dict(changed=0,max_abs=[0.]*4) for _ in range(7)],
                         mean_abs_delta=[0.]*4)

    def test_binding_conservation(self):
        r.validate_change(self.data)
        for k in self.data['active']:
            broken = deepcopy(self.data)
            broken['active'][k] += 1
            with self.assertRaises(ValueError):
                r.validate_change(broken)

    def test_exact_depth_signs_and_nonfinite_changes(self):
        for bad in [dict(bindings=[8,7]),dict(strict_min=0.),dict(levels=self.data['levels'][:6]),
                    dict(mean_abs_delta=[0.,0.,0.,np.nan]),dict(worker_peak=2.e-8),dict(peak=2.e-8)]:
            with self.assertRaises(ValueError):
                r.validate_change(dict(self.data,**bad))
        self.data['levels'][0].update(max_abs=[1.,0.,0.,0.], changed=2)
        with self.assertRaises(ValueError):
            r.validate_change(self.data)

    def test_log_gap_and_measured_stock(self):
        class Model:
            title_excluded = 0.
        class Tree:
            m = Model()
            @staticmethod
            def allocation(x,v):
                return dict(spot=v[:,0], q=v[:,1], forward=v[:,2], plant_stock=x[:,0],
                            held=x[:,0]*.2, client=x[:,0]*.1)
        x = np.ones((2,1))
        v = np.full((2,3),2.)
        y,w = x.copy(),v.copy()
        y[0] = 4.
        w[0,[0,2]] *= 2.
        z = r.layer_change(Tree(),x,v,y,w)
        self.assertEqual(z['changed'],1)
        np.testing.assert_allclose(z['max_abs'],[np.log(2.),0.,np.log(4.),0.],atol=1.e-14)

    def test_unverified_result_cannot_be_substituted(self):
        with patch.object(r,'read',return_value=dict(distribution=None,passed=7)), \
             patch.object(r.original,'verify'),patch.object(r,'pins',return_value={}):
            q = dict(pair=4,strict_only=True,limit=1.e-13,
                     violations={'debt_W':{'6':dict(positions=12,signs=2,minimum=-.01)}},
                     counts=dict(signs=2,edges_per_sign=r.six.EDGES,reduced=12,expanded=24))
            data = dict(id=639,original_passed=7,source={},failures=[q],numerical=[],
                        alternative=dict(self.data,pair=4,derivative=0.,prior_error=.01))
            r.verify(data)
            for bad in [dict(numerical=[4]),dict(original_passed=8),
                        dict(alternative=dict(data['alternative'],passed=False,status='rejected'))]:
                with self.assertRaises(ValueError):
                    r.verify(dict(data,**bad))
            q['counts']['expanded']=12
            with self.assertRaises(ValueError):
                r.verify(data)
