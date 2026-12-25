import unittest
from copy import deepcopy

import numpy as np
from scripts.lc_evidence import live_survey_mixture as m


class CommonWeight(unittest.TestCase):
    def test_paired_loss_with_moving_reference(self):
        rng = np.random.default_rng(458)
        r = rng.normal(size=(7,12))
        d,v = rng.normal(size=(2,7,14,12))
        a = .371
        w = rng.dirichlet(np.ones(14))
        result = m.evaluate(*m.forms(r,d,v),w,a)
        np.testing.assert_allclose(m.direct(r,d,v,w,a),result*a)
        self.assertGreater(abs(m.direct(r,d,v,w,a)-m.direct(r,d,0.*v,w,a)).max(),.001)

    def test_dual_and_tampering(self):
        r = np.array([[1.],[1.]])
        d = np.array([[[-2.],[.5]],[[.5],[-2.]]])
        v = np.zeros_like(d)
        item = dict(scale='flexible',status='excluded',margin=.5,dual='[0.5,0.5]')
        m.verify(item,(r,d,v))
        with self.assertRaises(ValueError):
            m.verify(dict(item,dual='[0.1,0.9]'),(r,d,v))

    def test_feasible_interior(self):
        r = np.ones((2,1))
        d = np.array([[[2.5],[-.5]],[[-.5],[2.5]]])
        v = np.zeros_like(d)
        for scale in ('fixed','flexible'):
            # Check the algebra without needing commercial files or an optimizer.
            item = dict(scale=scale,status='feasible',margin=1.,weights='[0.5,0.5]',alpha=1.)
            m.verify(item,(r,d,v))
            with self.assertRaises(ValueError):
                m.verify(dict(item,weights='[0.0,1.0]'),(r,d,v))

    def test_totals(self):
        r = deepcopy(m.validate(m.read(m.OUT)))
        self.assertEqual(sum(r['totals']),576)
        r['totals'][2] += 1
        with self.assertRaises(ValueError):
            m.validate(r)
