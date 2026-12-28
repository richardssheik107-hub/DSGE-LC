"""Synthetic closed two-mineral LPs. No tree archive is needed."""
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from scripts.lc_evidence import dispatch_overlap_lp as lp


def case(**changes):
    return dict(dict(a=np.ones(2), b=np.ones(2), u=np.ones(2), c=1.,
                     y=np.full((8, 2), 2.), d=np.full((8, 2), 2.),
                     w=np.zeros((8, 2)), h=np.zeros(8)), **changes)


class OverlapLP(TestCase):
    def test_first_conversion_cannot_see_the_child(self):
        z = case()
        z['d'][0, 0] = z['d'][7, 1] = .5
        # Each child alone permits f=.75 by putting the whole order into
        # the scarcer mineral. Jointly x0=(.5,.5) is required at f=.5.
        self.assertAlmostEqual(lp.solve(**z), .5)
        for i in (0, 7):
            single = np.repeat(z['d'][i:i+1], 8, axis=0)
            self.assertAlmostEqual(lp.solve(**dict(z, d=single)), .75)
        # The second conversion may respond separately to each realization.
        self.assertAlmostEqual(lp.solve(**dict(z, c=0., w=np.ones((8, 2)), h=np.ones(8))), .75)

    def test_no_double_use_of_either_dates_orders(self):
        z = case(b=np.full(2, .25), c=.5)
        self.assertAlmostEqual(lp.solve(**z), .5)
        z = case(c=0., w=np.ones((8, 2)), h=np.full(8, 2.))
        z['d'][6] = .5
        z['h'][6] = .5
        self.assertAlmostEqual(lp.solve(**z), .375)
        z['w'][6, 1] = .125
        self.assertAlmostEqual(lp.solve(**z), .3125)

    def test_caps_endpoints_and_cumulative_arrivals(self):
        self.assertEqual(lp.solve(**case()), 1.)
        self.assertEqual(lp.solve(**case(b=np.zeros(2), c=0.)), 0.)
        z = case(u=np.array([.25, .1]), h=np.ones(8), w=np.ones((8, 2)))
        z['d'][3, 1] = .5
        z['y'][3, 1] = 4.
        z['w'][3, 1] = .2
        # d is the minimum through the leaf. f*4 = .5 + .1 + .2.
        self.assertAlmostEqual(lp.solve(**z), .2)
        for unit in (1.e-12, 1.e6):
            shifted = {k: unit*v for k, v in z.items()}
            self.assertAlmostEqual(lp.solve(**shifted), .2)

    def test_invalid_grids_and_inputs(self):
        for k, bad in (('a', 1.), ('b', [0., np.nan]), ('u', [-1.e-15, 2.]),
                       ('c', [1.]), ('y', np.ones((2, 8))), ('d', np.ones((7, 2))),
                       ('w', np.ones((8, 2), complex)), ('h', np.full(8, np.inf))):
            with self.assertRaises(ValueError):
                lp.solve(**dict(case(), **{k: bad}))

    def test_rejects_false_primal_and_dual_witnesses(self):
        original = lp.linprog
        for defect in ('failed', 'order', 'price', 'suboptimal'):
            def corrupt(*args, **kw):
                r = original(*args, **kw)
                if defect == 'failed':
                    r.status = 4
                elif defect == 'order':
                    r.x[1:3] = .5
                elif defect == 'price':
                    r.ineqlin.marginals[0] = 1.
                else:
                    r.x[0] = r.fun = 0.
                return r

            with patch.object(lp, 'linprog', side_effect=corrupt), self.assertRaises(ValueError):
                lp.solve(**case())
