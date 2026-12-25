import unittest
from copy import deepcopy

import numpy as np

from scripts.lc_evidence import live_inherited_plan as h


class CarriedSchedule(unittest.TestCase):
    def test_fixed_lagged_output(self):
        state = np.arange(1.,28.)
        earlier = state.copy()
        new = h.intervene(state,1.2)
        np.testing.assert_array_equal(state,earlier)
        self.assertEqual(new[17],6.)
        self.assertEqual(new[4],5.)
        self.assertEqual(np.count_nonzero(new!=state),1)
        with self.assertRaises(ValueError):
            h.intervene(state,-.4)

    def test_opposite_price(self):
        y = np.ones((14,4))
        a = np.zeros((8,14,5))
        z = np.array([-1.,1.,.5,0.,0.])
        r = h.compare([y]*4,a,a+z,y[:,0],np.zeros((8,14)),np.arange(14)>0)
        self.assertEqual(r['outside'],13)
        self.assertEqual(r['same'],[0,104,104,0])
        self.assertEqual(r['deleted'],[0,13,13,0])
        self.assertEqual(r['baseline']['joint'],1.)

    def test_denominator(self):
        doc = h.validate(h.read(h.OUT))
        bad = deepcopy(doc)
        bad['cases'][0]['stats']['checked'] += 16
        with self.assertRaises(ValueError):
            h.validate(bad)
        bad = deepcopy(doc)
        bad['cases'][1]['successful'] = 112 if bad['cases'][1]['successful']<112 else 111
        with self.assertRaises(ValueError):
            h.validate(bad)
