import unittest
import numpy as np
from scripts.lc_evidence import dispatch_roll_six as roll


class RollSeedTest(unittest.TestCase):
    def test_subtree_index(self):
        layers=[np.broadcast_to(np.arange(8**j)[:,None],(8**j,32)) for j in range(7)]
        for k in (0,3,7):
            trial=roll.seed(layers,k)
            self.assertEqual(len(trial),6)
            for j,a in enumerate(trial):
                self.assertEqual(a.shape,(8**j,32))
                self.assertEqual(a[0,0],k*8**j)
                self.assertEqual(a[-1,-1],(k+1)*8**j-1)
                self.assertFalse(np.shares_memory(a,layers[j+1]))

    def test_reject_wrong_depth(self):
        with self.assertRaises(ValueError):
            roll.seed([None]*6,0)
        for k in (False,8,-1):
            with self.assertRaises(ValueError):
                roll.seed([None]*7,k)
