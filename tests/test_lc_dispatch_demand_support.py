from itertools import product
from types import SimpleNamespace
import unittest

import numpy as np

from scripts.lc_evidence import dispatch_demand_support as support


SIGNS = np.array(list(product((-1., 1.), repeat=4)))
RHO = np.array([.8, .75, .7, .8])
SCALE = np.array([.125, .0625, .03125, .015625])


def context(arm):
    center = np.zeros(27)
    p = SimpleNamespace(shock_names=('z_omega', 'z_m', 'z_pj', 'z_kappa'),
                        shock_persistence=RHO, shock_scales=SCALE)
    m = SimpleNamespace(now=1., later=0., end=0., primitive=SCALE, eps=SIGNS, p=p, center=center,
                        prob=np.full(16, 1./16.), pickup_r=0. if arm == 'identity' else .09375)
    return SimpleNamespace(ix=1, id=6, mode='near', ns=27, extra=False, lam=1., m=m, center=center.copy(),
                           h=np.zeros(3), policy=np.zeros((32, 27)), prob=np.full(8, 1./8.))


def states(pair):
    root = np.zeros((1, 27))
    root[0, :4] = SCALE*SIGNS[2*pair+1]
    # Common nonzero #571 history shifts are smaller than the root innovations.
    root[0, 23] = .025
    root[0, 0] += root[0, 23]
    root[0, 1] += .04
    root[0, 18] = 3.
    out = [root]
    for j in range(1, 6):
        previous = out[-1]
        child = np.zeros((len(previous), 8, 27))
        child[:, :, 23] = .8*previous[:, 0, None]
        child[:, :, :4] = previous[:, None, :4]*RHO + SIGNS[1::2]*SCALE
        child[:, :, 18] = float(pair + j)  # Policies may give different later assets.
        out.append(child.reshape(-1, 27))
    return out


class DemandSupportTests(unittest.TestCase):
    def test_accepts_original_pairs_under_both_arm_labels(self):
        for k, arm in ((0, 'identity'), (3, 'both')):
            with self.subTest(k=k, arm=arm):
                low, high = states(k), states(k+4)
                report = support.verify(context(arm), k, low, high)
                self.assertEqual(report['branches'], 37448)
                self.assertLess(max(report['innovation'], report['paired'], report['queue']), 1.e-12)
                self.assertNotEqual(low[1][0, 18], high[1][0, 18])

    def test_starting_pair_has_registered_material_sign_and_same_inherited_state(self):
        t, low, high = context('both'), states(2), states(6)
        wrong_material = [x.copy() if j == 0 else x for j, x in enumerate(low)]
        wrong_material[0][0, 1] -= 2.*SCALE[1]
        high[0][0, 1] -= 2.*SCALE[1]
        with self.assertRaisesRegex(ValueError, 'Starting pair'):
            support.verify(t, 2, wrong_material, high)
        high[0][0, 1] += 2.*SCALE[1]
        high[0][0, 18] += .125
        with self.assertRaisesRegex(ValueError, 'Starting pair'):
            support.verify(t, 2, low, high)
        with self.assertRaisesRegex(ValueError, 'four original demand pairs'):
            support.verify(t, True, low, high)
        with self.assertRaisesRegex(ValueError, 'Exactly five transitions'):
            support.verify(t, 2, low[:-1], high)

    def test_shared_sibling_permutation_is_not_the_original_order(self):
        t, low, high = context('identity'), states(1), states(5)
        for x in (low, high):
            x[1][[1, 2]] = x[1][[2, 1]]
        with self.assertRaisesRegex(ValueError, 'ordered innovations.*layer 1'):
            support.verify(t, 1, low, high)

    def test_absent_collateral_twin_and_forged_demand_queue_are_rejected(self):
        t, low, high = context('both'), states(0), states(4)
        high[-1][-1, 3] -= 2.*SCALE[3]
        with self.assertRaisesRegex(ValueError, 'ordered innovations.*layer 5'):
            support.verify(t, 0, low, high)
        high[-1][-1, 3] += 2.*SCALE[3]
        # Moving both variables keeps demand news relative to the stored queue;
        # that queue no longer follows from the preceding state's time law.
        high[2][11, [0, 23]] += .0625
        with self.assertRaisesRegex(ValueError, 'demand queue.*layer 2'):
            support.verify(t, 0, low, high)
