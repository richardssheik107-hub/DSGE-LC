"""Portable section 379 tests. Optional --local FOLDER reads saved policies, never refits."""
import argparse
from itertools import permutations, product
import json
from pathlib import Path
import unittest

import numpy as np

from scripts.lc_evidence import live_limits as src, live_limit_check as audit


class LimitTests(unittest.TestCase):
    def test_projection_full_grid_and_ties(self):
        points = np.asarray(list(product(np.arange(-3., 3.1, .5), repeat=3)))
        random = np.random.default_rng(379).normal(0., 3., size=(2000, 3))
        u = np.vstack((points, random))
        for limit in (.5, 1., 2.3):
            calculated, fee = src.project(u, limit)
            expected, price = audit.projection(u, limit)
            np.testing.assert_allclose(calculated, expected, rtol=0., atol=1.e-13)
            np.testing.assert_allclose(fee, price, rtol=0., atol=1.e-13)
            np.testing.assert_allclose(calculated.sum(1), 0., atol=1.e-13)
            self.assertLessEqual(abs(calculated).max(), limit+1.e-13)
            # Common repricing shifts only the clearing price.
            again, shifted = src.project(u+7., limit)
            np.testing.assert_allclose(again, calculated, atol=1.e-13, rtol=0.)
            np.testing.assert_allclose(shifted, fee+7., atol=1.e-13, rtol=0.)

    def test_complex_derivatives_on_smooth_faces(self):
        # No derivative at a switching point is asserted.
        points = np.array([[.2, -.13, .06], [2.2, .02, -.3], [2.7, -.6, -2.7]])
        u = np.array([v for x in np.vstack((points, -points)) for v in permutations(x)])
        step = 1.e-5
        for axis in np.eye(3):
            analytic = src.project(u+1j*1.e-22*axis, 1.)
            right = audit.projection(u+step*axis, 1.)
            left = audit.projection(u-step*axis, 1.)
            for test, r, l in zip(analytic, right, left, strict=True):
                np.testing.assert_allclose(test.imag/1.e-22, (r-l)/(2*step), rtol=0., atol=1.e-9)

    def test_all_thirteen_faces(self):
        # q_j = a_j - slope_j*h_j. Construct each equilibrium independently,
        # then ask the affine active-set solver to recover it.
        spread = np.array([[1., 0.], [0., 1.], [-1., -1.]])
        slopes = np.array([.3, .2, .8])
        b = -slopes[:, None]*spread
        fee = .12
        count = set()
        for target in ([.4, -.1, -.3], [1., -.4, -.6], [-1., .4, .6], [1., 0., -1.]):
            for order in set(permutations(target)):
                h = np.asarray(order)
                face = np.where(abs(h)==1., h, 0.)
                count.add(tuple(face))
                value = fee+.1*face
                a = value+slopes*h
                result, price = src.faces(a, b, 1.)
                np.testing.assert_allclose(result, h, atol=1.e-12, rtol=0.)
                self.assertAlmostEqual(price, fee)
                self.assertAlmostEqual(float(src.kkt(h, value, 1., fee)), 0.)
                self.assertLess(max(audit.portfolio(h, value, 1., fee, .7).values()), 1.e-12)
                if face.any():
                    # Reverse incentives at the exact same bound.
                    invalid = fee-.1*face
                    self.assertGreater(src.kkt(h, invalid, 1., fee), .09)
                    self.assertGreater(audit.portfolio(h, invalid, 1., fee, .7)['kkt'], .09)
        self.assertEqual(len(count), 13)

    def test_contract_and_intermediate_price(self):
        h = np.array([.3, .7, -1.])
        self.assertGreater(audit.portfolio(h+.1, np.ones(3), 1., 1., 1.)['clearing'], .29)
        self.assertGreater(audit.portfolio(h, np.ones(3), 1., .75, 1.)['projected_price'], .24)
        # An individual long at the upper limit may value the payoff more.
        h = np.array([1., -.5, -.5])
        q = np.array([.03, .02, .02])
        self.assertLess(max(audit.portfolio(h, q, 1., .02, .1).values()), 1.e-13)
        self.assertGreater(audit.portfolio(h, q, .9, .02, .1)['kkt'], .09)

    def test_covariance_perturbation(self):
        signs = np.asarray(list(product((-1., 1.), repeat=4)))
        gamma = np.array([2., 3., 1.5])
        price = signs[:, 0]*.1+signs[:, 1]*.2
        consumption = signs[:, :3]*np.array([.04, -.03, .1])
        target = np.array([-.008, .018, 0.])*.6
        cov, perturbed = audit.valuation(price, consumption, gamma, .6)
        np.testing.assert_allclose(cov, target, rtol=0., atol=1.e-15)
        np.testing.assert_allclose(perturbed, target, rtol=0., atol=1.e-14)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--local', type=Path)
    args, rest = parser.parse_known_args()
    if args.local:
        report = audit.verify(args.local)
        print(json.dumps({k: v for k, v in report.items() if k != 'cases'}, allow_nan=False))
        audit.require(report['verified'], 'Some registered cases did not verify')
    else:
        unittest.main(argv=[__file__, *rest])
