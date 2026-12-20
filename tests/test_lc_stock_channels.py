"""Check paired R7 stock responses, logarithmic allocation and the published archive."""
from copy import deepcopy
from itertools import product
import unittest

import numpy as np

from scripts.lc_evidence import stock_channels as sc
from scripts.lc_evidence.record import read


class StockChannelTests(unittest.TestCase):
    def setUp(self):
        self.eps = np.array(list(product((-1, 1), repeat=4)))
        self.u, self.v, self.w, self.g = self.eps.T[:, None, None, :]

    def levels(self):
        u, v, w, g = self.u, self.v, self.w, self.g
        own, toll = 8 + 2*u - v, 4 + u + u*w
        free, locked = 8 - 2*u - 2*v, 4 + u - v
        return dict(spot=20 + u + v + g*w, own=own, toll=toll, q=own+toll,
                    earmarked=locked*.75, client=locked*.25, inv=free, physical=free+locked)

    def test_permuted_kernel_pairs_hold_other_signs_fixed(self):
        eps = self.eps[np.random.default_rng(71).permutation(16)]
        for j in (0, 1):
            a, b = sc.pairing(eps, j)
            self.assertEqual(sorted([*a, *b]), list(range(16)))
            np.testing.assert_array_equal(eps[a, j], 1)
            np.testing.assert_array_equal(eps[b, j], -1)
            np.testing.assert_array_equal(np.delete(eps[a], j, axis=1), np.delete(eps[b], j, axis=1))
        duplicate = eps.copy()
        duplicate[1] = duplicate[0]
        for wrong, j in ((duplicate, 0), (eps[:15], 1), (eps*2, 0), (eps, 2), (eps, -1)):
            with self.assertRaises(ValueError):
                sc.pairing(wrong, j)

    def test_positive_minus_negative_is_full_difference(self):
        z = self.levels()
        demand = sc.pairs(z, self.eps, 0)
        cost = sc.pairs(z, self.eps, 1)
        self.assertEqual(demand['q']['mean'], 6.)
        self.assertEqual(cost['q']['mean'], -2.)
        self.assertEqual(demand['toll']['positive'], 4)
        self.assertEqual(demand['toll']['flat'], 4)
        for effects, held, total in ((demand, 2., -2.), (cost, -2., -6.)):
            self.assertEqual(effects['locked']['mean'], held)
            self.assertEqual(effects['physical']['mean'], total)
            self.assertEqual(effects['inv']['negative'], 8)
            self.assertEqual(effects['spot']['positive'], 8)
        reverse = np.arange(15, -1, -1)
        permuted = {k: x[..., reverse] for k, x in z.items()}
        self.assertEqual(sc.pairs(permuted, self.eps[reverse], 0), demand)

    def test_threshold_missing_values_and_branchwise_accounting(self):
        z = self.levels()
        tiny = sc.PLAN['epsilon']
        for j in (1., -1.):
            spot = tiny*np.where(j*self.u > 0, 2., 1.)
            self.assertEqual(sc.pairs(dict(z, spot=spot), self.eps, 0)['spot']['flat'], 8)
        # An interaction can sum to zero over pairs while breaking individual identities.
        for k in ('physical', 'client', 'own', 'q'):
            with self.subTest(field=k), self.assertRaises(ValueError):
                sc.pairs(dict(z, **{k: z[k]+self.u*self.w}), self.eps, 0)
        for spot in (np.ones((1, 16)), np.ones((1, 1, 15)), np.full((1, 1, 16), np.nan)):
            with self.assertRaises(ValueError):
                sc.pairs(dict(z, spot=spot), self.eps, 0)

    def test_zero_total_change_still_allows_stock_reallocation(self):
        # In half of the branches total stock is unchanged, but ownership changes.
        u, v = self.u, self.v
        s0, i0 = np.array([[[10.]]]), np.array([[[4.]]])
        s, i, p = s0 + u + v, i0 + u, u + 2*v
        with np.errstate(all='raise'):
            parts = sc.allocation(p, s, i, s0, i0, self.eps)
        total = np.log(s/s0)
        # Compute the limiting logarithmic slope explicitly, independent of np.divide.
        free = np.empty_like(s)
        for j in range(16):
            d = s[0, 0, j]-10.
            slope = .1 if d == 0 else np.log(s[0, 0, j]/10.)/d
            free[0, 0, j] = (i[0, 0, j]-4.)*slope
        self.assertTrue(np.all(abs(free[s == 10.]) > 0))
        scale = p.std()*total.std()
        for key, change in (('plant', total), ('free', free), ('locked', total-free)):
            direct = np.mean((p-p.mean())*(change-change.mean()))/scale
            self.assertAlmostEqual(parts[key]['total'], direct)
        for field in ('total', *sc.ch.GROUPS, 'by_mask'):
            np.testing.assert_allclose(parts['plant'][field],
                                       np.add(parts['free'][field], parts['locked'][field]), atol=1e-13)

    def test_allocation_rejects_bad_support_and_zero_dispersion(self):
        z = self.levels()
        p, s, i = z['spot'], z['physical'], z['inv']
        s0, i0 = np.array([[[10.]]]), np.array([[[4.]]])
        for args in ((p, s, s, s0, i0), (p, s, i*0, s0, i0), (p, s, i, s0, s0),
                     (p, s, i, s0, i0*0), (p, s, i, s, i0), (p*0, s, i, s0, i0),
                     (p, s*0+10, i*.5, s0, i0)):
            with self.assertRaises(ValueError):
                sc.allocation(*args, self.eps)

    def test_published_support_rejects_changed_counts_masks_and_inputs(self):
        record = sc.validate(read(sc.OUT))
        self.assertEqual(list(record['results']), ['R26', 'O114', 'R116'])
        for model in record['results'].values():
            for channel in ('demand', 'material'):
                for row in model['effects'][channel].values():
                    self.assertEqual(row['positive']+row['negative']+row['flat'], 32*28*8)
        wrong = deepcopy(record)
        wrong['results']['O114']['effects']['demand']['q']['positive'] += 1
        with self.assertRaises(ValueError):
            sc.validate(wrong)
        wrong = deepcopy(record)
        wrong['results']['R26']['files'] = {}
        with self.assertRaises(ValueError):
            sc.validate(wrong)
        wrong = deepcopy(record)
        # Preserve each component's sum but break mask-by-mask addition.
        masks = wrong['results']['R116']['parts']['free']['by_mask']
        masks[0] += .01
        masks[1] -= .01
        with self.assertRaises(ValueError):
            sc.validate(wrong)


if __name__ == '__main__':
    unittest.main()
