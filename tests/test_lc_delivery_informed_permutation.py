"""Public artificial tests for the #549 paired-permutation counterexample."""
from fractions import Fraction as F
from itertools import permutations
import unittest

from scripts.lc_evidence import delivery_informed_permutation as p


def add(base, delta):
    return [(x+a, y+b) for (x, y), (a, b) in zip(base, delta, strict=True)]


def brute(base, delta):
    def moment(pairs):
        pairs = [(F(x), F(y)) for x, y in pairs]
        x, y = zip(*pairs, strict=True)
        n = len(pairs)
        return F(sum((n*a-sum(x))*(n*b-sum(y)) for a, b in pairs), n**3)
    return [moment(add(base, perm)) for perm in permutations(delta)]


class PermutationTests(unittest.TestCase):
    def test_paired_increment_negative_even_after_every_relabelling(self):
        b = [(i, i) for i in range(4)]
        d = [(-3*i, 3*i) for i in range(4)]
        result = p.bounds(b, add(b, d))
        values = brute(b, d)
        self.assertEqual(result['observed'], values[0])
        self.assertLessEqual(max(values), result['sorted_upper'])
        self.assertLess(result['cauchy_upper'], 0)
        # The separate cross-term maxima need not occur together.
        self.assertLess(max(values), result['sorted_upper'])
        # Unpairing the two coordinates destroys the guarantee.
        self.assertGreater(p.bounds(b, add(b, [(-3*i, 9-3*i) for i in range(4)]))['observed'], 0)

    def test_negative_observed_sign_can_also_be_alignment_specific(self):
        b = [(i, i) for i in range(5)]
        d = [(-2*i, 0) for i in range(5)]
        result = p.bounds(b, add(b, d))
        self.assertLess(result['observed'], 0)
        self.assertGreater(max(brute(b, d)), 0)
        self.assertGreater(result['sorted_upper'], 0)

    def test_exact_bounds_and_ties(self):
        b = [(1., -1.), (.25, .5), (-2., .5), (0., -3.)]
        d = [(1., .5), (3., .5), (3., 2.), (1., -.25)]
        result = p.bounds(b, add(b, d))
        self.assertLessEqual(max(brute(b, d)), result['sorted_upper'])
        self.assertLess(result['sorted_upper'], result['cauchy_upper'])
        self.assertEqual(p.sign(p.EPS), 'zero')
        self.assertEqual(p.sign(-p.EPS*2), 'negative')
        self.assertEqual(p.sqrt_upper(F(0)), 0)
        for q in (F(4), F(2, 3), F(1, 10**115)):
            value = p.sqrt_upper(q)
            self.assertGreaterEqual(value**2, q)
            self.assertLess((value-F(1, 2**p.P['root_bits']))**2, q)

    def test_bad_pairing_is_rejected(self):
        for bad in ([], [(0, 1)], [(0, 1), (2, 3, 4)], [(0, 1), (2, float('nan'))]):
            with self.assertRaises(ValueError):
                p.bounds([(1, 2), (3, 4)], bad)

    def test_release_cannot_include_the_shorter_window_or_exact_values(self):
        values = p.bounds([(0, 0), (1, 1)], [(0, 0), (-2, 4)])
        values.update(within=F(4), total=F(3))
        full = dict(n=22, exact={k: str(v) for k, v in values.items()})
        cases = {key: dict(full=full, ordinary={'secret': .123}) for key in p.RULES}
        out = p.public(dict(id=549, cases=cases))
        self.assertEqual(out['certified_negative'], 4)
        self.assertEqual(set(out), {'id', 'groups', 'targets', 'certified_negative', 'cauchy_negative'})
        for row in out['groups'].values():
            self.assertEqual(set(row), {'base', 'increment', 'within', 'total', 'observed',
                                        'sorted_upper', 'cauchy_upper'})
            self.assertTrue(set(row.values()) <= {'negative', 'positive', 'zero'})
        full['n'] = 21
        with self.assertRaises(ValueError):
            p.public(dict(id=549, cases=cases))
