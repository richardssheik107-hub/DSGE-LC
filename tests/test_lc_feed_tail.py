"""Scalar-ray verification of Section 150. Optional --local ROOT KEY reads one T6 archive."""
import sys
from functools import lru_cache
from itertools import chain, combinations_with_replacement
from math import comb
from pathlib import Path
from types import SimpleNamespace
from unittest import TestCase

import numpy as np

if __name__ == '__main__':
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.lc_evidence import feed_tail as tail
from scripts.lc_evidence.record import digest, require

SIGNS = (2, 4)


@lru_cache(maxsize=12)
def monomials(dim, degree):
    """Order the original raw coefficients without jet digit maps or packed tables."""
    count = comb(dim+degree-1, degree)
    seq = chain.from_iterable(combinations_with_replacement(range(dim), degree))
    idx = np.fromiter(seq, np.uint8, count=count*degree).reshape(count, degree)
    return idx, (idx == dim-1).sum(axis=1)


def ray(m, coords):
    """At unit risk collect coefficients in t along t*coords, split by the original risk exponent."""
    line = np.zeros((26, 7, 7))
    z = np.r_[coords, 1.]
    for n in range(1, 7):
        idx, power = monomials(m.dim, n)
        value = np.ones(len(idx))
        for col in idx.T:
            value *= z[col]
        for start, matrices in [(0, m.real), (24, m.hedges)]:
            if n > len(matrices):
                continue
            for i, row in enumerate(matrices[n-1]):
                weighted = np.bincount(power, weights=value*row, minlength=n+1)
                line[start+i, np.arange(n+1), n-np.arange(n+1)] = weighted
    return line


def reduce_line(line, ratio):
    if not ratio:
        return line.sum(axis=(1, 2)), 1.
    pieces = line[[8, 9, 10], 0].copy()
    pieces[:, 0] += 1.
    require(min(pieces.sum(1)) > 0., 'Nonpositive deterministic consumption')
    denominator = np.convolve(np.convolve(pieces[0], pieces[1]), pieces[2])
    level = np.prod(pieces.sum(1))
    value = line[:, 0].sum(axis=1)
    for k in (2, 4, 6):
        power = np.polynomial.polynomial.polypow(denominator, k-1)
        for i, row in enumerate(line):
            highest = (6 if i < 24 else 5) - k
            if highest >= 0:
                value[i] += np.convolve(power, row[k])[:highest+1].sum()/level**(k-1)
    return value, level


def settled(m, x, ratio):
    """Rebuild every coordinate from physical units after three price substitutions."""
    price = x[16]
    keep = np.r_[0:3, 4:14, 17:len(x)]
    capacity = x[6] + x[9:11]@m.p.ramp_weights
    low = np.inf
    for k in range(4):
        delta = x-m.base
        delta[6] = (capacity-m.k0)*m.k0/capacity
        delta[12:14] += (x[14:16]*(price-x[16]) - m.base[14:16]*(price-m.base[16]))
        z = (delta/m.widths)[keep]
        values, den = reduce_line(ray(m, z), ratio)
        low = min(low, den)
        levels = (1+values[:24])*m.positive_anchor
        position = m.base[14:16]+values[24:]
        previous, price = price, levels[4]
    err = (x[14:16]-m.base[14:16])*(previous-price)
    return levels, np.r_[position, -position.sum()], err, low, z, values


def compare(m, policy, x, ratio):
    """Check full decisions and the separate price path using the same terminal coordinates."""
    y, h, err = policy.adjusted(x)
    with_risk = np.ones((len(x), m.dim))
    raw = np.zeros((len(x), 26))
    expected = np.empty((len(x), 29))
    bounds, seen = [], {}
    for i, point in enumerate(x):
        # Only the collateral shock is absent in the unconstrained control inputs.
        key = np.delete(point, 3).tobytes()
        if key not in seen:
            seen[key] = settled(m, point, ratio)
        levels, positions, cash, den, z, row = seen[key]
        bounds.append(den)
        with_risk[i, :-1], raw[i] = z, row
        expected[i] = np.r_[levels, positions, cash]
    gap = abs(np.column_stack([y, h, err])-expected)
    out = dict(levels=float(gap[:, :24].max()), positions=float(gap[:, 24:27].max()),
               cash=float(gap[:, 27:].max()), settlement=float(abs(err).max()),
               value=float(abs(policy.evaluate(with_risk)-raw).max()),
               price=float(abs(policy.evaluate(with_risk, True)[:, 0]-raw[:, 4]).max()))
    return out, min(bounds)


def sparse():
    """Small unrelated example. Preserve the two settlement dimensions and all 26 outputs."""
    eng = tail.a.fj.engine('same_all_peak_4_joint_direct')
    eng.KEEP = np.r_[0:3, 4:14]
    eng.js.DIM = 14
    eng.BASE = np.r_[8**np.arange(13, dtype=np.int64), 0]
    base = np.zeros(17)
    base[[6, 12, 13, 14, 15, 16]] = [1., -.1, .3, .08, -.05, 1.]
    m = SimpleNamespace(dim=14, nu=26, npositive=24, hslice=slice(14, 16), findex=16,
                        widths=np.linspace(.9, 1.3, 17), base=base, p=SimpleNamespace(ramp_weights=(.45, .8)),
                        c0=SimpleNamespace(spot=1.), k0=1., positive_anchor=np.ones(24))
    m.real = [np.zeros((24, comb(13+i, i))) for i in range(1, 7)]
    m.hedges = [np.zeros((2, comb(13+i, i))) for i in range(1, 6)]
    m.real[0][4, [0, 5, 11, 12]] = [.15, .08, .25, -.31]
    m.real[0][8:11, 0] = [.19, -.12, .05]
    m.real[1][8:11, 0] = [.03, -.005, .002]
    m.real[5][4, -1] = .0008
    m.real[1][4, -1] = .01
    m.real[3][4, -1] = -.004
    m.real[2][9, -1] = 0.  # odd risk powers must vanish
    m.hedges[3][:, -1] = [.01, -.02]
    for degree, k in [(3, 2), (4, 2), (5, 4), (6, 2), (6, 4)]:
        ids, powers = monomials(m.dim, degree)
        loc = np.flatnonzero(powers == k)[0]
        m.real[degree-1][[4, 8, 22, 23], loc] = [.02, .01, -.004, .005]
        if degree <= 5:
            m.hedges[degree-1][:, loc] = [-.08, .09]
    eng.prepare(m)
    return eng, m


class TailRay(TestCase):
    def test_toy_denominator_and_truncation(self):
        line = np.zeros((26, 7, 7))
        line[8, 0, 1] = .1
        line[9, 0, 2] = .2
        line[10, 0, 1] = -.3
        line[4, 6, 0] = .02
        line[4, 4, 2] = .08
        line[24, 4, 1] = .1
        line[24, 2, 3] = .03
        v, d = reduce_line(line, True)
        self.assertAlmostEqual(d, 1.1*1.2*.7)
        self.assertAlmostEqual(v[4], .02/d**5+.08/d**3)
        self.assertAlmostEqual(v[24], .1/d**3+.03/d)
        line[10, 0, 1] = -1.
        with self.assertRaises(ValueError):
            reduce_line(line, True)

    def test_toy_packed_and_three_steps(self):
        e, m = sparse()
        f = tail.make_rule(e, m)
        g = tail.a.prior.pa.qp.frozen_class(e)(m, False)
        x = np.tile(m.base, (3, 1))
        x[:, 0] = [.11, .25, -.22]
        x[:, 6] += [.01, -.05, .12]
        x[:, 9] += [.12, .07, .23]
        x[:, 10] -= .02
        x[:, 12:14] += [.11, -.02]
        x[:, 14:16] += [.04, -.025]
        x[:, 16] += [.10, .003, -.13]
        for rule, ratio in [(f, True), (g, False)]:
            before = tail.tables(rule)
            gap, low = compare(m, rule, x, ratio)
            self.assertGreater(low, 0.)
            # The exaggerated example deliberately has a nonzero third-step error.
            self.assertGreater(gap.pop('settlement'), 1.e-10)
            self.assertLess(max(gap.values()), 2.e-13)
            self.assertEqual(before, tail.tables(rule))
        self.assertEqual(f.tables[-1][4, 0], .0008)
        np.testing.assert_array_equal(f.tables[-1][24:], np.zeros((2, 1)))
        self.assertGreater(abs(f.adjusted(x)[0]-g.adjusted(x)[0]).max(), 1.e-9)
        z = np.zeros((1, m.dim))
        z[0, [0, -1]] = [10., 1.]
        with self.assertRaises(ValueError):
            f.evaluate(z, True)
        m.real[0][0, -1] = 1.e-4
        with self.assertRaises(ValueError):
            tail.make_rule(e, m)

    def test_tapes(self):
        v = dict(tail.tapes())
        self.assertEqual(v['constant'].shape, (16, 96))
        np.testing.assert_array_equal(v['constant'], np.repeat(np.arange(16)[:, None], 96, axis=1))
        np.testing.assert_array_equal(v['turn'][:, :34], v['constant'][:, :34])
        np.testing.assert_array_equal(v['turn'][:, 34:], 15-v['constant'][:, 34:])
        self.assertEqual(v['fresh'].shape, (16, 120))
        np.testing.assert_array_equal(v['fresh'], np.random.default_rng(202612231506).integers(16, size=(16, 120)))


def verify_local(root, key):
    """Always one model per invocation; no validation history or simulation refit."""
    m, wrapper, signature = tail.a.load_policy(key, root/key/'order6.npz', 6)
    # Reuse one engine only for its frozen rule, never for the independent rays.
    eng = wrapper.__init__.__globals__['jets']
    require(len(m.base) == (27 if m.storage else 25) and m.dim == len(m.base)-3, 'Feed shape')
    current = np.tile(m.base, (2, 1))
    current[:, :4] += m.eps[list(SIGNS)]*m.p.shock_scales
    print(key, signature, 'impact signs', SIGNS, flush=True)
    for use_ratio in (False, True):
        policy = tail.make_rule(eng, m) if use_ratio else wrapper(m, False)
        stamp = tail.tables(policy)
        # All branches use the selected rule, including the point generating the successor states.
        after = m.successors(current, policy(current)).reshape(32, m.ns)
        metrics = []
        for states in [current, *np.split(after, 8)]:
            metrics.append(compare(m, policy, states, use_ratio))
        high = {k: max(row[k] for row, _ in metrics) for k in metrics[0][0]}
        low = min(value for _, value in metrics)
        print('R6' if use_ratio else 'T6', '2 current, 32 children', stamp, high, 'denominator_min', low,
              flush=True)
        require(low > 0. and max(high.values()) <= 1.e-12 and stamp == tail.tables(policy), 'Ray check')
    require(signature == digest(root/key/'order6.npz'), 'Frozen source')


if __name__ == '__main__':
    if len(sys.argv) == 4 and sys.argv[1] == '--local':
        verify_local(Path(sys.argv[2]), sys.argv[3])
    else:
        import unittest
        unittest.main()
