"""Independent check of projections of month-end signals onto quote-time information.

Only the quote's information set changes. This neither recomputes a new equilibrium nor
identifies a market release date. The two innovation components are orthogonal, with
constant covariances across dates. No intertemporal cross-covariance is introduced.
"""
from itertools import product
from pathlib import Path
import sys
import unittest

import numpy as np
from scipy.linalg import eigh

from scripts.lc_evidence import within_month as wm
from scripts.lc_evidence.record import digest, read, require, rows
from tests import test_lc_moment_span as ref

W = np.array([0., 0., -6., 4., 6., 0., 0., 0., 2., 1., 0., 0., 0.])
TIMES = ['all_early', 'half', 'all_late', 'unrestricted']
BLOCKS = ['quotes', 'goods', 'dynamic']
SHARES = [0., .25, .5, .75, 1.]


def signals(h, start, late):
    """Project spot and future first, then form price changes and the log basis."""
    dates = np.arange(start, start+22)
    lags = dates[:, None] - np.arange(start+22)
    path = h[lags.clip(min=0)] * (lags >= 0)[:, :, None, None]
    p, q, inv, b = path.transpose(2, 0, 1, 3)
    observed = (lags >= int(late))[:, :, None]
    spot = p*observed
    forward = (p+b)*observed
    # In particular, the change next month includes the newly observed news. Delaying
    # the entire IRF, or deleting just its first growth rate, would change this.
    return np.stack([np.diff(x, axis=0) for x in (spot, q, inv)] + [(forward-spot)[1:]], axis=2)


def matrices(panel):
    out = []
    for k, (u, v) in enumerate(ref.PAIRS):
        lag = int(k >= 9)
        a, b = panel[:21-lag, :, u], panel[lag:, :, v]
        center = np.eye(len(a)) - 1/len(a)
        g = np.einsum('tij,til->jl', a, np.einsum('st,til->sil', center, b))/(len(a)-1)
        out.append((g+g.T)/2)
    return np.array(out)


def public():
    rec = wm.validate(read(wm.OUT))
    plan = rec['plan']
    require(plan['shares'] == SHARES and plan['starts'] == ref.STARTS and plan['terms'] == ref.NAMES,
            'Timing design')
    simple = wm.sc.validate(read(wm.sc.OUT))
    require(rec['old'] == simple['inputs'] and simple['plan']['coefficients'] == W.tolist(), 'Contrast')
    previous = ref.signed_record()
    base_cases = {(r['market'], r['block']):r for r in previous['cases'] if r['mode'] == 'any'}
    for case, key in zip(rec['cases'], product(TIMES, ref.SIZES, BLOCKS), strict=True):
        t, sample, block = key
        require((case['timing'], case['market'], case['block']) == key, 'Duplicated or missing case')
        require(len(case['weight']) == ref.WIDTH[block] and np.linalg.norm(case['weight'], 1) <= 1+1.e-12
                and 0 <= case['iteration'] <= case['iterations'] <= 36 and case['lower'] >= 0
                and (case['iteration'] == 0) == (case['lower'] == 0), 'Weight and best checked cut')
        if t == 'all_early':
            require(abs(case['lower']-base_cases[sample, block]['lower']) < 1.e-10, 'Old baseline')
    require(rec['simple']['index'] == 76 and abs(rec['simple']['share']-.22088467423875485) < 1.e-11,
            'First simple-contrast crossing')
    return rec, simple


def threshold(both, ceiling):
    """At fixed common mix, find the zero of (1-a)D_early + a D_late."""
    cost = np.einsum('j,ntjab->ntab', W, both)
    d = cost - ceiling*both[:, :, 0]
    require(np.linalg.eigvalsh(d[:, 0]).min() > 0., 'Early strict separation')
    # With early cost normalized to 1 in each direction, the least late cost is
    # lambda_min. The critical share is 1/(1-lambda_min) only when lambda_min <= 0.
    losses = [eigh(late, early) for early, late in d]
    ratios = [1/(1-s[0]) if s[0] <= 0 else np.inf for s, _ in losses]
    j = int(np.argmin(ratios))
    a = ratios[j]
    if not np.isfinite(a):
        return None, None, None
    v = losses[j][1][:, 0]
    ray = v @ d[j] @ v
    require(abs(ray[0]*(1-a)+ray[1]*a) < 1.e-11, 'Attaining rank-one direction')
    for b, positive in [(a-1.e-7, True), (a+1.e-7, False)]:
        change = (1-b)*d[:, 0]+b*d[:, 1]
        require((np.linalg.eigvalsh(change).min() > 0) == positive, 'Threshold sides')
    trace = np.trace(d, axis1=-2, axis2=-1)
    fixed = [(x/(x-y), i) for i, (x, y) in enumerate(trace) if y <= 0.]
    return j, a, min(fixed, default=None)


def check_simple(both, markets, record, earlier):
    ceiling = (markets['envelope'] @ W).max()
    for tag, y in markets.items():
        scores = y @ W
        np.testing.assert_allclose([scores.min(), scores.max()], earlier['scores'][tag], atol=1.e-11, rtol=0)
    j, a, fixed = threshold(both, ceiling)
    require(j == record['index'] and abs(a-record['share']) < 1.e-10, 'Critical share')
    for s, row in zip(SHARES, record['grid'], strict=True):
        g = both[:, 0]*(1-s) + both[:, 1]*s
        low = ref.lower(g, W[1:], 'any')
        independent = np.trace(g, axis1=2, axis2=3)
        native = (independent @ W)/independent[:, 0]
        require(row['after'] == s and row['n_any'] == int(sum(low <= ceiling))
                and row['n_native'] == int(sum(native <= ceiling)), 'Share grid counts')
        np.testing.assert_allclose([low.min(), native.min()], [row['min_any'], row['min_native']],
                                   atol=2.e-10, rtol=0)
    # This extra identity-covariance diagnostic is not an estimate of news timing.
    require(fixed[1] == 20 and abs(fixed[0]-.43825258145025403) < 1.e-10, 'Native crossing')
    print('Simple contrast:', float(a), 'index', j, 'native', float(fixed[0]), 'index', fixed[1])


def scores(both, markets, rec, trace):
    switch = dict(all_early=both[:, 0], all_late=both[:, 1], half=both.mean(1))
    pos = 0
    for step in rec['cases']:
        t, market, block = key = tuple(step[k] for k in ('timing', 'market', 'block'))
        w = np.array(step['weight'])
        hi = (markets[market][:, 1:len(w)+1] @ w).max()
        if t == 'unrestricted':
            # Separate PSD components contribute additively. For each design, the
            # lower ratio is attained by putting all variance in one component.
            left = ref.lower(both[:, 0], w, 'any')
            right = ref.lower(both[:, 1], w, 'any')
            lo = np.minimum(left, right).min()
        else:
            lo = ref.lower(switch[t], w, 'any').min()
        np.testing.assert_allclose([lo, hi, lo-hi], [step[k] for k in ('sim', 'emp', 'lower')],
                                   atol=2.e-10, rtol=0)
        require((lo-hi > 1.e-7) == step['separated'], 'Separation flag')
        group = trace[pos:pos+step['iterations']]
        pos += step['iterations']
        require(len(group) == step['iterations'] and all(
            (r['timing'], r['market'], r['block'], int(r['iteration'])) == (*key, i)
            for i, r in enumerate(group, 1)), 'Cut trial identity')
        cuts = [0.] + [float(r['checked']) for r in group]
        require(np.argmax(cuts) == step['iteration'] and abs(max(cuts)-(lo-hi)) < 2.e-10,
                'Use checked bound, not the linear program objective')
        if key == ('unrestricted', 'envelope', 'dynamic'):
            print('Unrestricted dynamic model, market and gap:', float(lo), float(hi), float(lo-hi))
    require(pos == len(trace), 'Trace length')


class WithinMonth(unittest.TestCase):
    def test_portable(self):
        rec, _ = public()
        case = rec['cases'][-1]
        self.assertTrue(case['separated'])
        self.assertAlmostEqual(case['lower'], .021854207089367424, 10)

    def test_arrival_not_shifted_state(self):
        h = np.random.default_rng(2400254).normal(size=(35, 4, 3))
        h[:-1, 3] = h[1:, 0]-h[:-1, 0]
        original = h.copy()
        first, last = wm.pair(h, 13)
        np.testing.assert_array_equal(h, original)
        early, late = [signals(h, 13, mode) for mode in (False, True)]
        np.testing.assert_array_equal(early[:, :, 1:3], late[:, :, 1:3])
        for i in range(21):
            date = 14+i
            np.testing.assert_array_equal(late[i, date, [0, 3]], 0.)
            np.testing.assert_array_equal(late[i, date-1, 0], h[1, 0])
            np.testing.assert_allclose(late[i, date-1, 3], h[1, 3], rtol=0, atol=1.e-14)
            np.testing.assert_array_equal(late[i, :date-1], early[i, :date-1])
        for z, g in [(early, first), (late, last)]:
            np.testing.assert_allclose(matrices(z), g, rtol=0, atol=1.e-11)

    def test_sharp_and_absent_crossings(self):
        both = np.zeros((1, 2, 13, 3, 3))
        both[:, :, 0] = np.eye(3)
        both[:, 0, 3] = np.diag([4., 2., 3.])/4
        both[:, 1, 3] = np.diag([.5, .25, 1.5])/4
        self.assertAlmostEqual(threshold(both, 1.)[1], 4/7, 13)
        self.assertAlmostEqual(wm.compare(both, 1.)['share'], 4/7, 13)
        both[:, 1] = both[:, 0]
        self.assertIsNone(threshold(both, 1.)[1])
        self.assertIsNone(wm.compare(both, 1.)['share'])


def local(night):
    night = Path(night)
    folder = night/'月内观察A'
    previous = night/'矩约束B/operators.npz'
    file = folder/'before_after.npz'
    rec, simple = public()
    require(read(folder/'audit.json') == rec and digest(file) == rec['new']
            and digest(previous) == rec['old'], 'Private archives')
    trace = rows(folder/'trace.csv', rec['local_sha256']['trace.csv'])
    with np.load(previous, allow_pickle=False) as d, np.load(file, allow_pickle=False) as f:
        both = f['both']
        require(both.shape == (96, 2, 13, 3, 3) and np.isfinite(both).all(), 'Support')
        np.testing.assert_allclose(both[:, 0], d['raw'], atol=1.e-14, rtol=0.)
        np.testing.assert_array_equal(both, both.swapaxes(-1, -2))
        markets = {k: d[k] for k in ref.SIZES}
    require(np.linalg.eigvalsh(both[:, :, 0]).min() > 0., 'Positive price variance')
    invariant = [1, 7, 9, 11]
    np.testing.assert_array_equal(both[:, 0, invariant], both[:, 1, invariant])
    check_simple(both, markets, rec['simple'], simple)
    scores(both, markets, rec, trace)
    # Reuse the previous test's full coordinates and actual recovery of physical units.
    # Only the anchors are read from order2.npz. No high-order policy or search is run.
    rebuilt = []
    for s, label in ref.VARIANTS:
        for h in ref.physical(night.parent, night, s, label):
            for start in ref.STARTS:
                rebuilt.append([matrices(signals(h, start, late)) for late in (False, True)])
    models = np.stack(rebuilt)
    observed = ref.empirical(ref.panels(night.parent, night))
    for tag in markets:
        np.testing.assert_allclose(observed[tag], markets[tag], atol=2.e-11, rtol=0)
    np.testing.assert_allclose(models, both, atol=1.e-16, rtol=1.e-10)
    check_simple(models, observed, rec['simple'], simple)
    scores(models, observed, rec, trace)
    print('Checked 192 maps and 36 contrasts. Maximum matrix gap', float(abs(models-both).max()))


if __name__ == '__main__':
    if sys.argv[1:2] == ['--local']:
        require(len(sys.argv) == 3, 'Use --local NIGHT')
        local(Path(sys.argv[2]))
    else:
        unittest.main()
