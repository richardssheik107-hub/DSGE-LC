"""Cross-check fixed survey weights, not changing cutoffs, pooled samples or population moments.

The continuous bound uses an angle inequality and a log-sum-exp remainder. The grid below
is a diagnostic only. An admissible segment hitting one statistic need not hit the others.
"""
from itertools import product
from math import sqrt
from pathlib import Path
import sys
import unittest

import numpy as np

from scripts.lc_evidence import survey_mix as sm
from scripts.lc_evidence.record import check_hashes, digest, read, require, rows

KINDS = ('concurrent', 'reversal', 'accumulated')
SEEDS = dict(first=202612250001, fresh=202612250003, reference=202612241648)
START = (20, 36, 60, 76, 92)
EPS = 1.e-10
CORNERS = np.array([[0., 0.], [1., 0.], [0., 1.], [1., 1.]])


def centred(x, k):
    moves = np.diff(x, axis=0)
    if k == 'reversal':
        moves = np.diff(moves, axis=0)
    elif k == 'accumulated':
        moves = x[2:]-x[:-2]
    else:
        require(k == 'concurrent', 'Measure')
    return moves - moves.mean(axis=0)


def unit(x):
    length = np.linalg.norm(x, axis=0)
    require(np.min(length) > 1.e-11, 'Degenerate movement')
    return x/length


def lower(stock, k):
    """Compute the bound using chords, a midpoint box and trigonometric addition."""
    log = np.log(stock)
    v = centred(log, k)
    u = unit(v)
    pair = 1 - .5*np.sum((u[:, :, None]-u[:, None, :])**2, axis=0)
    c = max(-1., float(pair.min()))
    axis = u.mean(1)
    low = max(0., (axis @ v).min()/np.linalg.norm(axis)) if np.linalg.norm(axis) > 2.5e-12 else 0.
    # Reweight the four columns by their arithmetic means before taking logs.
    # For log Z in [a,b], the second derivative of log E[Z**s] is a tilted variance,
    # at most (b-a)^2/4. Integrating with weight 1-s gives the /8 Jensen gap.
    L = log - np.log(stock.mean(axis=0))
    width = np.ptp(L, axis=1)**2/8
    mat = centred(np.eye(16), k)
    mid = width/2
    err = np.linalg.norm(abs(mat @ mid) + abs(mat) @ mid)
    ans = -1.
    if c >= 0 and low > err:
        # Nonnegative c lets two convex mixtures inherit the corner cosine via
        # ||sum p v|| <= sum p ||v||. Each error ball then costs asin(err/low).
        r = err/low
        if r < sqrt((1+c)/2):  # angle still below pi
            ans = max(-1., c*(1-2*r*r) - 2*r*sqrt((1-r*r)*(1-c*c)) - EPS)
    return dict(bound=ans, corner=c, norm=low, error=err), pair


def check_interior(stock, k, bound):
    a, b = np.array(list(product(np.linspace(0, 1, 5), repeat=2))).T
    w = np.stack([(1-a)*(1-b), a*(1-b), (1-a)*b, a*b])
    y = stock @ w
    corrected = np.log(y/y.mean(0))
    # The normalized level mixture uses different, still time-invariant, weights.
    p = stock.mean(0)[:, None] * w
    p /= p.sum(0)
    log = np.log(stock/stock.mean(0))
    gap = corrected - log @ p
    require(gap.min() >= -2.e-15 and (gap - np.ptp(log, axis=1)[:, None]**2/8).max() <= 2.e-15,
            'Jensen envelope')
    require(np.linalg.norm(centred(gap, k), axis=0).max() <= bound['error'] + 2.e-14,
            'Transformed remainder')
    u = unit(centred(corrected, k))
    require((u.T @ u).min() >= bound['bound']-1.e-12, 'Interior example breaks the bound')


def witness(stock, k, a, b, target):
    """Keep survey A at corner a, move survey B along one fixed-share segment."""
    u = unit(centred(np.log(stock[:, a]), k))

    def value(t):
        q = (1-t)*stock[:, a] + t*stock[:, b]
        return float(u @ unit(centred(np.log(q), k)))

    require(value(1) < target < value(0), 'Witness bracket')
    lo, hi = 0., 1.
    for _ in range(55):
        mid = (lo+hi)/2
        if value(mid) > target:
            lo = mid
        else:
            hi = mid
    shares = (1-hi)*CORNERS[a] + hi*CORNERS[b]
    require(abs(value(hi)-target) < 1.e-11 and (shares >= 0).all() and (shares <= 1).all(),
            'Fixed-share witness')
    return CORNERS[a].tolist(), shares.tolist()


def published():
    pub = sm.validate(read(sm.OUT))
    cases = read(sm.jc.certificate('ratio'))['cases']
    targets = read(sm.sc.OUT)['filters']
    require(pub['plan']['arms'] == list(SEEDS) and pub['plan']['measures'] == list(KINDS)
            and pub['plan']['levels'] == 16 and pub['plan']['epsilon'] == EPS, 'Experiment')
    require(pub['plan']['advance'] == .25 and pub['plan']['survival'] == .99
            and pub['plan']['vintages'] == [.75, .25], 'Timing')
    require(len(set(pub['sources'])) == 3 and len({c['correction'] for c in cases}) == 1,
            'Three archives, one policy')
    for g, c in zip(SEEDS, cases, strict=True):
        require((c['design'], c['rule'], c['s'], c['label']) == (g, 'ratio', 4, 'separate')
                and c['points'] == 1920 and c['complete'] == 16 and c['failures'] == 0, 'Support')
        require(tuple(sm.jc.ratio.PLAN['starts'][g]) == START, 'Predetermined windows')
    for k, n in zip(KINDS, [240, 240, 238], strict=True):
        total = pub['results'][k]['all']
        require((total['n'], total['positive'], total['excluded'], total['witness'], total['unresolved'])
                == (240, 240, n, 240-n, 0) and total['target'] == targets[k][1], 'Counts and target')
        for g in (*SEEDS, 'all'):
            r = pub['results'][k][g]
            lo, hi = np.array(r['lower']), np.array(r['corner'])
            require(0 < lo.min() and hi.max() <= 1 and (lo <= hi).all()
                    and (np.diff(lo) >= 0).all() and (np.diff(hi) >= 0).all(), 'Extrema')
    return pub, cases


class SurveyMix(unittest.TestCase):
    def test_public(self):
        published()

    def test_formula_and_scaling(self):
        rng = np.random.default_rng(241225)
        base = np.exp(rng.normal(0, .2, 16))
        a, b = rng.uniform(.05, .2, size=(2, 16))
        levels = base[:, None] + np.column_stack([np.zeros(16), a, b, a+b])
        for k in KINDS:
            calc, _ = lower(levels, k)
            check_interior(levels, k, calc)
            for scale in (1, np.array([8., .04, .5, 12.])):
                actual = sm.diameter(levels*scale, k)
                for key, v in calc.items():
                    self.assertAlmostEqual(actual[key], v, 11)
            np.testing.assert_allclose(sm.contrast(k), centred(np.eye(16), k), atol=1.e-14)

    def test_uninformative_cases(self):
        x = np.sin(np.arange(16))
        for k in KINDS:
            for factors in ([1, -1, 1, -1], [1, 5, 12, 20]):
                levels = np.exp(np.outer(x, factors))
                self.assertEqual(sm.diameter(levels, k)['bound'], -1.)
            for levels in (np.zeros((16, 4)), np.ones((16, 4))):
                with self.assertRaises(ValueError):
                    sm.diameter(levels, k)

    def test_moving_weights_not_covered(self):
        t = np.arange(16)
        i = np.exp(.01*np.sin(t))
        corners = i[:, None]*np.array([1., 2., 1.5, 2.5])
        # Two opposite time-varying inclusion rules can defeat the fixed-share conclusion.
        change = (t % 4 < 2).astype(float)
        for k in KINDS:
            self.assertGreater(sm.diameter(corners, k)['bound'], .99)
            u = unit(centred(np.log(i*(1+change)), k))
            v = unit(centred(np.log(i*(2-change)), k))
            self.assertLess(u @ v, -.95)


def levels(root, group, ref):
    """One block at a time. Retain just four positive stocks and the pass flag."""
    folder = root/'ratio_paths'/'s4_separate'/group
    archive = read(folder/'audit.json')
    require(digest(folder/'audit.json') == ref['archive'], 'Path archive')
    meta = archive['meta']
    check_hashes(meta, sm.jc.ratio.FILES)
    require((meta['design'], meta['s'], meta['label']) == (group, 4, 'separate')
            and meta['plan'] == sm.jc.ratio.PLAN and meta['training_rows'] == ref['training']
            and meta['policy'] == ref['policy'] and meta['correction'] == ref['correction'], 'Frozen rule')
    draws = np.random.default_rng(SEEDS[group]).integers(16, size=(16, 119))
    signs = np.vstack((np.arange(16), draws.T))
    stocks = np.empty((120, 16, 4))
    passed = np.zeros((120, 16), bool)
    require(len(archive['blocks']) == 10, 'All months')
    link, prior = None, None
    for t, receipt in zip(range(0, 120, 12), archive['blocks'], strict=True):
        file = folder/f't{t}.npz'
        require(receipt['time'] == t and digest(file) == receipt['sha']
                and read(file.with_suffix('.json')) == dict(receipt, input=meta), 'Signed block')
        at = slice(t, t+12)
        with np.load(file, allow_pickle=False) as d:
            x, c, i = d['state'], d['c'], d['inv']
            np.testing.assert_array_equal(d['sign'], signs[at])
            if link is not None:
                np.testing.assert_array_equal(x[0], link)
                np.testing.assert_allclose(x[0, :, 5], prior, rtol=0, atol=1.e-13)
            link, prior = d['last'], c[-1].copy()
            np.testing.assert_allclose(x[1:, :, 5], c[:-1], rtol=0, atol=1.e-13)
            # Vintage is determined by the order date, independently of ownership.
            new, earlier = 3*c/(16*.99), x[:, :, 5]/(16*.99)
            require(min(i.min(), new.min(), earlier.min()) > 0., 'Positive inventory and orders')
            np.testing.assert_allclose(new+earlier, d['client']+d['earmarked'], rtol=0, atol=1.e-12)
            np.testing.assert_allclose(i+new+earlier, d['physical'], rtol=0, atol=1.e-12)
            stocks[at] = np.stack((i, i+new, i+earlier, d['physical']), axis=-1)
            raw = d['raw']
            require(raw.shape == (12, 16, len(d['labels'])) and np.isfinite(raw).all(), 'Raw residuals')
            peak = abs(raw).max(2)
            np.testing.assert_array_equal(peak, d['peak'])
            passed[at] = (peak <= 1.e-8) & (d['floor'] > 0) & (d['settlement'] <= 1.e-12)
            np.testing.assert_array_equal(passed[at], d['passed'])
            require(peak.max() == receipt['peak'] and int((~passed[at]).sum()) == receipt['failures'],
                    'Block totals')
            del raw
    require(passed.all(), 'No discarded failures')
    return stocks, passed


def local(root, folder):
    root, folder = Path(root), Path(folder)
    pub, cases = published()
    require(read(folder/'audit.json') == pub, 'Local publication differs')
    data = rows(folder/'bounds.csv', pub['local_sha256']['bounds.csv'])
    require(len(data) == 720, 'Three contrasts per path-window')
    sequence = iter(data)
    computed, hit = [], []
    for g, ref in zip(SEEDS, cases, strict=True):
        z, ok = levels(root, g, ref)
        for t, i in product(START, range(16)):
            v = z[t:t+16, i]
            for k in KINDS:
                rec = next(sequence)
                require((rec['group'], int(rec['t']), int(rec['path']), rec['kind']) == (g, t, i, k)
                        and rec['bad'] == str(not ok[t:t+16, i].all()), 'No selection or duplicates')
                estimate, pair = lower(v, k)
                check_interior(v, k, estimate)
                a, b = int(rec['a']), int(rec['b'])
                require(0 <= a < 4 and 0 <= b < 4 and abs(pair[a, b]-pair.min()) < 1.e-12,
                        'Witness pair')
                for field, value in estimate.items():
                    require(abs(float(rec[field])-value) < 2.e-12, f'{g} {t} {i} {k} {field}')
                target = pub['results'][k]['all']['target']
                if estimate['corner'] < target-EPS:
                    require(estimate['norm'] > estimate['error'], 'Continuity along the segment')
                    hit.append((g, t, i, k, *witness(v, k, a, b, target)))
                computed.append((g, k, estimate['bound'], estimate['corner']))
    for g, k in product((*SEEDS, 'all'), KINDS):
        expected = pub['results'][k][g]
        lo, hi = np.array([(a, b) for arm, key, a, b in computed
                           if key == k and (arm == g or g == 'all')]).T
        out, found = lo > expected['target'] + EPS, hi < expected['target'] - EPS
        require(not (out & found).any() and
                [len(lo), (lo > 0).sum(), out.sum(), found.sum(), (~(out | found)).sum()] ==
                [expected[key] for key in ('n', 'positive', 'excluded', 'witness', 'unresolved')],
                'Coverage totals')
        for vec, name in [(lo, 'lower'), (hi, 'corner')]:
            np.testing.assert_allclose([min(vec), np.median(vec), max(vec)], expected[name], rtol=0, atol=2.e-12)
    print('Verified 720 rows, 240 path-windows on 48 histories. Single-statistic examples:', hit)
    return hit


if __name__ == '__main__':
    if sys.argv[1:2] == ['--local']:
        require(len(sys.argv) == 4, 'Use --local ROOT FOLDER')
        local(*map(Path, sys.argv[2:]))
    else:
        unittest.main()
