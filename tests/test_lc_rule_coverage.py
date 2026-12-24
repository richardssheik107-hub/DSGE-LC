"""Portable unit tests and a read-only replay of the 18 old G6 failures.

python -B -X utf8 -W error -m tests.test_lc_rule_coverage --local BASE [OLD ROOT COVERAGE]
The private replay uses neither the public release nor any newly fitted coefficients.
"""
import sys
import unittest
from contextlib import nullcontext
from itertools import chain, combinations_with_replacement
from math import comb
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from scripts.lc_evidence import rule_coverage as rc
from scripts.lc_evidence.record import digest, read, require, rows

jc, rp = rc.jc, rc.rp
STAGES = ['ordinary', 'unprojected', 'ratio_only', 'ratio']
BONDS = [f'E35.bond_euler_WID[{i}]' for i in range(3)] + ['E35.bond_euler_F']
POWERS = [np.array(list(combinations_with_replacement(range(n), d)))
          for d, n in enumerate((16, 12, 9, 6, 4), 1)]


def features(v):
    cols = [np.ones((len(v), 1))]
    for ix in POWERS:
        cols.append(np.prod(v[:, ix], axis=2))
    return np.hstack(cols)


def qr_score(training, query):
    q, r = np.linalg.qr(features(training))
    score = np.linalg.solve(r.T, features(query).T)
    return (q**2).sum(1).max(), (score**2).sum(0)


def summary(rec):
    rc.validate(rec)
    orig = rec['original']
    require((orig['paths'], orig['through60'], orig['complete'], orig['failures'], orig['first'])
            == (16, 16, 15, 18, 72), 'Original path sample')
    all_rows, bad, other = rec['scope']
    require((all_rows['above'], bad['above'], other['above']) == (167, 18, 149), 'Leverage counts')
    require(bad['raw'] == [0]*10 + [18]*3 + [0]*10 and bad['projected'] == [18] + [0]*15,
            'Failure coordinates')
    require(rec['exceeded'] == {BONDS[1]: 10, BONDS[3]: 13, 'raw_reduced': 18}, 'Bond failures')
    require([a['name'] for a in rec['probes']] == STAGES, 'Rules')
    for a, n in zip(rec['probes'], [18, 18, 0, 0], strict=True):
        require(a['count'] == 18 and a['failures'] == n and a['min_slack'] > 0
                and (a['peak'] > 1.e-8) == (n > 0), 'Original-state replay')


class TestRuleCoverage(unittest.TestCase):
    def test_leverage_against_qr(self):
        rng = np.random.default_rng(42061)
        x, v = rng.normal(size=(720, 16)), rng.normal(size=(25, 16))
        p = np.eye(16)[:, ::-1]
        ref, query = qr_score(x @ p, v @ p)
        peak, result = rc.leverage(x, v, p)
        self.assertAlmostEqual(peak, ref, 11)
        np.testing.assert_allclose(result, query, rtol=1.e-10, atol=1.e-11)
        with self.assertRaisesRegex(ValueError, 'Rank'):
            rc.leverage(np.zeros_like(x), v, p)

    def test_isolated_driver_and_frozen_signs(self):
        old = jc.paths
        engine = jc.ratio.driver()
        self.assertIs(engine.jp.load, rp.load)
        self.assertEqual(engine.jp.PLAN['seed'], rp.fp.PLAN['seed'])
        self.assertIs(old.jp, rp.jp)
        self.assertIs(engine.run.__globals__['jp'].load, rp.load)
        self.assertNotIn('fresh', old.DESIGNS)
        for key, seed in [('first', 202612250001), ('long', 202612250002),
                          ('fresh', 202612250003), ('reference', 202612241648)]:
            n, t = (32, 240) if key == 'long' else (16, 120)
            expected = np.random.default_rng(seed).integers(16, size=(n, t-1))
            tape = engine.tape(key)
            np.testing.assert_array_equal(tape[:, 0], np.arange(n) % 16)
            np.testing.assert_array_equal(tape[:, 1:], expected)
            self.assertNotEqual(seed, rp.fp.PLAN['seed'])
            self.assertNotEqual(engine.location(Path('.'), 4, 'separate', key),
                                old.location(Path('.'), 4, 'separate', key))

    def test_frozen_ratio_wrapper(self):
        class Ratio:
            calls = 0

            def __init__(self):
                Ratio.calls += 1
                self.scale = 2.

            def evaluate(self, z, only_price=False):
                a = self.scale * z[:, :1] + np.arange(26)
                return a[:, 4:5].copy() if only_price else a

        raw = Ratio()
        rng = np.random.default_rng(441)
        z = rng.normal(size=(3, 24))
        p, b = rng.normal(size=(23, 16)) / 6., rng.normal(size=(442, 24))
        rec = dict(plan=rp.PLAN, policy='a', ratio='b', sample='c', correction='c', s=4, label='separate')
        loaded = (None, SimpleNamespace(npositive=24), raw, 'a')
        with patch.object(rp, 'series', return_value=loaded), patch.object(rp, 'check_hashes'), \
             patch.object(rp, 'read', return_value=rec), patch.object(rp.ft, 'tables', return_value='b'), \
             patch.object(rp, 'digest', return_value='c'), \
             patch.object(np, 'load', return_value=nullcontext(dict(proj=p, beta=b))):
            _, frozen, _ = rp.load(None, None, Path('.'), 4, 'separate')
            rec['ratio'] = 'wrong'
            with self.assertRaisesRegex(ValueError, 'Frozen ratio'):
                rp.load(None, None, Path('.'), 4, 'separate')
        self.assertEqual(Ratio.calls, 1)
        self.assertFalse(p.flags.writeable or b.flags.writeable)
        expected = raw.evaluate(z)
        expected[:, :24] += features(z[:, :-1] @ p) @ b
        np.testing.assert_allclose(frozen.evaluate(z), expected, rtol=0, atol=1.e-12)
        np.testing.assert_allclose(frozen.evaluate(z, True), expected[:, 4:5], rtol=0, atol=1.e-12)

    def test_public_record(self):
        summary(read(rc.OUT))


def coords(m, x, price):
    # Actual settlement net of the steady forward portfolio. No use of feed_points.coordinates.
    d = x - m.base
    cap = x[:, 6] + x[:, 9:11] @ m.p.ramp_weights
    d[:, 6] = m.k0 * (cap - m.k0) / cap
    d[:, 12:14] += (x[:, 14:16] * (price-x[:, 16])[:, None]
                    - m.base[14:16] * (price-m.base[16])[:, None])
    return (d / m.widths)[:, np.r_[0:3, 4:14, 17:27]]


def initial(m, signs):
    start = np.tile(m.base, (len(signs), 1))
    start[:, :4] += m.p.shock_scales * m.eps[signs]
    return start


def independent(m, f, x, ratio, correction=None):
    """Use only the unprojected coefficient tables. Reconstruct both dates including settlement."""
    ratio_class = type(f).__base__
    raw = ratio_class if ratio else ratio_class.__base__
    price = x[:, 16]
    for step in range(4):
        v = coords(m, x, price)
        z = np.column_stack((v, np.ones(len(x))))
        values = np.vstack([raw.evaluate(f, z[j:j+16], step < 3) for j in range(0, len(x), 16)])
        if correction is not None:
            p, b = correction
            extra = features(v @ p) @ b
            if step < 3:
                values += extra[:, 4:5]
            else:
                values[:, :24] += extra
        if step < 3:
            price = m.c0.spot * (1 + values[:, 0])
    levels = m.positive_anchor * (1 + values[:, :24])
    h = m.base[14:16] + values[:, 24:]
    out = m.recover(x, levels, np.column_stack((h, -h.sum(1))))
    err = (price-levels[:, 4])[:, None] * (x[:, 14:16]-m.base[14:16])
    out['settlement_error'] = abs(err).max(1)
    require(out['settlement_error'].max() <= 1.e-12, 'Settlement')
    return out


def bonds(m, a, b):
    c = b['consumption'].reshape(-1, 16, 4)
    return a['bond_price'][:, None] - m.p.beta * ((a['consumption'][:, None] / c)**m.p.gamma).mean(1)


def correction(folder):
    with np.load(folder/'rule.npz', allow_pickle=False) as pack:
        return pack['proj'], pack['beta']


def raw_ray(m, f, point):
    """Evaluate one ray of the stored coefficients without either prepared table."""
    ray = np.zeros((26, 7, 7))
    for d in range(1, 7):
        terms = combinations_with_replacement(range(24), d)
        idx = np.fromiter(chain.from_iterable(terms), np.uint8, count=d*comb(23+d, d)).reshape(-1, d)
        risk = (idx == 23).sum(1)
        monomials = np.prod(point[idx], axis=1)
        for k in range(0, d+1, 2):
            v = monomials * (risk == k)
            ray[:24, k, d-k] = m.real[d-1] @ v
            if d <= 5:
                ray[24:, k, d-k] = m.hedges[d-1] @ v
    r6 = type(f).__base__
    t6 = r6.__base__
    np.testing.assert_allclose(t6.evaluate(f, point[None])[0], ray.sum((1, 2)), atol=1.e-13, rtol=0)
    den = np.ones(1)
    for i in [8, 9, 10]:
        c = ray[i, 0].copy()
        c[0] += 1
        require(c.sum() > 0, 'Ratio domain')
        den = np.convolve(den, c)
    result = ray[:, 0].sum(1)
    for k in [2, 4, 6]:
        power = np.ones(1)
        for _ in range(k-1):
            power = np.convolve(power, den)
        for i in range(26):
            width = (7 if i < 24 else 6) - k
            result[i] += np.convolve(ray[i, k], power)[:width].sum()/power.sum()
    np.testing.assert_allclose(r6.evaluate(f, point[None])[0], result, atol=1.e-13, rtol=0)


def training(m, f, folder, p):
    """Initial wealth, antithetic tapes and one post-burn R6 training row with its 16 successors."""
    with np.load(folder/'training.npz', allow_pickle=False) as tr:
        tape, states = tr['tape'], tr['states']
        prefix = np.random.default_rng(202612235171).integers(0, 16, size=(32, 96))
        np.testing.assert_array_equal(tape, np.vstack([prefix, 15-prefix]))
        np.testing.assert_array_equal(states[:64], initial(m, tape[:, 0]))
        u = tr['now'][512:] @ p
        require(u.shape == (5632, 16), 'Burn-in and design')
        np.testing.assert_allclose(u.T @ u / len(u), np.eye(16), atol=1.e-8, rtol=0)
        k = 37*64 + 6
        x = states[k:k+1]
        a = independent(m, f, x, True)
        y = m.successors(x, a)[0]
        np.testing.assert_allclose(y[tape[6, 38]], states[k+64], atol=2.e-14, rtol=0)
        child = independent(m, f, y, True)
        np.testing.assert_allclose(coords(m, x, a['spot'])[0], tr['now'][k], atol=1.e-12, rtol=0)
        np.testing.assert_allclose(coords(m, y, child['spot']), np.repeat(tr['after'][k], 2, axis=0),
                                   atol=1.e-12, rtol=0)
        groups = {key: v[None] for key, v in child.items()}
        r = m.conditions(x, a, groups, True)
        np.testing.assert_allclose(r.ravel(), tr['errors'][k], atol=1.e-12, rtol=0)


def start_check(base, old, root, m, f, info):
    """Check the ratio run's anchor and transition to month 1 against its own saved tape."""
    record, block, _ = jc.unpack(root, 4, 'separate', 'first', 'ratio')
    jc.provenance(base, old, root, record)
    for key in ('policy', 'ratio', 'correction'):
        require(record[key] == info[key], key)
    require(record['training'] == info['sample'], 'Correct training set')
    x = initial(m, np.arange(16))
    np.testing.assert_array_equal(x, block['state'][:, 0])
    for t in [0, 1]:
        result = f(x)
        for key in ('spot', 'forward', 'h', 'inv', 'q', 'consumption'):
            np.testing.assert_allclose(result[key], block[key][:, t], atol=1.e-13, rtol=0)
        x = m.successors(x, result)[np.arange(16), block['sign'][:, t+1]]
        np.testing.assert_allclose(x, block['state'][:, t+1], atol=1.e-13, rtol=0)


def local(base, old, root, audit):
    rec = read(audit/'audit.json')
    summary(rec)
    panel, replay = [rows(audit/key, rec['local_sha256'][key]) for key in ('leverage.csv', 'recheck.csv')]
    original, z, events = jc.unpack(root, 4, 'separate', 'first', 'ordinary')
    jc.provenance(base, old, root, original)
    require(original == rec['original'] and len(events) == 18 and {r['path'] for r in events} == {11},
            'Old path and archive')
    bad = (~z['passed']).ravel()
    require([(int(r['i']), int(r['t'])) for r in panel] == [divmod(j, 120) for j in range(1920)],
            'No reordered or missing points')
    np.testing.assert_array_equal([r['failed'] == 'True' for r in panel], bad)
    require([(r['name'], int(r['j'])) for r in replay] == [(s, i) for s in STAGES for i in range(18)],
            'No duplicate or missing probe')
    folder = rp.location(root, 4, 'separate')
    require(digest(folder/'metadata.json') == rec['ratio_metadata'], 'Ratio metadata')
    engine = jc.ratio.driver()
    m, f, info = engine.jp.load(base, old, root, 4, 'separate')
    require(info['policy'] == original['policy'] and info['correction'] != original['correction']
            and info['sample'] != original['training'] and info['conversion'] == f.meta,
            'One T6 file and separately trained projection')
    np.testing.assert_array_equal(z['state'][:, 0], initial(m, np.arange(16)))
    np.testing.assert_array_equal(m.prob, np.full(16, 1/16))
    g6 = correction(rp.jp.sp.paths(base, old, 4, 6)[1])
    new = correction(folder)
    training(m, f, folder, new[0])
    start_check(base, old, root, m, f, info)
    src = base/'夜间推进_20261223/原料投影输入'/rp.jp.ja.sr.REFERENCE/'projection.npz'
    require(digest(src) == original['training'], 'Old training signature')
    with np.load(src, allow_pickle=False) as tr:
        u = tr['now'][512:]
    points = z['state'].reshape(-1, 27)
    v = coords(m, points, z['spot'].ravel())
    high, score = qr_score(u @ g6[0], v @ g6[0])
    np.testing.assert_allclose(high, rec['training_peak'], atol=1.e-11, rtol=0)
    np.testing.assert_allclose(score, [float(r['score']) for r in panel], rtol=1.e-8, atol=1.e-10)
    outside = (v < u.min(0)) | (v > u.max(0))
    np.testing.assert_array_equal(outside[bad].sum(0), rec['scope'][1]['raw'])
    x = points[bad]
    for k, (name, adj) in enumerate(zip(STAGES, [g6, None, None, new], strict=True)):
        a = independent(m, f, x, k >= 2, adj)
        y = m.successors(x, a)
        child = independent(m, f, y.reshape(-1, 27), k >= 2, adj)
        checks = list(engine.audit.check(m, x, a, y, child))
        observed = np.array([[r['raw'][key] for key in BONDS] for r in checks])
        np.testing.assert_allclose(bonds(m, a, child), observed, atol=1.e-14, rtol=0)
        actual = np.array([[r[key] for key in ('peak', 'floor', 'settlement')] for r in checks])
        expected = np.array([[float(r[key]) for key in ('peak', 'floor', 'settlement')]
                             for r in replay if r['name'] == name])
        np.testing.assert_allclose(actual, expected, atol=1.e-13, rtol=0)
        require(sum(not jc.st.rep.passes(r) for r in checks) == rec['probes'][k]['failures'], name)
        if name == 'ordinary':
            np.testing.assert_allclose(actual[:, 0], z['peak'].ravel()[bad], atol=1.e-13, rtol=0)
        print(name, len(checks), float(actual[:, 0].max()), flush=True)

    # Audit the actual loader and verify the prices used by all 18*16 successor decisions.
    raw_ray(m, f, np.r_[coords(m, x, a['spot'])[0], 1.])
    raw_ray(m, f, np.r_[coords(m, y.reshape(-1, 27), child['spot'])[6], 1.])
    calls = []

    def observe(state):
        result = f(state)
        calls.append((state, result))
        return result

    _, nxt, reports = engine.audit.evaluate(m, observe, x)
    require(len(calls) == 2 and len(reports) == 18, 'One frozen evaluator for both dates')
    np.testing.assert_allclose(y, nxt, atol=1.e-13, rtol=0)
    for (state, result), ref_state, target in zip(calls, (x, y.reshape(-1, 27)), (a, child), strict=True):
        np.testing.assert_allclose(state, ref_state, atol=1.e-13, rtol=0)
        for key in ('spot', 'forward', 'q', 'inv', 'consumption', 'h', 'next_bonds', 'settlement_error'):
            np.testing.assert_allclose(result[key], target[key], atol=1.e-13, rtol=0)
    np.testing.assert_allclose([r['peak'] for r in reports], actual[:, 0], atol=1.e-13, rtol=0)
    fallback = independent(m, f, y[0], True)
    mixed = bonds(m, {key: val[:1] for key, val in a.items()}, fallback)
    gap = abs(mixed-observed[:1]).max()
    require(gap > 1.e-12, 'Unprojected continuation must be detectable')
    require(rp.ft.tables(f) == info['ratio'], 'No table mutation')
    print('Verified 1,920 scores, 18 states, 288 successors per rule. Mixed continuation gap', float(gap))


if __name__ == '__main__':
    if sys.argv[1:2] == ['--local']:
        args = list(map(Path, sys.argv[2:]))
        if len(args) == 1:
            home = args[0]
            night = home/'改期与市场_20261225'
            args += [home/'库存与交货核验_20261224/G6A', night/'交互A', night/'财富覆盖B']
        require(len(args) == 4, 'Use --local BASE [OLD ROOT COVERAGE]')
        local(*args)
    else:
        unittest.main()
