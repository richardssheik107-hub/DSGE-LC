"""Independent high-stock validation. No fitting or result selection.

--local BASE TRIAL SRC PREFIX verifies every archived raw row without loading a policy.
--replay BASE TRIAL SRC PREFIX also reconstructs the tree and every path from disk.
PREFIX is a file-name prefix, e.g. 高库存追踪A, with no separator before the cohort.
"""
import gzip
import hashlib
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

from scripts.lc_evidence import ratio_bridge as rb
from scripts.lc_evidence.record import VERIFY, check_hashes, read, require
from tests import test_lc_long_rule as old
from tests.test_lc_high_read import euler, near

OUT = VERIFY / 'lc_evidence_ratio_bridge_20261225.json'
GROUPS = (*old.GROUPS, 'unseen')
DAYS = [str(t) for t in range(3, 120)]
ROOT = '续期联合_20261223'
PREVIOUS = '库存与交货核验_20261224/G6A'


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024**2), b''):
            h.update(block)
    return h.hexdigest()


def tape(key):
    if key == 'unseen':
        return np.random.default_rng(202612250004).integers(16, size=(16, 120))
    return old.innovations(key)


def verify(key, rec):
    check_hashes(rec, rb.FILES)
    require(key in GROUPS and rec['group'] == key and rec['plan'] == rb.PLAN, 'Cohort')
    np.testing.assert_array_equal(rec['tape'], tape(key))
    require(all(len(bytes.fromhex(rec[k])) == 32 for k in ['nodes', 'fit']), 'Archive digests')
    require(('tree' in rec) == (key == 'additional'), 'Only additional records the opening')
    if key == 'additional':
        require(list(rec['tree']) == list('01234'), 'Opening support')
        for t, n in enumerate(old.OPENING):
            old.group_stats(rec['tree'][str(t)], n)
    first = rec['first']
    require(len(first) == 16 and all(t is None or t in range(3, 120) for t in first), 'First dates')
    require(rec['complete'] == first.count(None) and
            rec['first60'] == sum(t is None or t >= 60 for t in first), 'Path counts')
    require(list(rec['dated']) == DAYS, 'Date order')
    for day, s in rec['dated'].items():
        old.group_stats(s, 16)
        t = int(day)
        require(first.count(t) <= s['bad'] <= sum(j is not None and j <= t for j in first),
                'First-failure consistency')
    return rec


def files(base, trial, src):
    """Check all 18 correction layers, the frozen exit and the original 17 predictors."""
    parent = base / ROOT / '过渡A'
    terminal = rb.rp.location(trial, 4, 'separate')
    fit = read(src/'fit.json')
    check_hashes(fit, rb.FILES)
    require(fit['plan'] == rb.PLAN and fit['rule'] == sha(src/'bridge.npz'), 'High-stock fit')
    info = read(terminal/'metadata.json')
    check_hashes(info, rb.rp.FILES)
    series, _ = rb.rp.jp.sp.paths(base, base/PREVIOUS, 4, 6)
    require(info['plan'] == rb.rp.PLAN and (info['s'], info['label']) == (4, 'separate')
            and sha(terminal/'training.npz') == info['sample'] and sha(terminal/'rule.npz') == info['correction']
            and sha(series) == info['policy'] and len(bytes.fromhex(info['ratio'])) == 32, 'Frozen exit')
    source = read(rb.lm.br.OUT)['A']
    require(source['fit'] == sha(parent/'fit.json') and source['design'] == sha(parent/'plan.json'),
            'Original predictors')
    require(fit['lineage'] == dict(terminal=sha(terminal/'metadata.json'), rule=info['correction'],
            polynomial=info['policy'], ratio=info['ratio'], parent=source['fit'], design=source['design']),
            'Shared lineage')
    plan = read(parent/'plan.json')['plan']
    require((plan['key'], plan['scenario'], plan['i'], plan['start'], plan['tail']) ==
            ('reference_0', 'baseline', 3, 10, 20), 'Opening design')
    forecast = read(parent/'fit.json')
    require(max(fit['norm']['raw']) < 1.e-11 and max(fit['norm']['scaled']) < 3.e-9
            and fit['boundary']['n'] == 16384 and set(fit['log']) == set(DAYS[:17]), 'Opening / dates')
    exit_fit = fit['exit']
    require(0 < exit_fit['rank'] <= exit_fit['columns'] == 442
            and exit_fit['rows'] == rb.tr.PLAN['points'], 'Date 20 projection')
    for key in ('delta', 'residual', 'predictor'):
        require(len(exit_fit[key]) == 2 and np.isfinite(exit_fit[key]).all()
                and min(exit_fit[key]) >= 0., 'Physical and hedge errors')
    shapes = {'center': (23,), 'P': (23, 16), 'beta': (442, 26)}
    with np.load(src/'bridge.npz', allow_pickle=False) as pack:
        expected = {f'{t}_{name}' for t in range(3, 21) for name in shapes}
        require(set(pack.files) == expected | {'layers'}, 'Dated layers including exit predictor')
        require(pack['layers'].shape == (73, 26) and np.isfinite(pack['layers']).all(), 'Opening layers')
        for t in range(3, 21):
            if t < 20:
                require(sha(parent/f'rule{t}.npz') == forecast[str(t)]['rule'], 'Parent rule')
            for k, shape in shapes.items():
                a = pack[f'{t}_{k}']
                require(a.shape == shape and np.isfinite(a).all(), 'Projection dimensions')
            p = pack[f'{t}_P']
            require(abs(p).max() < 1.e5 and (t >= 6 or not p[:, 3*t:].any()), 'Available coordinates')
    return sha(src/'fit.json')


def folder(prefix, key):
    return prefix.with_name(prefix.name + key)


def archive(prefix, key, signature):
    path = folder(prefix, key)
    rec = verify(key, read(path/'audit.json'))
    nodes = path/'nodes.jsonl.gz'
    require(rec['fit'] == signature and rec['nodes'] == sha(nodes), 'Mismatched fit or node file')
    failed = np.zeros((16, 120), bool)
    signs = tape(key)
    with gzip.open(nodes, 'rt', encoding='utf8') as stream:
        if key == 'additional':
            for t, n in enumerate(old.OPENING):
                old.recount(stream, 'tree' if t < 4 else 'sample', t, rec['tree'][str(t)], n)
        prev = []
        for t in range(3, 120):
            failed[:, t], today = old.recount(stream, 'paths', t, rec['dated'][str(t)], 16)
            if t >= 19:
                old.linkage(t, signs[:, t-1], prev, today)
            if t >= 20:
                # Compare the actual realized branch of the previous decision with today's ledger.
                take = signs[:, t-1]
                for before, after in [('future_gap', 'current_gap'), ('future_extra', 'current_extra')]:
                    near([row[before][i] for row, i in zip(prev, take, strict=True)],
                         [row[after] for row in today], 2.e-11)
            prev = today
        require(not stream.readline(), 'Trailing node')
    old.check_visits(rec, failed)
    return rec


def local(base, trial, src, prefix):
    """No dependency on OUT. Suitable for independent publication checks."""
    base, trial, src, prefix = map(Path, (base, trial, src, prefix))
    signature = files(base, trial, src)
    return {k: archive(prefix, k, signature) for k in GROUPS}


def controls(policy, layers, t, x, index):
    if t < 3:
        return rb.lm.lr.wp.operating(policy.m, x, layers[t][index])
    if t < 20:
        # Do not merge even the adjacent collateral branches in the independent FOC check.
        return policy.decide(t, x, pairs=False)
    return policy.stationary(x)


def branches(policy, layers, t, x, index, stream, tag='paths', offset=0):
    """Apply the full exit on the successor side at 19 and at both dates from 20."""
    m = policy.m
    z = controls(policy, layers, t, x, index)
    future = m.successors(x, z)
    u = future.reshape(-1, 27)
    indices = (8*index[:, None] + np.arange(16)//2).ravel() if t < 2 else None
    child = controls(policy, layers, t+1, u, indices)
    book = rb.lm.br.rd.ca
    current, following = book.detail(m, x, z), book.detail(m, u, child)
    rows = book.fa.branches(m, x, z, future, child, current, following)
    independent = euler(m, x, z, child)
    for j, result in zip(range(len(x)), rows, strict=True):
        item = json.loads(next(stream))
        require((item['tag'], item['t'], item['index']) == (tag, t, offset+j), 'Node address')
        target = item['result']
        if 'x' in item:
            near(x[j], item['x'], 2.e-10)
        if t >= 19:
            near(x[j], target['x'], 2.e-10)
            near([z[k][j] for k in target['current']], list(target['current'].values()), 2.e-11)
            sl = slice(16*j, 16*j+16)
            near(following['floor'][sl], target['branch_floor'], 2.e-11)
            near(following['peak'][sl], target['branch_ledger'], 2.e-11)
        raw, ref = result['raw'], target['raw']
        require(set(raw) == set(ref), 'Same raw conditions')
        near([raw[k] for k in ref], list(ref.values()), 2.e-11)
        near([w[j] for w in independent.values()], [ref[k] for k in independent], 2.e-11)
        names = ['basis', 'forecast', 'premium', 'floor', 'settlement', 'peak']
        near([result[k] for k in names], [target[k] for k in names], 2.e-11)
        ok = old.gate(result['peak'], result['floor'], result['settlement'])
        require(ok == ('x' not in item), 'Changed pass flag')
    return future


def opening_tree(p, layers, start, stream):
    x, index = start, np.zeros(1, dtype=int)
    for t in range(3):
        x = branches(p, layers, t, x, index, stream, tag='tree').reshape(-1, 27)
        index = (8*index[:, None] + np.arange(16)//2).ravel()
    require(len(x) == 4096, 'Opening support')
    # The fixed sample is inherited from linked_rule.opening_audit, not the unseen cohort.
    sample = np.sort(np.random.default_rng(202612232052).choice(65536, 512, replace=False))
    fourth = np.empty((512, 27))
    for j in range(0, len(x), 64):
        y = branches(p, layers, 3, x[j:j+64], None, stream, 'tree', j).reshape(-1, 27)
        loc = sample-16*j
        take = (loc >= 0) & (loc < len(y))
        fourth[take] = y[loc[take]]
    for j in range(0, 512, 64):
        branches(p, layers, 4, fourth[j:j+64], None, stream, 'sample', j)
    return x


def replay(base, trial, src, prefix):
    """All 64 histories, no solve, no new training. The full optional pass can take hours."""
    base, trial, src, prefix = map(Path, (base, trial, src, prefix))
    records = local(base, trial, src, prefix)
    root = base/ROOT
    policy = rb.High(base, root, base/PREVIOUS, trial)
    layers = policy.restore(root, src)
    m = policy.m
    start = m.base[None].copy()
    start[0, :4] += m.eps[0] * m.p.shock_scales
    start[0, 18] += .5*m.c0.q
    near(start, policy.x0)
    np.testing.assert_array_equal(m.prob, np.full(16, 1/16))
    for key in GROUPS:
        signs = tape(key)
        with gzip.open(folder(prefix, key)/'nodes.jsonl.gz', 'rt', encoding='utf8') as stream:
            x, ix = np.repeat(start, 16, axis=0), np.zeros(16, dtype=int)
            for t in range(3):
                z = controls(policy, layers, t, x, ix)
                x = m.successors(x, z)[np.arange(16), signs[:, t]]
                ix = ix*8 + signs[:, t]//2
            if key == 'additional':
                all_states = opening_tree(policy, layers, start, stream)
                near(x, all_states[signs[:, :3] @ [256, 16, 1]], 2.e-11)
            for t in range(3, 120):
                y = branches(policy, layers, t, x, None, stream)
                x = y[np.arange(16), signs[:, t]]
                if t in (19, 20, 59, 119):
                    print(key, t, 'verified all paths and 16 branches', flush=True)
            require(not stream.readline(), 'Unreplayed nodes')
    return records


class RatioBridge(unittest.TestCase):
    def test_tapes(self):
        self.assertEqual(rb.PLAN['groups'], list(GROUPS))
        self.assertEqual(rb.PLAN['dates'], [3, 20])
        self.assertEqual((rb.PLAN['paths'], rb.PLAN['months']), (16, 120))
        self.assertEqual((rb.PLAN['threshold'], rb.PLAN['settlement']), (1.e-8, 1.e-12))
        self.assertEqual(rb.lm.lr.PLAN['seed']+1, 202612232052)
        self.assertIs(rb.audit.__globals__['tapes'], rb.tapes)
        self.assertIs(rb.audit.__globals__['PLAN'], rb.PLAN)
        for k in GROUPS:
            np.testing.assert_array_equal(rb.tapes(k), tape(k))
        self.assertEqual(len(np.unique(np.vstack([tape(k) for k in GROUPS]), axis=0)), 64)
        with self.assertRaises(ValueError):
            rb.tapes('missing')

    def test_exit_sides(self):
        class Toy:
            m = None

            def decide(self, t, x, pairs):
                self.last = ('transition', t, pairs)

            def stationary(self, x):
                self.last = ('terminal',)

        p = Toy()
        controls(p, None, 19, None, None)
        self.assertEqual(p.last, ('transition', 19, False))
        controls(p, None, 20, None, None)
        self.assertEqual(p.last, ('terminal',))
        # Also check the production decision dispatch, independently of the replay helper.
        p = rb.High.__new__(rb.High)
        p.m, p.stationary, p.decide = object(), object(), lambda t, x: (t, x)
        x = object()
        with patch.object(rb.lm.br.rd, 'audit') as audit:
            p.step(19, x)
            audit.assert_called_once_with(p.m, p.stationary, x, (19, x))
            audit.reset_mock()
            p.step(20, x)
            audit.assert_called_once_with(p.m, p.stationary, x)

    def test_signed_delta_including_hedges(self):
        class Toy:
            def __init__(self, slope):
                self.slope = slope

            def adjusted(self, x):
                v = x[:, :4] @ self.slope
                return v[:, :24], v[:, 24:], None

        rng = np.random.default_rng(232042)
        x = rng.normal(size=(560, 23))
        m = Toy(None)
        gradient = np.zeros((24, 24))
        gradient[[8, 9, 17, 4], :4] = np.eye(4)
        m.real = [gradient]
        slope = rng.normal(size=(4, 26))
        a, b = Toy(slope), Toy(3*slope)
        with patch.object(rb.cn.c, 'encode', side_effect=lambda m, v, h: np.column_stack((v, h))), \
             patch.object(rb.tr, 'coords', side_effect=lambda m, x, v: x):
            (c, p, beta), report = rb.terminal_shift(m, x, a, b, x[:, :4] @ slope)
        self.assertEqual((report['rows'], report['columns']), (560, 442))
        self.assertEqual(beta.shape, (442, 26))
        near(c, x.mean(0))
        near(rb.tr.pr.basis((x-c) @ p) @ beta, 2*x[:, :4] @ slope, 2.e-10)
        self.assertLess(max(report['predictor']), 2.e-10)

    def test_public(self):
        result = read(OUT)
        self.assertEqual(result['plan'], rb.PLAN)
        cases = result['cases']
        self.assertEqual(set(cases), set(GROUPS))
        self.assertEqual(len({c['fit'] for c in cases.values()}), 1)
        for k in GROUPS:
            verify(k, cases[k])


if __name__ == '__main__':
    if sys.argv[1:2] in (['--local'], ['--replay']):
        require(len(sys.argv) == 6, 'Use --local or --replay with BASE TRIAL SRC PREFIX')
        run = replay if sys.argv[1] == '--replay' else local
        cases = run(*map(Path, sys.argv[2:]))
        print('Verified private cohorts', {k: v['complete'] for k, v in cases.items()})
    else:
        unittest.main()
