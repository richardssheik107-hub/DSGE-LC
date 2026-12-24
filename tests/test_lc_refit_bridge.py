"""Independent backward-refit audit. No fitting or path selection.

--local BASE TRIAL PARENT SRC PREFIX [KEY] streams the completed private ledgers.
--replay BASE TRIAL PARENT SRC PREFIX [KEY] also replays all dates and all children.
PARENT is the original ratio bridge, not the depth-four deployment. Append the
cohort name to PREFIX without a separator. Only 'additional' has a tree census.
"""
import gzip
from math import comb
from pathlib import Path
import sys
from types import FunctionType
import unittest

import numpy as np

from scripts.lc_evidence import refit_bridge as rb, refit_bridge_read as release
from scripts.lc_evidence.record import VERIFY, check_hashes, read, require
from tests import test_lc_deep_bridge as previous
from tests.test_lc_high_read import near

prior = previous.prior
OUT = VERIFY/'lc_evidence_refit_bridge_20261225.json'
SEEDS = dict(check1=202612250007, check2=202612250008)
GROUPS = (*previous.GROUPS, 'check1', 'check2')
DEPTH = [0]*5 + [1, 2] + [3]*11 + [2, 1]
DEGREES = [23, 20, 18, 9, 5]


def draws(key):
    require(key in GROUPS, 'Unknown cohort')
    if key in SEEDS:
        return np.random.default_rng(SEEDS[key]).integers(16, size=(16, 120))
    return previous.draws(key)


def bind(fn, **changes):
    """Use the original independent raw-archive parser without changing its module globals."""
    return FunctionType(fn.__code__, dict(fn.__globals__, **changes), fn.__name__,
                        fn.__defaults__, fn.__closure__)


# The previous opening and early outcomes may change. Reuse only the ledger checks
# and the fixed original observation schedule, not the depth-four prefix identity.
verify = bind(prior.verify, rb=rb, GROUPS=GROUPS, tape=draws)
archive = bind(prior.archive, verify=verify, tape=draws)
summary = bind(previous.summary, prior=previous)


class Replay(previous.Replay):
    # Reuse the independent leaf recursion and collateral checks but reset to three layers.
    decide = bind(previous.Replay.decide, DEPTH=DEPTH)


def width(dims):
    return 1 + sum(comb(d+k-1, k) for k, d in enumerate(dims, 1))


def opening(norm):
    for key, limit in [('raw', 1.e-11), ('scaled', 3.e-9)]:
        x = norm[key]
        require(len(x) == 3 and np.isfinite(x).all() and min(x) >= 0 and max(x) < limit, 'New opening')


def check_log(log):
    require(list(log) == [str(t) for t in range(19, 2, -1)], 'All 17 dates fitted backwards')
    for r in log.values():
        dims = r['dims']
        require(len(bytes.fromhex(r['hash'])) == 32 and 6 <= dims[0] <= 23
                and dims == [min(dims[0], d) for d in DEGREES], 'Resolved coordinates')
        require(0 < r['rank'] <= r['width'] == width(dims) < 6144, 'Design rank')
        metrics = [r[k] for k in ('physical', 'positions', 'probe_scaled', 'headroom')]
        require(1 <= len(r['steps']) <= 12 and np.isfinite(metrics+r['steps']).all()
                and min(metrics+r['steps']) >= 0., 'Diagnostics, not a validation gate')


def policy_files(base, trial, parent, src):
    signature = prior.files(base, trial, parent)
    source = read(prior.OUT)
    fit, plan = read(src/'fit.json'), read(src/'plan.json')
    for record in (fit, plan):
        check_hashes(record, rb.FILES)
        require(record['plan'] == rb.PLAN, 'Backward fit design')
    require(plan['parent'] == fit['source'] == signature == source['fit']
            and plan['origin'] == fit['lineage'] == source['origin']
            and fit['design'] == prior.sha(src/'plan.json'), 'Parent and exit')
    opening(fit['opening'])
    require(fit['archive'] == prior.sha(src/'layers.npy'), 'Opening hash')
    layers = np.load(src/'layers.npy', allow_pickle=False)
    require(layers.shape == (73, 26) and np.isfinite(layers).all(), '1 + 8 + 64 opening controls')
    check_log(fit['log'])
    for t, r in fit['log'].items():
        file = src/f'rule{t}.npz'
        dims = r['dims']
        require(prior.sha(file) == r['hash'], 'Resolved rule digest')
        with np.load(file, allow_pickle=False) as f:
            p, c = f['P'], f['coef']
            require(p.shape == (24, dims[0]) and c.shape == (width(dims), 26) and
                    np.isfinite(p).all() and np.isfinite(c).all() and abs(p).max() == r['headroom'],
                    'Full fitted levels including positions')
    return prior.sha(src/'fit.json'), fit


def published():
    rec = read(OUT)
    check_hashes(rec, release.FILES)
    initial, old = read(prior.OUT), previous.published()
    require(rec['plan'] == rb.PLAN and rec['parent'] == initial['fit'] and
            rec['origin'] == initial['origin'] and set(rec['cases']) == set(GROUPS)
            and len(bytes.fromhex(rec['fit'])) == len(bytes.fromhex(rec['rule'])) == 32,
            'One new opening, eight groups, unchanged terminal coefficients')
    opening(rec['opening'])
    check_log(rec['log'])
    require(set(rec['summary']) == set(GROUPS), 'Summary for every group')
    for k, case in rec['cases'].items():
        verify(k, case)
        require(case['fit'] == rec['fit'], 'Inconsistent refit')
        require(summary(k, case, old) == rec['summary'][k], 'Full time windows and paired changes')
        if k in previous.GROUPS:
            require(case['tape'] == old['cases'][k]['tape'], 'Matched innovations')
    require(sum(day['n'] for case in rec['cases'].values() for day in case['dated'].values()) == 14976,
            'Eight complete panels')
    return rec


def checked(base, trial, parent, src, prefix, keys):
    signature, fit = policy_files(base, trial, parent, src)
    records = {k: archive(prefix, k, signature) for k in keys}
    if previous.OUT.is_file():
        old = previous.published()
        for k in keys:
            if k in previous.GROUPS:
                require(old['cases'][k]['tape'] == records[k]['tape'], 'Reused innovations')
    if OUT.is_file():
        rec = published()
        require(signature == rec['fit'] and rec['opening'] == fit['opening'] and rec['rule'] == fit['archive']
                and rec['log'] == fit['log']
                and all(r == rec['cases'][k] for k, r in records.items()), 'Public/private match')
    return records


def local(base, trial, parent, src, prefix, key=None):
    require(key is None or key in GROUPS, 'Unknown cohort')
    args = map(Path, (base, trial, parent, src, prefix))
    return checked(*args, GROUPS if key is None else (key,))


def restored(base, trial, parent, src):
    root = base/prior.ROOT
    obj = rb.Refit(base, root, base/prior.PREVIOUS, trial)
    obj.parent = parent
    layers = obj.restore(root, src)
    np.testing.assert_array_equal(np.vstack(layers), np.load(src/'layers.npy', allow_pickle=False))
    with np.load(parent/'bridge.npz', allow_pickle=False) as saved:
        for k, a in zip(('center', 'P', 'beta'), obj.shift[20], strict=True):
            np.testing.assert_array_equal(a, saved['20_'+k])
    for t in range(3, 20):
        require(all(not np.any(a) for a in obj.shift[t]), 'No extra parent shift at '+str(t))
        with np.load(src/f'rule{t}.npz', allow_pickle=False) as f:
            np.testing.assert_array_equal(obj.rules[t][2], f['P'])
            np.testing.assert_array_equal(obj.rules[t][4], f['coef'])
    return Replay(obj), layers


def replay(base, trial, parent, src, prefix, key=None):
    """One group is self-contained. Use the new opening even for the six matched tapes."""
    base, trial, parent, src, prefix = map(Path, (base, trial, parent, src, prefix))
    records = local(base, trial, parent, src, prefix, key)
    policy, layers = restored(base, trial, parent, src)
    m = policy.m
    start = m.base[None].copy()
    start[0, :4] += m.eps[0] * m.p.shock_scales
    start[0, 18] += .5*m.c0.q
    near(start, policy.p.x0)
    np.testing.assert_array_equal(m.prob, np.full(16, 1/16))
    for group in records:
        tape = draws(group)
        path = prior.folder(prefix, group)/'nodes.jsonl.gz'
        with gzip.open(path, 'rt', encoding='utf8') as stream:
            x, ix = np.repeat(start, 16, axis=0), np.zeros(16, dtype=int)
            for t in range(3):
                now = prior.controls(policy, layers, t, x, ix)
                x = m.successors(x, now)[np.arange(16), tape[:, t]]
                ix = ix*8 + tape[:, t]//2
            if group == 'additional':
                tree = prior.opening_tree(policy, layers, start, stream)
                near(x, tree[tape[:, :3] @ [256, 16, 1]], 2.e-11)
            for t in range(3, 120):
                nxt = prior.branches(policy, layers, t, x, None, stream)
                x = nxt[np.arange(16), tape[:, t]]
                if t in (7, 9, 11, 19, 20, 59, 119):
                    print(group, t, 'verified 16 states and all 256 successor decisions', flush=True)
            require(not stream.readline(), 'Unreplayed records')
    return records


class RefitBridge(unittest.TestCase):
    def test_fixed_design(self):
        self.assertEqual(rb.PLAN['groups'], list(GROUPS))
        self.assertEqual(rb.PLAN['seeds'], SEEDS)
        self.assertEqual(rb.PLAN['parent'], previous.deep.PLAN)
        self.assertEqual(rb.PLAN['degree'], DEGREES)
        self.assertEqual(rb.PLAN['depth'], DEPTH)
        self.assertEqual(rb.lr.PLAN['depth'], DEPTH)
        self.assertEqual([rb.PLAN[k] for k in ['train', 'probe', 'cloud', 'jitter', 'sv_cut', 'fit_cut']],
                         [6144, 256, 202612252610, .12, 1.e-5, 1.e-8])
        self.assertIs(rb.audit.__globals__['tapes'], rb.tapes)
        self.assertIs(rb.audit.__globals__['PLAN'], rb.PLAN)
        self.assertIs(archive.__globals__['verify'], verify)
        self.assertIs(verify.__globals__['rb'], rb)
        self.assertIsNot(Replay.decide.__globals__['DEPTH'], previous.DEPTH)
        for k in GROUPS:
            np.testing.assert_array_equal(rb.tapes(k), draws(k))
        self.assertEqual(np.unique(np.vstack([draws(k) for k in GROUPS]), axis=0).shape, (128, 120))
        self.assertEqual(sum(prior.old.OPENING), 4881)

    def test_resolved_coordinates(self):
        rng = np.random.default_rng(2610)
        for rank in [9, 23]:
            z = rng.normal(size=(64, rank)) @ rng.normal(size=(rank, 23)) + 2
            p, blocks, b, dims = rb.feature(z, rng.normal(size=(26, 23)))
            self.assertEqual(dims, [min(k, rank) for k in DEGREES])
            self.assertEqual(width(dims), 1+sum(map(len, blocks)))
            near(np.column_stack((z, np.ones(len(z)))) @ p, b)
            near(b.mean(0), np.zeros(rank))
            near(b.T @ b/len(b), np.eye(rank), 1.e-10)

    def test_prior_failures_are_still_visible(self):
        old = previous.published()
        case = old['cases']['new2']
        self.assertLess(case['complete'], 16)
        self.assertGreaterEqual(sum(day['bad'] > 0 for day in case['dated'].values()), 3)
        self.assertEqual(summary('new2', case, old)['previous'], case['complete'])

    def test_public(self):
        published()


if __name__ == '__main__':
    if sys.argv[1:2] in (['--local'], ['--replay']):
        require(len(sys.argv) in (7, 8), 'Use --local or --replay BASE TRIAL PARENT SRC PREFIX [KEY]')
        run = replay if sys.argv[1] == '--replay' else local
        cases = run(*sys.argv[2:])
        for key, v in cases.items():
            print(key, 'complete histories', v['complete'], 'failed dates',
                  {t: a['bad'] for t, a in v['dated'].items() if a['bad']})
    else:
        unittest.main()
