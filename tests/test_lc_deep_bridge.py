"""Independent checks of the fourth look-ahead layer.

--local BASE TRIAL PARENT SRC PREFIX checks all six compressed ledgers, without a solution run.
--replay BASE TRIAL PARENT SRC PREFIX [KEY] reconstructs all dates for one or all groups.
PREFIX is concatenated with the group name. Published results are not needed to start a replay.
"""
import gzip
from itertools import product
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

from scripts.lc_evidence import deep_bridge as deep, deep_bridge_read as release
from scripts.lc_evidence.record import VERIFY, check_hashes, read, require
from tests import test_lc_ratio_bridge as prior
from tests.test_lc_high_read import near

OUT = VERIFY/'lc_evidence_deep_bridge_20261225.json'
GROUPS = (*prior.GROUPS, 'new1', 'new2')
SEEDS = dict(new1=202612250005, new2=202612250006)
DEPTH = [0]*5 + [1, 2, 3] + [4]*9 + [3, 2, 1]
old = prior.old


def draws(key):
    require(key in GROUPS, 'Unknown group')
    if key in SEEDS:
        return np.random.default_rng(SEEDS[key]).integers(16, size=(16, 120))
    return prior.tape(key)


def check_unchanged(a, b):
    require(a == b, 'Changed statistic before the new rule can affect any child')


def verify(key, rec, fit, original):
    check_hashes(rec, deep.FILES)
    require(rec['plan'] == deep.PLAN and rec['group'] == key and rec['fit'] == fit
            and len(bytes.fromhex(rec['nodes'])) == 32, 'Frozen audit')
    np.testing.assert_array_equal(rec['tape'], draws(key))
    require(('tree' in rec) == (key == 'additional'), 'One opening census')
    if key == 'additional':
        require(list(rec['tree']) == list('01234'), 'Opening dates')
        for t, n in enumerate(old.OPENING):
            a = rec['tree'][str(t)]
            old.group_stats(a, n)
            check_unchanged(a, original['cases'][key]['tree'][str(t)])
    require(list(rec['dated']) == prior.DAYS, 'Every date 3 through 119')
    first = rec['first']
    require(len(first) == 16 and all(j is None or j in range(3, 120) for j in first)
            and rec['complete'] == first.count(None)
            and rec['first60'] == sum(j is None or j >= 60 for j in first), 'All paths')
    for day, group in rec['dated'].items():
        t = int(day)
        old.group_stats(group, 16)
        require(first.count(t) <= group['bad'] <= sum(j is not None and j <= t for j in first),
                'First-failure counts')
    if key in prior.GROUPS:
        previous = original['cases'][key]
        require(previous['tape'] == rec['tape'], 'Unchanged signs across the original four cohorts')
        # The first changed control is at 8. At 7 the child already changes.
        for t in range(3, 7):
            check_unchanged(rec['dated'][str(t)], previous['dated'][str(t)])
    return rec


def summary(key, case, original):
    days = list(case['dated'].values())

    def span(lo, hi):
        data = days[lo-3:hi-3]
        return dict(n=(hi-lo)*16, bad=sum(u['bad'] for u in data),
                    peak=max(u['peak'] for u in data), bonds=max(u['bonds'] for u in data),
                    min_slack=min(u['slack'] for u in data), cash=max(u['cash'] for u in data))

    cuts = [3, 7, 8, 17, 20, 60, 120]
    windows = {f'{i}:{j}': span(i, j) for i, j in zip(cuts[:-1], cuts[1:], strict=True)}
    result = dict(span(3, 120), intervals=windows, trajectories=case['complete'], through60=case['first60'])
    if key in prior.GROUPS:
        failed = lambda c: {i for i, first in enumerate(c['first']) if first is not None}
        a, b = failed(original['cases'][key]), failed(case)
        result.update(previous=16-len(a), repaired=len(a-b), lost=len(b-a))
    return result


def published():
    v = read(OUT)
    original = read(prior.OUT)
    check_hashes(v, release.FILES)
    require(v['plan'] == deep.PLAN and set(v['cases']) == set(GROUPS)
            and v['parent'] == original['fit'] and v['rule'] == original['rule']
            and v['opening'] == original['opening'] and v['origin'] == original['origin']
            and len(bytes.fromhex(v['fit'])) == 32 and set(v['summary']) == set(GROUPS),
            'One parent and frozen rule')
    for k, case in v['cases'].items():
        verify(k, case, v['fit'], original)
        require(summary(k, case, original) == v['summary'][k], 'Independent intervals and path changes')
    require(sum(a['n'] for c in v['cases'].values() for a in c['dated'].values()) == 11232,
            'Six groups, sixteen paths, 117 dates')
    return v


def verify_files(base, trial, parent, src, original):
    signature = prior.files(base, trial, parent)
    fit = read(src/'fit.json')
    check_hashes(fit, deep.FILES)
    earlier = read(parent/'fit.json')
    require(fit['plan'] == deep.PLAN and fit['source'] == signature == original['fit']
            and fit['archive'] == earlier['rule'] == original['rule']
            and fit['lineage'] == earlier['lineage'] == original['origin']
            and fit['opening'] == earlier['norm'] == original['opening'], 'Opening and terminal definition')
    for key, limit in [('raw', 1.e-11), ('scaled', 3.e-9)]:
        values = fit['opening'][key]
        require(len(values) == 3 and max(values) < limit, 'Opening tolerance')
        near(values, earlier['norm'][key], 1.e-13)
    return prior.sha(src/'fit.json')


def archive(prefix, key, signature, original):
    folder = prior.folder(prefix, key)
    rec = verify(key, read(folder/'audit.json'), signature, original)
    path = folder/'nodes.jsonl.gz'
    require(prior.sha(path) == rec['nodes'], 'Private node digest')
    failed = np.zeros((16, 120), bool)
    tape = draws(key)
    with gzip.open(path, 'rt', encoding='utf8') as stream:
        if key == 'additional':
            for t, n in enumerate(old.OPENING):
                old.recount(stream, 'tree' if t < 4 else 'sample', t, rec['tree'][str(t)], n)
        previous = []
        for t in range(3, 120):
            failed[:, t], day = old.recount(stream, 'paths', t, rec['dated'][str(t)], 16)
            if t >= 19:
                old.linkage(t, tape[:, t-1], previous, day)
            if t >= 20:
                for field, target in [('future_gap', 'current_gap'), ('future_extra', 'current_extra')]:
                    near([r[field][i] for r, i in zip(previous, tape[:, t-1], strict=True)],
                         [r[target] for r in day], 2.e-11)
            previous = day
        require(not stream.readline(), 'Extra node')
    old.check_visits(rec, failed)
    return rec


def checked(base, trial, parent, src, prefix, keys):
    original = read(prior.OUT)
    signature = verify_files(base, trial, parent, src, original)
    records = {k: archive(prefix, k, signature, original) for k in keys}
    if OUT.is_file():
        v = published()
        require(v['fit'] == signature and all(v['cases'][k] == records[k] for k in keys), 'Public archive')
    return records


def local(base, trial, parent, src, prefix):
    args = map(Path, (base, trial, parent, src, prefix))
    return checked(*args, GROUPS)


class Replay:
    """Rebuild transient decisions without calling Deep.decide, Policy.predict or Policy.step."""
    def __init__(self, p):
        self.p, self.m, self.stationary = p, p.m, p.stationary

    def node(self, t, x, remaining):
        cn, tr = deep.rb.cn, deep.rb.tr
        err = []
        v = cn.apply(self.m, x, self.p.rules[t], err)
        c, matrix, beta = self.p.shift[t]
        coords = tr.coords(self.m, x, v)
        guess = v + tr.pr.basis((coords-c) @ matrix) @ beta
        if not remaining:
            # This includes the stored date-20 exit predictor, never the realized exit decision.
            return guess, err[0]
        require(t < 20 and t+remaining <= 20, 'Look-ahead endpoint')
        now = cn.wp.operating(self.m, x, guess)
        children = self.m.successors(x, now).reshape(-1, self.m.ns)
        # Only internal predictor siblings may share controls, and only after checking their
        # noncollateral states. Compute the actual budget and conditions in every branch.
        left, right = children[::2], children[1::2]
        require(np.array_equal(left[:, :3], right[:, :3]) and np.array_equal(left[:, 4:], right[:, 4:]),
                'Distinct predictor states cannot share controls')
        n = 32 if t == 19 else 128
        groups = [self.node(t+1, left[j:j+n], remaining-1) for j in range(0, len(left), n)]
        values, cash = zip(*groups, strict=True)
        controls = np.repeat(np.vstack(values), 2, axis=0)
        following = cn.wp.operating(self.m, children, controls)
        branches = {k: a.reshape(len(x), 16, *a.shape[1:]) for k, a in following.items()}
        eq = self.m.conditions(x, now, branches, True).reshape(len(x), 26)
        corrected = guess - (self.p.inv[t] @ eq.T).T
        cash_error = np.maximum(err[0], np.concatenate(cash).reshape(len(x), 8).max(1))
        return corrected, cash_error

    def decide(self, t, x, pairs=False):
        require(not pairs and 3 <= t < 20, 'Each actual successor evaluated at its own state')
        values, err = self.node(t, x, DEPTH[t])
        z = deep.rb.cn.wp.operating(self.m, x, values)
        z['settlement_error'] = err
        return z


def replay(base, trial, parent, src, prefix, key=None):
    """Single-cohort replay needs no other private cohort. No call to fit or opening."""
    base, trial, parent, src, prefix = map(Path, (base, trial, parent, src, prefix))
    require(key is None or key in GROUPS, 'Unknown cohort')
    keys = GROUPS if key is None else (key,)
    records = checked(base, trial, parent, src, prefix, keys)
    root = base/prior.ROOT
    p = deep.Deep(base, root, base/prior.PREVIOUS, trial)
    p.parent = parent
    layers = p.restore(root, src)
    with np.load(parent/'bridge.npz', allow_pickle=False) as pack:
        np.testing.assert_array_equal(np.vstack(layers), pack['layers'])
        for t, k in product(range(3, 21), range(3)):
            np.testing.assert_array_equal(p.shift[t][k], pack[f'{t}_'+('center', 'P', 'beta')[k]])
    rule = Replay(p)
    m = rule.m
    start = m.base[None].copy()
    start[0, :4] += m.eps[0]*m.p.shock_scales
    start[0, 18] += .5*m.c0.q
    near(start, p.x0)
    np.testing.assert_array_equal(m.prob, np.full(16, 1/16))
    for k in keys:
        signs = draws(k)
        path = prior.folder(prefix, k)/'nodes.jsonl.gz'
        with gzip.open(path, 'rt', encoding='utf8') as stream:
            x, ix = np.repeat(start, 16, axis=0), np.zeros(16, dtype=int)
            for t in range(3):
                z = prior.controls(rule, layers, t, x, ix)
                x = m.successors(x, z)[np.arange(16), signs[:, t]]
                ix = 8*ix + signs[:, t]//2
            if k == 'additional':
                tree = prior.opening_tree(rule, layers, start, stream)
                near(x, tree[signs[:, :3] @ [256, 16, 1]], 2.e-11)
            for t in range(3, 120):
                # This reconstructs every one of the 16 actual children per current state,
                # including the full projected R6 at 19 -> 20. It checks raw equations,
                # independent Euler rows, ledgers, settlement and even the failed states.
                nxt = prior.branches(rule, layers, t, x, None, stream)
                x = nxt[np.arange(16), signs[:, t]]
                if t in (7, 8, 16, 19, 20, 59, 119):
                    print(k, t, 'verified 16 states and 256 one-step decisions', flush=True)
            require(not stream.readline(), 'Unreplayed records')
    return records


class DeepBridge(unittest.TestCase):
    def test_design(self):
        self.assertEqual(deep.PLAN['groups'], list(GROUPS))
        self.assertEqual(deep.PLAN['parent'], deep.rb.PLAN)
        self.assertEqual(deep.PLAN['depth'], DEPTH)
        self.assertEqual(deep.PLAN['seeds'], SEEDS)
        self.assertEqual([t for t, d in enumerate(DEPTH) if d != deep.lm.lr.PLAN['depth'][t]],
                         list(range(8, 17)))
        self.assertIs(deep.audit.__globals__['PLAN'], deep.PLAN)
        self.assertIs(deep.audit.__globals__['tapes'], deep.tapes)
        original = read(prior.OUT)
        for k in GROUPS:
            np.testing.assert_array_equal(deep.tapes(k), draws(k))
            if k in prior.GROUPS:
                np.testing.assert_array_equal(draws(k), original['cases'][k]['tape'])
        self.assertEqual(np.unique(np.vstack([draws(k) for k in GROUPS]), axis=0).shape, (96, 120))
        self.assertEqual(sum(old.OPENING), 4881)

    def test_every_date_uses_registered_depth(self):
        p = deep.Deep.__new__(deep.Deep)
        p.m = object()
        calls = []

        def inspect(t, x, depth):
            calls.append((t, depth, len(x)))
            return np.zeros((len(x), 26)), np.zeros(len(x))

        p.predict = inspect
        with patch.object(deep.lm.lr.wp, 'operating', side_effect=lambda m, x, v: dict(v=v)):
            for t in range(3, 20):
                for paired in [False, True]:
                    z = p.decide(t, np.zeros((16, 27)), pairs=paired)
                    self.assertEqual(z['v'].shape, (16, 26))
                    self.assertEqual(calls[-1], (t, DEPTH[t], 8 if paired else 16))
        self.assertEqual(len(calls), 34)

    def test_public(self):
        published()


if __name__ == '__main__':
    if sys.argv[1:2] in (['--local'], ['--replay']):
        is_replay = sys.argv[1] == '--replay'
        require(len(sys.argv) == 7 or (is_replay and len(sys.argv) == 8),
                'Use --local BASE TRIAL PARENT SRC PREFIX, or --replay with an optional KEY')
        run = replay if is_replay else local
        cases = run(*sys.argv[2:])
        print('Checked full-history counts:', {k: v['complete'] for k, v in cases.items()})
    else:
        unittest.main()
