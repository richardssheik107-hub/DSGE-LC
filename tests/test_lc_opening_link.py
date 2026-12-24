"""Independent audit of the first projected decision and its opening tree.

python -m tests.test_lc_opening_link --local BASE TRIAL PARENT REFITTED SRC PREFIX [KEY]
Use --replay for all three 512-state diagnostics and every archived branch.
The refit (#261) and new link (#263) may have different opening decisions.
Only 'additional' contains the complete tree. The diagnostic uses reduced states.
"""
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from scripts.lc_evidence import opening_link as link, opening_link_read as release
from scripts.lc_evidence.record import VERIFY, check_hashes, read, require
from tests import test_lc_refit_bridge as refit
from tests.test_lc_high_read import near

prior = refit.prior
OUT = VERIFY/'lc_evidence_opening_link_20261225.json'
SEEDS = dict(hold1=202612250009, hold2=202612250010)
GROUPS = (*refit.GROUPS, *SEEDS)
DEPTH = [*refit.DEPTH]
DEPTH[3] = 1
STARTS = ('training_start', 'old_start', 'new_start')


def draws(key):
    if key in SEEDS:
        return np.random.default_rng(SEEDS[key]).integers(16, size=(16, 120))
    return refit.draws(key)


# Use the same unfiltered residual, funding, history-link and window checks as #261.
verify = refit.bind(prior.verify, rb=link, GROUPS=GROUPS, tape=draws)
archive = refit.bind(prior.archive, verify=verify, tape=draws)
summary = refit.bind(refit.summary, prior=refit)


class Replay(refit.Replay):
    decide = refit.bind(refit.Replay.decide, DEPTH=DEPTH)


def probe_shape(probe):
    require(set(probe) == {*STARTS, 'max_state_step'}, 'Three opening sources')
    diagnostics = [probe['max_state_step']]
    for name in STARTS:
        p = probe[name]
        diagnostics.append(p['change'])
        for key in ('direct', 'step'):
            peak, count = p[key]['peak'], p[key]['over']
            diagnostics.append(peak)
            require(type(count) is int and 0 <= count <= 512 and (peak > 1.e-8) == (count > 0),
                    'Reduced raw condition count')
    require(np.isfinite(diagnostics).all() and min(diagnostics) >= 0., 'Finite opening diagnostics')


def published():
    v, old = read(OUT), refit.published()
    check_hashes(v, release.FILES)
    require(v['plan'] == link.PLAN and v['parent'] == old['fit'] and v['origin'] == old['origin']
            and len(bytes.fromhex(v['fit'])) == len(bytes.fromhex(v['rule'])) == 32
            and set(v['cases']) == set(v['summary']) == set(GROUPS), 'One linked policy')
    refit.opening(v['opening'])
    probe_shape(v['probe'])
    for k, case in v['cases'].items():
        verify(k, case)
        require(case['fit'] == v['fit'] and v['summary'][k] == summary(k, case, old),
                'Every interval and path change')
        if k in refit.GROUPS:
            require(case['tape'] == old['cases'][k]['tape'], 'Matched innovations')
    for rec, total in ((old, 14976), (v, 18720)):
        require(sum(d['n'] for c in rec['cases'].values() for d in c['dated'].values()) == total
                and rec['cases']['additional']['tree']['3']['n'] == 4096,
                'Every history and all collateral branches')
    return v


def local(base, trial, parent, refitted, src, prefix, key=None):
    require(key is None or key in GROUPS, 'Unknown cohort')
    base, trial, parent, refitted, src, prefix = map(Path, (base, trial, parent, refitted, src, prefix))
    previous, old = refit.policy_files(base, trial, parent, refitted)
    fit = read(src/'fit.json')
    check_hashes(fit, link.FILES)
    require(fit['source'] == previous and fit['lineage'] == old['lineage'] and fit['plan'] == link.PLAN
            and fit['archive'] == prior.sha(src/'layers.npy'), 'Only replace opening and t=3 rule')
    probe_shape(fit['probe'])
    refit.opening(fit['opening'])
    levels = np.load(src/'layers.npy', allow_pickle=False)
    require(levels.shape == (73, 26) and np.isfinite(levels).all(), 'Opening levels')
    signature = prior.sha(src/'fit.json')
    records = {k: archive(prefix, k, signature) for k in (GROUPS if key is None else (key,))}
    if refit.OUT.is_file():
        old_rec = refit.published()
        require(previous == old_rec['fit'] and old['log'] == old_rec['log'], 'Restored #261')
        for k in records.keys() & old_rec['cases'].keys():
            require(records[k]['tape'] == old_rec['cases'][k]['tape'], 'Same histories')
    if OUT.is_file():
        rec = published()
        require(rec['fit'] == signature and rec['rule'] == fit['archive']
                and rec['opening'] == fit['opening'] and rec['probe'] == fit['probe']
                and all(rec['cases'][k] == c for k, c in records.items()), 'Public/private match')
    return records


def equations(m, x, now, child, scaled):
    future = {k: u.reshape(len(x), 16, *u.shape[1:]) for k, u in child.items()}
    return m.conditions(x, now, future, scaled).reshape(len(x), 26)


def at_three(p, x, v, scaled):
    """Reevaluate all 16 successor decisions, including collateral siblings, with rule 4."""
    m = p.m
    now = link.cn.wp.operating(m, x, v)
    y = m.successors(x, now).reshape(-1, m.ns)
    u = link.cn.apply(m, y, p.rules[4])
    return equations(m, x, now, link.cn.wp.operating(m, y, u), scaled)


def reduced(policy, layers, norms=None):
    """Build the 8**3 states of the reduced probe from full 16-child transitions."""
    x, m = policy.p.x0.copy(), policy.m
    for t in range(3):
        now = prior.controls(policy, layers, t, x, np.arange(len(x)))
        y = m.successors(x, now)
        np.testing.assert_array_equal(y[:, ::2, :3], y[:, 1::2, :3])
        np.testing.assert_array_equal(y[:, ::2, 4:], y[:, 1::2, 4:])
        if norms is not None:
            idx = np.arange(len(x)*16)//2
            child = prior.controls(policy, layers, t+1, y.reshape(-1, m.ns), idx)
            for name, scaled in [('raw', False), ('scaled', True)]:
                err = equations(m, x, now, child, scaled)
                near(abs(err).max(), norms[name][t], 2.e-12 if not scaled else 2.e-10)
        x = y[:, ::2].reshape(-1, m.ns)
    require(x.shape == (512, 27), 'Reduced support')
    return x


def check_handoff(policy, jacobian, x, probe):
    # Keep memory bounded. Rebuild the step independently by solving A*delta = e.
    p = policy.p
    gaps, raw = [], {'direct': [], 'step': []}
    for states in np.split(x, 16):
        direct = link.cn.apply(p.m, states, p.rules[3])
        err = at_three(p, states, direct, True)
        step = direct - np.linalg.solve(jacobian, err.T).T
        near(step, policy.node(3, states, 1)[0], 2.e-11)
        gaps.append(abs(step-direct).max())
        for label, u in [('direct', direct), ('step', step)]:
            raw[label].extend(abs(at_three(p, states, u, False)).max(axis=1))
    near(max(gaps), probe['change'], 2.e-11)
    for label, values in raw.items():
        r = probe[label]
        near(max(values), r['peak'], 2.e-12)
        require(len(values) == 512 and np.count_nonzero(np.asarray(values) > 1.e-8) == r['over'],
                'Original reduced raw tolerance')


def restored(base, trial, parent, refitted, src):
    # Restore #261 without constructing Linked, calling its initialization, or retraining.
    original, old = refit.restored(base, trial, parent, refitted)
    p = original.p
    require(3 not in p.inv and DEPTH[4] == 0, 'Unchanged refit')
    r, v = p.rules[3][0][:2]
    x = np.tile(r, (26, 1)).astype(complex)
    a = at_three(p, x, v + 1.e-20j*np.eye(26), True).imag.T/1.e-20
    p.inv[3] = np.linalg.inv(a)
    policy = Replay(p)
    fit = read(src/'fit.json')
    levels = np.split(np.load(src/'layers.npy', allow_pickle=False), [1, 9])
    warm = np.split(p.warm, [1, 9])
    states = [reduced(policy, warm), reduced(policy, old), reduced(policy, levels, fit['opening'])]
    probe = fit['probe']
    near(abs(states[0]-states[1]).max(), probe['max_state_step'])
    for name, x in zip(STARTS, states, strict=True):
        check_handoff(policy, a, x, probe[name])
        print(name, 'replayed 512 states with all 16 successors', flush=True)
    return policy, levels


def replay(base, trial, parent, refitted, src, prefix, key=None):
    # Use #261's independent decision tree and full-date, all-children history reader.
    def load(b, t, p, s):
        return restored(b, t, p, Path(refitted), s)

    def validate(b, t, p, s, f, k):
        return local(b, t, p, refitted, s, f, k)

    run = refit.bind(refit.replay, local=validate, restored=load, draws=draws)
    return run(base, trial, parent, src, prefix, key)


class OpeningLink(unittest.TestCase):
    def test_frozen_design(self):
        self.assertEqual(link.PLAN['parent'], refit.rb.PLAN)
        self.assertEqual(link.PLAN['depth'], DEPTH)
        self.assertEqual(link.PLAN['groups'], list(GROUPS))
        self.assertEqual(link.PLAN['seeds'], SEEDS)
        self.assertEqual([i for i, old in enumerate(refit.DEPTH) if old != DEPTH[i]], [3])
        self.assertEqual((DEPTH[3], DEPTH[4]), (1, 0))
        self.assertIs(archive.__globals__['verify'], verify)
        self.assertIs(verify.__globals__['rb'], link)
        self.assertIs(link.audit.__globals__['PLAN'], link.PLAN)
        self.assertIs(link.audit.__globals__['tapes'], link.tapes)
        for k in GROUPS:
            np.testing.assert_array_equal(link.tapes(k), draws(k))
        self.assertEqual(np.unique(np.vstack([draws(k) for k in GROUPS]), axis=0).shape, (160, 120))

    def test_registered_depth_on_both_sides(self):
        p = link.Linked.__new__(link.Linked)
        p.m = p.stationary = object()
        independent = Replay(p)
        called = []

        def record(t, x, depth):
            called.append((t, depth, len(x)))
            return np.zeros((len(x), 26)), np.zeros(len(x))

        independent.node = p.predict = record
        x = np.zeros((16, 27))
        with patch.object(link.cn.wp, 'operating', side_effect=lambda m, u, v: dict(v=v)):
            for t in range(3, 20):
                p.decide(t, x)
                p.decide(t, x, pairs=True)
                independent.decide(t, x)
                self.assertEqual(called[-3:], [(t, DEPTH[t], n) for n in (16, 8, 16)])

    def test_failures_are_counted_in_either_direction(self):
        def pack(indices):
            first = [3 if i in indices else None for i in range(16)]
            return dict(first=first, complete=first.count(None), first60=first.count(None),
                        dated={str(t): dict(bad=len(indices) if t == 3 else 0, peak=1.e-7,
                                            bonds=0., cash=0., slack=.1) for t in range(3, 120)})

        old = dict(cases={'check2': pack([0, 2, 3])})
        sample = pack([1, 2, 4, 5])
        v = summary('check2', sample, old)
        self.assertEqual([v[k] for k in ('previous', 'repaired', 'lost', 'trajectories', 'bad')],
                         [13, 2, 3, 12, 4])
        self.assertNotIn('previous', summary('hold1', sample, old))

    def test_reduced_step_keeps_all_children_and_unsolved_rows(self):
        # Toy linear conditions with a deliberately imperfect update. Even-numbered
        # children alone would give a different count, as would dropping failed rows.
        class Model:
            ns = 27

            def successors(self, x, now):
                y = np.repeat(x[:, None, :], 16, axis=1)
                y[:, :, 3] = np.arange(16)
                return y

            def conditions(self, x, now, future, scaled):
                return now['v'] - future['v'].mean(axis=1)

        p = SimpleNamespace(m=Model(), rules={3: 3, 4: 4})
        x = np.zeros((512, 27))
        x[:100, 0], x[100:200, 0], x[200:400, 0] = 1.05e-8, 1.8e-8, 3.e-8

        def apply(m, u, t):
            v = np.zeros((len(u), 26))
            v[:, 0] = u[:, 0] if t == 3 else (u[:, 3] % 2)*2.e-9
            return v

        def node(t, u, depth):
            v = apply(p.m, u, t)
            v[:, 0] = (v[:, 0]+1.e-9)/2
            return v, None

        probe = dict(direct=dict(peak=2.9e-8, over=300), step=dict(peak=1.45e-8, over=200),
                     change=1.45e-8)
        with patch.object(link.cn, 'apply', apply), patch.object(
                link.cn.wp, 'operating', side_effect=lambda m, y, v: dict(v=v)):
            check_handoff(SimpleNamespace(p=p, node=node), 2*np.eye(26), x, probe)

    def test_public(self):
        published()


if __name__ == '__main__':
    if sys.argv[1:2] in (['--local'], ['--replay']):
        require(len(sys.argv) in (8, 9), 'Use --local or --replay BASE TRIAL PARENT REFITTED SRC PREFIX [KEY]')
        check = replay if sys.argv[1] == '--replay' else local
        for name, case in check(*sys.argv[2:]).items():
            print(name, 'complete histories', case['complete'], 'failed dates',
                  {t: s['bad'] for t, s in case['dated'].items() if s['bad']})
    else:
        unittest.main()
