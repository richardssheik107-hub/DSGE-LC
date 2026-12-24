"""Independent checks of the common dated quadratic predictor and linked opening.

--local BASE TRIAL PARENT SRC PREFIX [KEY] verifies files and the full archived ledger.
--replay with the same arguments reconstructs all branches. No refitting.
"""
from types import SimpleNamespace
import sys
import unittest
from unittest.mock import patch

import numpy as np

from scripts.lc_evidence import uniform_bridge as ub
from scripts.lc_evidence.record import VERIFY, check_hashes, read, require
from tests import test_lc_opening_link as previous
from tests.test_lc_high_read import near

rf, prior = previous.refit, previous.prior
OUT = VERIFY/'lc_evidence_uniform_bridge_20261225.json'
SEEDS = dict(hold3=202612250011, hold4=202612250012)
GROUPS = (*previous.GROUPS, *SEEDS)


def draws(key):
    if key in SEEDS:
        return np.random.default_rng(SEEDS[key]).integers(16, size=(16, 120))
    return previous.draws(key)


# Retain the existing independent ledger reader, tolerances, intervals and failure flags.
verify = rf.bind(prior.verify, rb=ub, GROUPS=GROUPS, tape=draws)
archive = rf.bind(prior.archive, verify=verify, tape=draws)
summary = rf.bind(rf.summary, prior=previous)
policy_files = rf.bind(rf.policy_files, rb=ub)


def published():
    from scripts.lc_evidence import uniform_bridge_read as release
    v, old, parent = read(OUT), previous.published(), read(prior.OUT)
    check_hashes(v, release.FILES)
    require(v['plan'] == ub.PLAN and v['parent'] == parent['fit'] and v['previous'] == old['fit']
            and v['origin'] == old['origin'] == parent['origin']
            and len(bytes.fromhex(v['fit'])) == len(bytes.fromhex(v['rule'])) == 32
            and set(v['cases']) == set(v['summary']) == set(GROUPS), 'Frozen projection and comparator')
    rf.opening(v['opening'])
    rf.check_log(v['log'])
    for key, case in v['cases'].items():
        verify(key, case)
        require(case['fit'] == v['fit'] and summary(key, case, old) == v['summary'][key],
                'All dates and paired changes')
        if key in previous.GROUPS:
            require(case['tape'] == old['cases'][key]['tape'], 'Matched histories')
    require(sum(d['n'] for c in v['cases'].values() for d in c['dated'].values()) == 22464,
            'Twelve cohorts without selection')
    return v


checked = rf.bind(rf.checked, previous=previous, OUT=OUT, archive=archive,
                  published=published, policy_files=policy_files)
local = rf.bind(rf.local, GROUPS=GROUPS, checked=checked)


def restored(base, trial, parent, src):
    # Reuse the layer/exit/zero-shift and all seventeen coefficient comparisons.
    load = rf.bind(rf.restored, rb=SimpleNamespace(Refit=ub.Uniform), Replay=previous.Replay)
    policy, levels = load(base, trial, parent, src)
    p = policy.p
    source = base/'高库存持续降载_20261223'/'高库存求解D'/'reference_0'
    names = read(source/'solve.json')['cases']['i3_baseline']['curve']
    require(p.rules[20][1] is not None and len(names) == 4, 'Preserve exit predictor')
    with np.load(source/'joint.npz', allow_pickle=False) as bank:
        for j, name in enumerate(names):
            values = bank[name]
            for t in range(3, 20):
                require(p.rules[t][1] is None, 'Sparse base at '+str(t))
                np.testing.assert_array_equal(p.rules[t][0][j], values[t-3])
    # Independently reconstruct the t=3 conditional Jacobian with every t=4 sibling.
    r, v = p.rules[3][0][:2]
    x = np.tile(r, (26, 1)).astype(complex)
    a = previous.at_three(p, x, v + 1.e-20j*np.eye(26), True).imag.T/1.e-20
    scale = np.linalg.norm(a, np.inf) * np.linalg.norm(p.inv[3], np.inf)
    near(a @ p.inv[3], np.eye(26), 256*np.finfo(float).eps*scale)
    states = previous.reduced(policy, levels, read(src/'fit.json')['opening'])
    for x in np.split(states, 16):
        direct = ub.rf.cn.apply(p.m, x, p.rules[3])
        step = np.linalg.solve(a, previous.at_three(p, x, direct, True).T).T
        near(policy.node(3, x, 1)[0], direct-step, 2.e-11)
    return policy, levels


replay = rf.bind(rf.replay, local=local, restored=restored, draws=draws)


class UniformBridge(unittest.TestCase):
    def test_design(self):
        self.assertEqual(ub.PLAN['groups'], list(GROUPS))
        self.assertEqual(ub.PLAN['seeds'], SEEDS)
        self.assertEqual(ub.PLAN['depth'], previous.DEPTH)
        for key in ('degree', 'train', 'probe', 'cloud', 'sv_cut', 'fit_cut', 'jitter'):
            self.assertEqual(ub.PLAN[key], ub.rf.PLAN[key])
        for fn in (ub.Uniform.fit, ub.Uniform.restore, ub.Uniform.decide, ub.audit):
            self.assertIs(fn.__globals__['PLAN'], ub.PLAN)
        self.assertIs(ub.audit.__globals__['tapes'], ub.tapes)
        self.assertIs(replay.__globals__['local'], local)
        for k in GROUPS:
            np.testing.assert_array_equal(draws(k), ub.tapes(k))
        self.assertEqual(np.unique(np.vstack([draws(k) for k in GROUPS]), axis=0).shape, (192, 120))

    def test_base_switch_removed_only_before_exit(self):
        rules = {t: (object(), object() if t >= 10 else None, 1, 2, 3) for t in range(3, 21)}

        def setup(p, *args):
            p.rules = rules.copy()

        with patch.object(ub.rf.Refit, '__init__', setup):
            p = ub.Uniform(None, None, None, None)
        for t in range(3, 20):
            self.assertEqual(p.rules[t], (rules[t][0], None, None, None, None))
        self.assertIs(p.rules[20], rules[20])
        with self.assertRaises(ValueError):
            p.install(13, rules[13])

    def test_matched_and_new_histories(self):
        def cohort(bad):
            return dict(first=[13 if i in bad else None for i in range(16)],
                        complete=16-len(bad), first60=16-len(bad),
                        dated={str(t): dict(bad=len(bad) if t == 13 else 0, peak=1.e-7,
                                            slack=.1, bonds=0., cash=0.) for t in range(3, 120)})

        old = dict(cases={k: cohort({1, 2}) for k in previous.GROUPS})
        current = cohort({2, 3, 4})
        for k in GROUPS:
            report = summary(k, current, old)
            self.assertEqual(report['bad'], 3)
            if k in previous.GROUPS:
                self.assertEqual([report[a] for a in ('previous', 'repaired', 'lost')], [14, 1, 2])
            else:
                self.assertNotIn('previous', report)

    def test_public(self):
        published()


if __name__ == '__main__':
    if sys.argv[1:2] in (['--local'], ['--replay']):
        require(len(sys.argv) in (7, 8), 'Use --local or --replay BASE TRIAL PARENT SRC PREFIX [KEY]')
        check = replay if sys.argv[1] == '--replay' else local
        for name, case in check(*sys.argv[2:]).items():
            print(name, 'complete histories', case['complete'], 'failed dates',
                  {t: d['bad'] for t, d in case['dated'].items() if d['bad']})
    else:
        unittest.main()
