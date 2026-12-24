"""Independent recount of the three frozen rules on the selected #269 failures.

--local SOURCE REPLAY takes the inherited-grid and failure-replay directories.
No policy evaluation. The replay contains raw branch residuals, not controls.
"""
from collections import Counter
from hashlib import sha256
from pathlib import Path
from statistics import median
import sys
import unittest

import numpy as np

from scripts.lc_evidence import failure_rules as fr
from scripts.lc_evidence.record import check_hashes, digest, read, require
from tests.test_lc_plan_branch_read import CASES, DATES, RAW_SHA, close

RULES = ['R6 projected', 'R6 series', 'G6 projected']
FAILED = {'separate': 878, 'plus': 476, 'minus': 42}
jc = fr.inh.pb.jc


def population():
    design = read(fr.DOC)
    require(design == fr.PLAN and design['rules'] == RULES, 'Order of the three complete rules')
    origins = fr.inh.validate(read(fr.inh.OUT))['cases']
    support = fr.ss.validate(read(fr.ss.OUT))['cases']
    history = read(fr.inh.br.OUT)['groups']
    old = jc.validate(read(jc.certificate('first')), jc.groups('first'))['cases']
    refs = {}
    for key, g, ref, h, prev in zip(CASES, origins, support, history, old, strict=True):
        s, label = key
        parent = h['audit']['history']
        require(key == (g['s'], g['label']) == (ref['s'], ref['label']) == (prev['s'], prev['label'])
                and parent['policy'] == prev['policy'] and parent['correction'] == ref['projection'],
                'Origins of R6 and G6')
        n = sum(d['n'] for d in ref['stats'] if d['failed'])
        require(n == g['failed'] == (FAILED[label] if s == 4 else 0)
                and not sum(g['by_arm']['failed'][:4]) and not g['baseline_flags'], 'All #269 failures')
        if n:
            refs[label] = dict(policy=parent['policy'], ratio=parent['ratio'],
                               r6=parent['correction'], g6=prev['correction'], n=n)
    return origins, refs


def public(rec):
    groups, refs = population()
    check_hashes(rec, fr.FILES)
    require(rec['plan'] == fr.PLAN and [c['label'] for c in rec['cases']] == list(FAILED),
            'No selection by replay outcome')
    for c in rec['cases']:
        check_hashes(c, fr.FILES)
        n = c['n']
        require(all(c[k] == v for k, v in refs[c['label']].items())
                and len(bytes.fromhex(c['file'])) == 32, 'Policy and series digests')
        a, b, d = [u['bad'] for u in c['rules']]
        require(a == n and min(c['both'], b-c['both'], d-c['both'], n-b-d+c['both']) >= 0,
                'Four paired outcome cells')
        close(c['rules'][0]['ratios'], [1., 1., 1.], 0.)
        for u in c['rules']:
            lo, mid, hi = u['ratios']
            ok = u['peak'] <= 1.e-8 and u['cash'] <= 1.e-12 and u['floor'] > 0.
            require((u['bad'] == 0) == ok and 0 <= lo <= mid <= hi and np.isfinite(hi)
                    and (u['peak'] > 1.e-8) == bool(u['equations'])
                    and all(0 < k <= u['bad'] for k in u['equations'].values()), 'Rule diagnostics')
    return groups


def failures(raw, floor, cash):
    peak = np.max(abs(raw), axis=-1)
    require(np.isfinite(peak).all() and np.isfinite(floor).all() and np.isfinite(cash).all()
            and cash.min() >= 0., 'Finite numerical checks')
    return peak, ~((peak <= 1.e-8) & (floor > 0.) & (cash <= 1.e-12))


def original(folder, g):
    """Scan all six groups, including the three absent from the replay."""
    here = folder/f"s{g['s']}_{g['label']}"
    require(read(here/'audit.json') == g['audit'], 'Signed source')
    keys, states, residuals, floors, settlements = [], [], [], [], []
    for t in DATES:
        file = here/f't{t}.npz'
        row = g['audit']['dates'][str(t)]
        require(digest(file) == row['file'], 'Changed date block')
        with np.load(file, allow_pickle=False) as z:
            names = z['columns'].tolist()
            require(sha256('\n'.join(names).encode()).hexdigest() == RAW_SHA, '560 equations')
            raw, floor, cash = z['raw'], z['floor'], z['settlement']
            peak, bad = failures(raw, floor, cash)
            require(raw.shape == (8, 16, 16, 560) and row['bad'] == bad.sum(), 'Complete date')
            close(peak, z['peak'], 0.)
            take = np.flatnonzero(bad)
            if not len(take):
                continue
            for k in take:
                arm, within = divmod(int(k), 256)
                keys.append((t, arm, within//16, within%16))
            states.append(z['state'].reshape(-1, 27)[take])
            residuals.append(raw.reshape(-1, 560)[take])
            floors.append(floor.ravel()[take])
            settlements.append(cash.ravel()[take])
    require(keys == sorted(set(keys)) and len(keys) == g['failed'], 'Each source address once')
    counts = Counter(k[1] for k in keys)
    require([counts[j] for j in range(8)] == g['by_arm']['failed'], 'All eight perturbations')
    if keys:
        return (np.array(keys), names, np.vstack(states), np.vstack(residuals),
                np.concatenate(floors), np.concatenate(settlements))


def recount(z, cols):
    raw, floor, cash = z['raw'], z['floor'], z['settlement']
    peak, bad = failures(raw, floor, cash)
    close(peak, z['peak'], 0.)
    require(bad.shape == (3, len(peak[0])) and bad[0].all() and peak[0].min() > 0., 'Reference failures')
    sets = [set(np.flatnonzero(mask)) for mask in bad]
    result = []
    for j, ids in enumerate(sets):
        ratio = peak[j]/peak[0]
        freqs = np.count_nonzero(np.abs(raw[j]) > 1.e-8, axis=0)
        result.append(dict(bad=len(ids), peak=peak[j].max(), floor=floor[j].min(), cash=cash[j].max(),
                           ratios=[min(ratio), median(ratio), max(ratio)],
                           equations={k: int(n) for k, n in zip(cols, freqs, strict=True) if n}))
    return dict(n=len(sets[0]), rules=result, both=len(sets[1] & sets[2]))


def local(folder, replay):
    v = read(replay/'audit.json')
    if fr.OUT.is_file():
        require(read(fr.OUT) == v, 'Published replay')
    groups = public(v)
    cases = {c['label']: c for c in v['cases']}
    for g in groups:
        selected = original(folder, g)
        if not g['failed']:
            require(selected is None, 'No omitted baseline failures')
            continue
        key, cols, state, raw, floor, cash = selected
        label = g['label']
        here, c = replay/label, cases[label]
        path = here/'replay.npz'
        require(read(here/'audit.json') == c and digest(path) == c['file'], 'Replay file')
        with np.load(path, allow_pickle=False) as f:
            z = dict(f)
        require(z['columns'].tolist() == cols and z['raw'].shape == (3, len(key), 560)
                and z['key'].dtype.kind in 'iu' and all(z[k].shape == (3, len(key))
                for k in ('peak', 'floor', 'settlement')), 'Common equation and row grid')
        np.testing.assert_array_equal(z['key'], key)
        close(z['state'], state, 0.)
        for name, ref in [('raw', raw), ('floor', floor), ('settlement', cash)]:
            close(z[name][0], ref, 2.e-13)
        close(z['raw'][:, :, cols.index('settlement')], z['settlement'], 0.)
        close(z['raw'][:, :, cols.index('plan_foc')], -z['raw'][:, :, cols.index('mean_decomposition')], 1.e-13)
        verified = recount(z, cols)
        require(all(c[k] == value for k, value in verified.items()), 'Every rule and intersection')
        print(label, [r['bad'] for r in verified['rules']], 'both alternatives failed', verified['both'])
    print('Scanned 122880 source rows, checked 1396 addresses and 4188 full residual blocks')


class FailureRules(unittest.TestCase):
    def test_population(self):
        _, refs = population()
        self.assertEqual(sum(c['n'] for c in refs.values()), 1396)

    def test_overlap_and_boundaries(self):
        raw = np.zeros((3, 4, 2))
        raw[0, :, 0] = [2.e-8, -3.e-8, 4.e-8, 2.e-8]
        raw[1, 0, 0] = 1.e-8
        raw[2, [0, 2], 1] = -2.e-8
        z = dict(raw=raw, peak=np.max(abs(raw), axis=2), floor=np.ones((3, 4)),
                 settlement=np.zeros((3, 4)))
        z['settlement'][1, :2] = [1.e-12, 1.1e-12]
        z['floor'][1, 2] = 0.
        expected = recount(z, ['first', 'second'])
        self.assertEqual([r['bad'] for r in expected['rules']], [4, 2, 2])
        self.assertEqual(expected['both'], 1)
        self.assertEqual(expected, fr.summarize(z, ['first', 'second']))

    def test_certificate(self):
        self.assertTrue(fr.OUT.is_file())
        public(read(fr.OUT))


if __name__ == '__main__':
    if sys.argv[1:2] == ['--local']:
        require(len(sys.argv) == 4, 'Use --local SOURCE REPLAY')
        local(*map(Path, sys.argv[2:]))
    else:
        unittest.main()
