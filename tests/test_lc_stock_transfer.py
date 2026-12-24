"""Audit all paired rules at the registered long-history dates.

--local ROOT TRANSFER uses the signed projected histories and two-rule residual
archives. No policy fitting. Individual alternative decisions are not archived.
"""
from contextlib import redirect_stdout
from hashlib import sha256
from io import StringIO
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from scripts.lc_evidence import stock_transfer as st
from scripts.lc_evidence.record import check_hashes, digest, read, require
from tests import test_lc_joint_comparison as original
from tests.test_lc_inventory_reset import Q, P, near

DATES = np.arange(26, 240, 48)
LABELS = ['separate', 'plus', 'minus']
ARMS = [[0, 0, 1], [.01, 0, -1], [.01, 0, 1], [.01, 1, -1], [.01, 1, 1]]
RULES = ['projected', 'series']


def design():
    p = read(st.DOC)
    require(st.PLAN == p and p['times'] == DATES.tolist() and p['labels'] == LABELS
            and p['arms'] == ARMS and p['rules'] == RULES
            and p['limits'] == dict(residual=1.e-8, cash=1.e-12, slack='strictly positive',
                                     classification=1.e-10), 'Fixed transfer design')


def public(v):
    design()
    check_hashes(v, st.FILES)
    require(v['plan'] == st.PLAN and [u['label'] for u in v['cases']] == LABELS, 'All policies')
    source = st.ir.rj.validate(read(st.ir.rj.OUT))
    refs = {u['label']: u for u in source['cases']
            if (u['rule'], u['s'], u['design']) == ('ratio', 4, 'long')}
    for c in v['cases']:
        check_hashes(c, st.FILES)
        ref = refs[c['label']]
        require((ref['paths'], ref['points']) == (32, 7680) and len(bytes.fromhex(c['file'])) == 32
                and all(c[k] == ref[k] for k in ('policy', 'archive', 'ratio', 'correction')),
                'Long projected history and matched series')
        near([c['q'], c['p']], [Q, P], 1.e-14)
        n, peaks, both = map(np.asarray, (c['bad'], c['peak'], c['both']))
        require(n.shape == peaks.shape == (2, 5) and both.shape == (5,) and
                np.all(np.isfinite(peaks)) and np.all(peaks >= 0.) and
                np.isfinite([c['cash'], c['floor']]).all() and c['cash'] >= 0., 'All five arms')
        require(np.min([both, n[0]-both, n[1]-both, 160-n.sum(axis=0)+both]) >= 0,
                'Every paired outcome cell')
        require(np.all(n[peaks > 1.e-8] > 0) and n[0, 0] <= ref['failures'], 'Peak and baseline')
        if c['cash'] <= 1.e-12 and c['floor'] > 0.:
            np.testing.assert_array_equal(n > 0, peaks > 1.e-8)
    return refs


def states(z):
    """Start afresh from each signed date. Preserve every commitment and plan."""
    base = z['state'][DATES].transpose(1, 0, 2)
    near(base[..., 17], z['planned'][DATES-1].T, 1.e-13)
    near(base[..., 18], z['inv'][DATES-1].T, 1.e-13)
    change = np.zeros((5, 27))
    change[:, 18] = .01*Q*np.array([0., -1., 1., -1., 1.])
    change[3:, 12] = -P*change[3:, 18]
    change[3:, 13] = -change[3:, 12]
    return base[None] + change[:, None, None, :]


def recount(data):
    peak = np.max(abs(data['raw']), axis=-1)
    floor, cash = data['floor'], data['settlement']
    require(peak.shape == cash.shape == floor.shape == (2, 5, 32, 5)
            and np.isfinite([peak, cash, floor]).all() and cash.min() >= 0., 'Complete numerical rows')
    np.testing.assert_array_equal(peak, data['peak'])
    failed = ~((peak <= 1.e-8) & (cash <= 1.e-12) & (floor > 0.))
    counts, maxima, joint = [[], []], [[], []], []
    for arm in range(5):
        cases = []
        for rule in range(2):
            ids = set(np.flatnonzero(failed[rule, arm]))
            cases.append(ids)
            counts[rule].append(len(ids))
            maxima[rule].append(float(peak[rule, arm].max()))
        joint.append(len(cases[0] & cases[1]))
    return dict(bad=counts, peak=maxima, both=joint, floor=float(floor.min()), cash=float(cash.max())), failed


def local(root, out):
    v = read(out/'audit.json')
    if st.OUT.is_file():
        require(v == read(st.OUT), 'Public/private match')
    refs = public(v)
    for c in v['cases']:
        label = c['label']
        ref = refs[label]
        model = root/'ratio'/f's4_{label}'
        meta = read(model/'metadata.json')
        require(digest(model/'metadata.json', True) == ref['metadata'] and
                meta['policy'] == ref['policy'] and meta['ratio'] == ref['ratio'] and
                digest(model/'rule.npz') == meta['correction'] == ref['correction'], 'Policy origin')
        z, _ = original.archive(root, ref)  # 240 months, 32 paths, signs and transitions
        folder = out/label
        require(read(folder/'audit.json') == c and digest(folder/'transfer.npz') == c['file'],
                'Signed transfer block')
        with np.load(folder/'transfer.npz', allow_pickle=False) as f:
            d = dict(f)
        require(d['state'].shape == (5, 32, 5, 27) and d['state'][..., 18].min() > 0.,
                'One common set of positive starting stocks')
        np.testing.assert_array_equal(d['state'], states(z))
        cols = d['columns'].tolist()
        require(d['raw'].shape == (2, 5, 32, 5, 560)
                and sha256('\n'.join(cols).encode()).hexdigest() == original.RAW_SHA,
                'Two rules, every raw equation and all sixteen successor blocks')
        np.testing.assert_array_equal(d['settlement'], d['raw'][..., cols.index('settlement')])
        near(d['raw'][..., cols.index('plan_foc')], -d['raw'][..., cols.index('mean_decomposition')], 1.e-13)
        totals, failed = recount(d)
        require(all(value == c[k] for k, value in totals.items()), 'Counts, maxima, slack and overlap')
        np.testing.assert_array_equal(failed[0, 0], ~z['passed'][DATES].T)
        for k in ('peak', 'floor', 'settlement'):
            near(d[k][0, 0], z[k][DATES].T, 2.e-13)
        # Compare full unperturbed projected residual vectors, not just success flags.
        for j, t in enumerate(DATES):
            first = (t//12)*12
            path = root/'ratio_paths'/f's4_{label}'/'long'/f't{first}.npz'
            with np.load(path, allow_pickle=False) as block:
                np.testing.assert_array_equal(block['labels'], d['columns'])
                near(block['raw'][t-first], d['raw'][0, 0, :, j], 2.e-13)
        print(label, 'failed by rule', c['bad'], 'both', c['both'])
    print('480 history addresses, 2400 common initial states, 4800 raw residual blocks')


class StockTransfer(unittest.TestCase):
    def test_boundaries_and_overlap(self):
        raw = np.zeros((2, 5, 32, 5, 2))
        raw[0, 2, 4, 0, 1] = 1.e-8
        raw[0, 3, 1, 4, 0] = -1.1e-8
        z = dict(raw=raw, peak=abs(raw).max(-1), floor=np.ones(raw.shape[:-1]),
                 settlement=np.zeros(raw.shape[:-1]))
        z['settlement'][0, 2, 4, 0] = 1.e-12
        z['settlement'][1, 3, 1, 4] = 1.1e-12
        z['floor'][1, 3, 4, 1] = 0.
        z['floor'][0, 3, 6, 1] = -1.
        counts, _ = recount(z)
        self.assertEqual(counts['both'], [0, 0, 0, 1, 0])
        self.assertEqual([r[3] for r in counts['bad']], [2, 2])
        self.assertEqual(st.summarize(z), counts)

    def test_both_rules_receive_the_same_selected_states(self):
        # Intercept calls before any output. Every path/date has distinct coordinates.
        design()
        x = np.random.default_rng(280).normal(size=(240, 32, 27))
        x[..., 18] = .1+abs(x[..., 18])
        z = dict(state=x, inv=np.roll(x[..., 18], -1, axis=0), planned=np.roll(x[..., 17], -1, axis=0))
        expected = states(z)
        meta = dict(policy='sha', ratio='table', correction='coef', archive='archive')
        m = SimpleNamespace(c0=SimpleNamespace(spot=P, q=Q), prob=np.full(16, 1/16),
                            eps=0, base=0, k=1., kI=1.)
        g = SimpleNamespace(**vars(m))
        f, series = object(), object()
        calls = []

        class Done(Exception):
            pass

        def observe(model, rule, points):
            j, arm = divmod(len(calls), 5)
            self.assertIs(model, (m, g)[j])
            self.assertIs(rule, (f, series)[j])
            np.testing.assert_array_equal(points, expected[arm].reshape(160, 27))
            calls.append((j, arm))
            if len(calls) == 10:
                raise Done
            return ['raw'], dict(peak=np.zeros(160), settlement=np.zeros(160), floor=np.ones(160))

        info = dict(cases=[meta]*len(st.ir.rj.CASES))
        panel = {k: a.swapaxes(0, 1) for k, a in z.items()}
        with (patch.object(st, 'private_directory'), patch.object(st, 'read', return_value=info),
              patch.object(st.ir.rj, 'validate', return_value=info),
              patch.object(st.ir.jc, 'unpack', return_value=(meta, panel, None)),
              patch.object(st.fr.rp, 'load', return_value=(m, f, meta)),
              patch.object(st.fr.rp, 'series', return_value=(None, g, series, 'sha')),
              patch.object(st.fr.rp.ft, 'tables', return_value='table'),
              patch.object(st.fr, 'evaluate', side_effect=observe), redirect_stdout(StringIO())):
            with self.assertRaises(Done):
                st.run(None, None, None, Path('unused'), 'minus')
        self.assertEqual(len(calls), 10)

    def test_public(self):
        self.assertTrue(st.OUT.is_file())
        public(read(st.OUT))


if __name__ == '__main__':
    if sys.argv[1:2] == ['--local']:
        require(len(sys.argv) == 4, 'Use --local ROOT TRANSFER')
        local(*map(Path, sys.argv[2:]))
    else:
        unittest.main()
