"""Check the inherited free-goods grid without rerunning or fitting policies.

--local SOURCE ARMS OUT checks every raw archive and every row of the response tables.
Reported next means are checked against their saved forecast errors. Individual
next controls are not in these archives and are not claimed as an independent replay.
"""
import csv
from hashlib import sha256
from itertools import product
from pathlib import Path
import sys
import unittest

import numpy as np

from scripts.lc_evidence import inherited_inventory as ii, inherited_inventory_read as report
from scripts.lc_evidence.record import VERIFY, check_hashes, digest, read, require, rows
from tests import test_lc_plan_branch_read as source
from tests.test_lc_plan_branch_read import CASES, DATES, close

PAIRS = list(product((.005, .01), (0, 1)))
ARMS = [(h, f, sign) for h, f in PAIRS for sign in (-1, 1)]
FIELDS = 'spot forward q inv physical c planned expectation premium basis ds delivered'.split()
COLS = FIELDS + ['release', 'pass_through']
TRIPLE = [COLS.index(k) for k in ('q', 'planned', 'expectation')]
TOL = 1.e-10
ANCHOR = read(VERIFY/'lc_evidence_notice_read_20261223.json')['groups']['reference_0']['anchor']
Q, P = ANCHOR


def design():
    require(ii.PLAN == read(ii.DOC) and ii.PLAN['cases'] == [list(c) for c in CASES]
            and ii.ARMS == ARMS and ii.FIELDS == FIELDS and report.COLS == COLS
            and ii.TOL == dict(residual=1.e-8, cash=1.e-12, classification=TOL, slack='strictly positive'),
            'Registered state perturbations')
    baseline = source.public()['groups']
    for g in baseline:
        h = g['audit']['history']
        rho = dict(separate=0., plus=.5, minus=-.5)[g['label']]
        close(h['link'], rho*np.sqrt(h['k']*g['s']*P/Q), 1.e-13)
    return baseline


def balances(a):
    """All figures here are level slopes. Prior deliveries and plans are fixed."""
    v = dict(zip(COLS, np.moveaxis(a, -1, 0), strict=True))
    close(v['basis'], v['forward']-v['spot'], 1.e-10)
    close(v['release'], v['pass_through'], 1.e-9)
    close(v['physical']-v['inv'], .25*.75*v['c']/.99, 1.e-9)
    close(v['delivered']-v['q'], .99-v['inv'], 1.e-9)
    close(v['release'], .99-v['physical'], 1.e-9)
    close(v['pass_through'], v['ds']-v['q'], 1.e-9)


def certificate(v):
    baseline = design()
    check_hashes(v, report.FILES)
    require(v['plan'] == ii.PLAN and v['columns'] == COLS, 'Published definitions')
    for group, ref in zip(v['cases'], baseline, strict=True):
        rec = group['audit']
        check_hashes(rec, ii.FILES)
        require((group['s'], group['label']) == (rec['s'], rec['label']) == (ref['s'], ref['label'])
                and rec['plan'] == ii.PLAN and rec['fields'] == FIELDS and rec['arms'] == list(map(list, ARMS))
                and list(rec['dates']) == list(map(str, DATES)), 'All cases and dates')
        close([rec['q'], rec['p']], ANCHOR, 1.e-14)
        for date in rec['dates'].values():
            ok = date['peak'] <= 1.e-8 and date['cash'] <= 1.e-12 and date['floor'] > 0.
            require(len(bytes.fromhex(date['file'])) == 32 and 0 <= date['bad'] <= 2048
                    and (date['bad'] == 0) == ok, 'Archived tolerance flags')
        require(group['failed'] == sum(d['bad'] for d in rec['dates'].values()) and
                group['baseline_flags'] == ref['failures'], 'Both failure counts')
        means = []
        for row, keys in zip(group['summaries'], PAIRS, strict=True):
            r = row['stats']
            require(keys == (row['size'], row['funded']) and r['n'] == 2560
                    and ref['failures'] <= r['flags'] <= min(2560, ref['failures']+group['failed']),
                    'No unpaired deletions')
            lo, a, b, hi, mean = [np.asarray(r[k]) for k in
                                    ('minimum', 'parent_min', 'parent_max', 'maximum', 'average')]
            require(mean.shape == (14,) and np.isfinite([lo, a, b, hi, mean]).all()
                    and np.all((lo-1.e-10 <= a) & (a-1.e-10 <= mean) & (mean <= b+1.e-10)
                               & (b <= hi+1.e-10)), 'Means and parent ranges')
            balances(mean)
            dec, inc = np.asarray(r['decreases']), np.asarray(r['increases'])
            require(np.all((dec >= 0) & (inc >= 0) & (dec+inc <= 2560)) and
                    max(0, sum(dec[TRIPLE])-5120) <= r['triple_down'] <= min(dec[TRIPLE]),
                    'Marginal and joint sign counts')
            means.append(mean)
        for key, pairs in [('size', [(0, 2), (1, 3)]), ('finance', [(0, 1), (2, 3)])]:
            for row, (i, j) in zip(group['sensitivity'][key], pairs, strict=True):
                shift, max_abs, changed = map(np.asarray, (row['delta'], row['max_abs'], row['unequal']))
                close(shift, means[j]-means[i], 1.e-10)
                require(np.all(abs(shift) <= max_abs+1.e-12) and np.all((0 <= changed) & (changed <= 2560)),
                        'Paired sensitivity')
    files = {'slopes.csv'}
    if any(g['failed'] for g in v['cases']):
        files.add('issues.csv')
    require(set(v['local_sha256']) == files, 'Only the applicable ledgers')
    return baseline


def initial(x):
    delta = np.zeros((len(ARMS), 27))
    for i, (h, finance, sign) in enumerate(ARMS):
        dx = h*Q*sign
        delta[i, 18] = dx
        if finance:
            delta[i, [12, 13]] = [-P*dx, P*dx]
    return x[None] + delta[:, None, None, :]


def audit(b, cols, check, dims):
    raw = b['raw']
    require(raw.shape == (*dims, 560) and np.isfinite(raw).all(), 'Every raw equation')
    close(b['settlement'], raw[..., cols.index('settlement')], 0.)
    close(raw[..., cols.index('plan_foc')], -raw[..., cols.index('mean_decomposition')], 1.e-13)
    peak = np.max(np.abs(raw), axis=-1)
    close(peak, b['peak'], 0.)
    floor, cash = b['floor'], b['settlement']
    flags = ~((peak <= 1.e-8) & (floor > 0.) & (cash <= 1.e-12))
    require(np.isfinite(floor).all() and np.isfinite(cash).all() and cash.min() >= 0
            and (int(flags.sum()), peak.max(), cash.max(), floor.min()) ==
            (check['bad'], check['peak'], check['cash'], check['floor']), 'Numerical ledger')
    close(b['forecast']-b['forward'], b['premium'], 1.e-13)
    y = b['state']
    close(b['delivered'], b['q']+.99*y[..., 18]-b['inv'], 1.e-12)
    close(.99*(b['physical']-b['inv']), .25*(.75*b['c']+.25*y[..., 5]), 1.e-12)
    return flags


def inspect(folder, here, ref, rec, t):
    src, result = folder/f't{t}.npz', here/f't{t}.npz'
    old, new = ref['dates'][str(t)], rec['dates'][str(t)]
    require(digest(src) == old['file'] and digest(result) == new['file'], 'Date digests')
    with np.load(src, allow_pickle=False) as f:
        base = dict(f)
    with np.load(result, allow_pickle=False) as f:
        data = dict(f)
    cols = base['columns'].tolist()
    require(sha256('\n'.join(cols).encode()).hexdigest() == source.RAW_SHA
            and data['columns'].tolist() == cols, 'All 16 successor blocks and original equations')
    source.transition(base['parent'], base['state'], t, source.tape())
    np.testing.assert_array_equal(base['realized'], source.tape()[:, t])
    np.testing.assert_array_equal(initial(base['state']), data['state'])
    require(np.min(data['state'][..., 18]) > 0 and
            all(data[k].shape == (8, 16, 16) and np.isfinite(data[k]).all() for k in
                FIELDS + ['forecast', 'expected_miss', 'floor', 'settlement', 'peak']), 'All arms')
    inherited = audit(base, cols, old, (16, 16))
    bad = audit(data, cols, new, (8, 16, 16))
    close(data['expectation'], data['planned']+data['expected_miss'], 1.e-13)
    close(data['basis'], data['forward']-data['spot'], 1.e-13)
    close(data['delivered']-data['ds'], .75*data['state'][..., 19]+data['physical']-data['inv'], 1.e-12)
    failures = []
    for a, i, j in np.argwhere(bad):
        idx = a, i, j
        binding = cols[np.argmax(abs(data['raw'][idx]))]
        failures.append((rec['s'], rec['label'], t, a, i, j, data['peak'][idx],
                         data['floor'][idx], data['settlement'][idx], binding))
    levels = np.stack([data[k] for k in FIELDS], axis=-1)
    return levels, bad | inherited[None], failures


def paired(levels, flags, h, funded):
    i, j = (ARMS.index((h, funded, v)) for v in (-1, 1))
    d = np.empty((*levels.shape[1:-1], len(COLS)))
    for k in range(len(FIELDS)):
        d[..., k] = (levels[j, ..., k]-levels[i, ..., k])/(Q*h*2)
    d[..., -2] = .99-d[..., 4]
    d[..., -1] = d[..., 10]-d[..., 2]
    balances(d)
    return d, np.logical_or(flags[i], flags[j])


def sign(x):
    return np.sign(np.where(abs(x) <= TOL, 0., x))


def statistics(d, bad, r):
    units = d.mean(axis=1)
    direction = sign(d)
    require(r['n'] == bad.size and r['flags'] == np.count_nonzero(bad), 'Retained observations')
    close(r['average'], units.mean(axis=0), 1.e-11)
    for name, fun in [('minimum', np.min), ('maximum', np.max)]:
        close(r[name], fun(d, axis=(0, 1)))
        close(r['parent_'+name[:3]], fun(units, axis=0))
    for name, value in [('increases', 1), ('decreases', -1)]:
        np.testing.assert_array_equal(r[name], np.count_nonzero(direction == value, axis=(0, 1)))
    require(r['triple_down'] == np.count_nonzero(direction[..., TRIPLE].sum(axis=-1) == -3),
            'Simultaneous reductions in actual, plan and expected production')


def change(a, b, r):
    close(r['delta'], b.mean((0, 1))-a.mean((0, 1)), 1.e-10)
    close(r['max_abs'], np.abs(a-b).max(axis=(0, 1)))
    np.testing.assert_array_equal(r['unequal'], np.count_nonzero(sign(a) != sign(b), axis=(0, 1)))


def table(reader, s, label, h, funded, d, bad):
    for i, t in enumerate(DATES):
        block = []
        for path, branch in product(range(16), repeat=2):
            r = next(reader)
            require((int(r['s']), r['label'], float(r['size']), int(r['funded']), int(r['t']),
                     int(r['path']), int(r['branch']), r['flagged']) ==
                    (s, label, h, funded, t, path, branch, str(bool(bad[i*16+path, branch]))),
                    'CSV address and paired failure flag')
            block.append([float(r[k]) for k in COLS])
        close(np.asarray(block).reshape(16, 16, len(COLS)), d[16*i:16*i+16], 1.e-12)


def local(source_dir, folder, out):
    v = read(out/'audit.json')
    if report.OUT.is_file():
        require(v == read(report.OUT), 'Published/private agreement')
    baseline = certificate(v)
    failures = []
    path = out/'slopes.csv'
    require(digest(path) == v['local_sha256']['slopes.csv'], 'CSV checksum')
    with path.open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.DictReader(stream)
        require(reader.fieldnames == 's label size funded t path branch flagged'.split()+COLS,
                'Unambiguous column order')
        for g, ref in zip(v['cases'], baseline, strict=True):
            s, label = g['s'], g['label']
            name = f's{s}_{label}'
            origin, here = source_dir/name, folder/name
            require(read(origin/'audit.json') == ref['audit'] and read(here/'audit.json') == g['audit'],
                    'Source and adjusted grid')
            panels, masks = [], []
            for t in DATES:
                values, flags, issues = inspect(origin, here, ref['audit'], g['audit'], t)
                panels.append(values)
                masks.append(flags)
                failures.extend(issues)
            data = np.concatenate(panels, axis=1)
            bad = np.concatenate(masks, axis=1)
            distribution = []
            for t in DATES:
                with np.load(here/f't{t}.npz', allow_pickle=False) as a:
                    distribution.append(np.stack([a[k] for k in ('peak','floor','settlement')], axis=-1))
            values_by_arm = np.concatenate(distribution,axis=1).reshape(8,-1,3)
            det = g['by_arm']
            for k, arr in [('peak', values_by_arm[:,:,0].max(1)),('floor',values_by_arm[:,:,1].min(1)),
                           ('cash', values_by_arm[:,:,2].max(1))]:
                np.testing.assert_array_equal(det[k],arr)
            require(ref['failures']==0,'No baseline error')
            np.testing.assert_array_equal(bad.sum(axis=(1,2)),det['failed'])
            curves = {}
            for (h, f), rec in zip(PAIRS, g['summaries'], strict=True):
                d, tagged = paired(data, bad, h, f)
                statistics(d, tagged, rec['stats'])
                table(reader, s, label, h, f, d, tagged)
                curves[h, f] = d
            for f, r in enumerate(g['sensitivity']['size']):
                change(curves[.005, f], curves[.01, f], r)
            for h, r in zip((.005, .01), g['sensitivity']['finance'], strict=True):
                change(curves[h, 0], curves[h, 1], r)
            print(name, 'checked all 20480 decisions,', g['failed'], 'failed', flush=True)
        require(next(reader, None) is None, 'No trailing estimates')
    file = out/'issues.csv'
    require(file.is_file() == bool(failures), 'Failure ledger presence')
    if failures:
        ledger = rows(file, v['local_sha256']['issues.csv'])
        actual = [(int(r['s']), r['label'], int(r['t']), int(r['arm']), int(r['path']), int(r['branch']),
                   float(r['peak']), float(r['floor']), float(r['cash']), r['binding']) for r in ledger]
        require(actual == failures, 'Every failed arm and binding equation')
    print('122880 decisions, 61440 paired slopes, 24 summary panels, 24 sensitivity contrasts')


class InheritedInventory(unittest.TestCase):
    def test_design(self):
        design()

    def test_moves_and_limits(self):
        x = np.random.default_rng(261).normal(size=(3, 16, 27))
        x[..., 18] = .5
        before = x.copy()
        moved = np.stack([ii.move(x, Q, P, *arm) for arm in ARMS])
        np.testing.assert_array_equal(moved, initial(before))
        np.testing.assert_array_equal(x, before)
        for v in moved:
            close(np.sum(v[..., 12:14], axis=-1), np.sum(x[..., 12:14], axis=-1))
        x[..., 18] = .005*Q
        self.assertRaises(ValueError, ii.move, x, Q, P, .005, 0, -1)
        data = dict(peak=np.array([1.e-8, 1.1e-8, 0., 0.]), floor=np.array([.1, .1, .1, 0.]),
                    settlement=np.array([1.e-12, 0., 1.1e-12, 0.]))
        np.testing.assert_array_equal(ii.flags(data), [False, True, True, True])

    def test_quadratic_and_cubic(self):
        # An even term cancels under centered differences. A cubic leaves (h Q)^2.
        rng = np.random.default_rng(263)
        rng_levels = rng.random((5, 16, len(FIELDS)))
        arr = []
        for h, funded, s in ARMS:
            step = h*Q*s
            a = rng_levels.copy()
            a[..., 0] += (1+funded)*step+step**2+step**3
            a[..., 1] -= .25*step
            a[..., 2] -= .5*step
            a[..., 3] += .4*step
            a[..., 4] += .4*step
            a[..., 9] = a[..., 1]-a[..., 0]
            a[..., 10:] += .09*step
            arr.append(a)
        levels = np.stack(arr)
        marks = np.zeros(levels.shape[:-1], dtype=bool)
        marks[0, 0, 0] = marks[1, 1, 4] = marks[3, 2, 2] = True
        for i, (h, f) in enumerate(PAIRS):
            d, flag = paired(levels, marks, h, f)
            self.assertEqual(flag.sum(), [2, 1, 0, 0][i])
            close(d[..., 0], 1+f+(Q*h)**2)
            close(d[..., -2:], .59)
            close(report.slopes(levels[2*i:2*i+2], Q, h), d)
            statistics(d, flag, report.summarize(d, flag))

    def test_neutral_band_and_paired_reversals(self):
        d = np.random.default_rng(266).normal(size=(4, 16, 14))
        d[0, :3] = np.array([-TOL, 0., TOL])[:, None]
        flags = np.zeros(d.shape[:2], dtype=bool)
        flags[-1] = True
        statistics(d, flags, report.summarize(d, flags))
        change(d, -d, report.compare(d, -d))

    def test_public(self):
        if not report.OUT.is_file():
            self.skipTest('Waiting for the inherited-inventory audit')
        certificate(read(report.OUT))


if __name__ == '__main__':
    if sys.argv[1:2] == ['--local']:
        require(len(sys.argv) == 5, 'Use --local SOURCE ARMS OUT')
        local(*map(Path, sys.argv[2:]))
    else:
        unittest.main()
