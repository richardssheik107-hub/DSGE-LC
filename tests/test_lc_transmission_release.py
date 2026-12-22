"""Public receipt and stock-flow tests. Optional --local checks original paired paths, read-only."""
import csv
import sys
import unittest
from itertools import combinations, product
from pathlib import Path

import numpy as np

if __name__ == '__main__':
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.lc_evidence import transmission_full_state as fs
from scripts.lc_evidence.record import VERIFY, digest, read, require

tr, tp = fs.tr, fs.tp
DATES = [0, 1, 2, 3, 6, 12, 18, 24, 36]
INNOVATIONS = ['demand', 'input', 'project', 'margin']
PARTS = ['initial'] + [f'block{i}' for i in range(8)]


def close(x, y):
    np.testing.assert_allclose(x, y, atol=1.e-13, rtol=0, equal_nan=False)


def check_series(label, y):
    """Test linear identities on date x field responses, with any consecutive prefix."""
    a = {name: y[:, i] for name, i in tr.J.items()}
    lag = lambda x: np.r_[0., x[:-1]]
    close(a['basis'], a['forward'] - a['spot'])
    close(a['premium'], a['forecast'] - a['forward'])
    close(a['forecast'][0], a['spot'][1])  # both dates exhaust the conditional law
    close(a['q'], a['q_sc'] + a['q_mica'] + a['q_salt'])
    close(a['active'], .4*a['a_sc'] + .35*a['a_mica'] + .25*a['a_salt'])
    close(a['physical_delivery'], a['ds'] + a['due'])
    close(a['due_next'], .75*a['c'] + .25*lag(a['c']))
    close(a['due'], lag(a['due_next']))
    early = .25*a['due_next']/.99
    close(a['client'], .5*early)
    close(a['earmarked'], .5*early)
    close(a['toll'], .5*(.75*a['due'] + early))
    close(a['committed_own'], a['toll'])
    close(a['q'], 2*a['toll'] + a['unassigned'])
    close(a['physical'], a['inv'] + early)
    close(a['q'] + .99*lag(a['inv']) + .25*a['due'], a['physical_delivery'] + a['physical'])
    if label.endswith('_update'):
        close(a['revised'], .5*(lag(a['planned']) + a['q']))
    else:
        close(a['revised'], lag(a['planned']))
    # Investment enters at age 3, then ramps, then matures.
    expected = np.zeros(len(y))
    for age in range(3, len(y)):
        multiplier = {3: .45, 4: .8}.get(age, 1.)
        expected[age:] += multiplier * .97**(age-3) * a['j'][:-age]
    close(a['capacity'], expected)


class TransmissionRelease(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.a = tr.validate(read(tr.OUT))
        cls.b = fs.validate(read(fs.OUT))

    def test_same_receipts(self):
        x, f = self.a['experiments'], self.b['cases']
        self.assertEqual(len(x), 11)
        self.assertEqual(len(self.a['changes']), 10)
        self.assertEqual(tr.PLAN['anchors'], DATES)
        self.assertEqual(tr.PLAN['names'], INNOVATIONS)
        self.assertEqual(tr.L, 34)
        self.assertEqual(tp.PLAN['pairs'], 8*16*8)
        self.assertEqual(sum(v['points'] for v in x.values()), 791472)
        self.assertEqual(sum(v['grid']['points'] for v in f.values()), 1056)
        self.assertEqual(sum(v['grid']['children'] for v in f.values()), 16896)
        self.assertEqual(fs.PLAN['grid'], [2, 12, 24, 36])
        for label, v in x.items():
            self.assertEqual(v['points'], 71952)
            for k in ['points', 'archive', 'policy']:
                self.assertEqual(v[k], f[label][k])
            self.assertEqual(list(f[label]['parts']), PARTS)
            self.assertEqual(len(f[label]['columns']), fs.DIMS[tp.CASES[label][0]])
            self.assertEqual(f[label]['grid']['points'], 96)

    def test_public_moments(self):
        blocks = {k: v['responses'] for k, v in self.a['experiments'].items()}
        for label, table in {**blocks, **self.a['changes']}.items():
            self.assertEqual(list(table), INNOVATIONS[:2])
            for shock, d in table.items():
                with self.subTest(label=label, shock=shock):
                    y, s = (np.array(d[k]) for k in ['level', 'mcse'])
                    p, c = (np.array(d[k]) for k in ['peak', 'prefix_change'])
                    self.assertEqual(y.shape, (9, 34))
                    self.assertEqual(s.shape, y.shape)
                    self.assertTrue(np.isfinite(y).all() and np.isfinite(s).all() and (s >= 0).all())
                    np.testing.assert_array_equal(s[:2], 0.)
                    self.assertEqual(p.shape, (34,))
                    self.assertEqual(c.shape, p.shape)
                    self.assertTrue(np.issubdtype(p.dtype, np.integer) and p.min() >= 0 and p.max() <= 36)
                    self.assertTrue(np.isfinite(c).all() and c.min() >= 0)
                    if label in blocks:
                        check_series(label, y[:4])
                    else:
                        first, second = (blocks[k][shock] for k in label.split('__'))
                        close(y, np.subtract(first['level'], second['level']))
                        # Matched block errors must satisfy both triangle inequalities.
                        lower = np.abs(np.subtract(first['mcse'], second['mcse']))
                        upper = np.add(first['mcse'], second['mcse'])
                        self.assertTrue((s >= lower-1.e-13).all() and (s <= upper+1.e-13).all())

    def test_innovation_law(self):
        dates = np.array(DATES)
        for label, case in self.a['experiments'].items():
            w, v = (1., 0.)
            if label in ('front', 'early_update'):
                w, v = .75, .25
            if label in ('energy', 'energy_update'):
                w, v = 3/np.sqrt(10), 1/np.sqrt(10)
            if label in ('equal', 'rigid', 'flexible'):
                w, v = .5, .5
            for shock, d in case['responses'].items():
                x = np.array(d['level'])
                u = .01 if shock == 'demand' else 0.
                close(x[:, tr.J['announcement']], u*(dates == 0))
                close(x[:, tr.J['effective']], u*(w*.8**dates + v*.8**(dates-1)*(dates > 0)))
                value = .2*np.sinh(.01) if shock == 'input' else 0.
                close(x[0, tr.J['material']], value)
                close(x[1, tr.J['material']], 0. if not value else .2*np.sinh(.0075)*np.cosh(.01))

    def test_matching_previous_impact(self):
        files = {'m': tp.mr.OUT, **{k: VERIFY/f'lc_evidence_structural_{k}_20261223.json' for k in 'pq'}}
        earlier = {k: read(p)['cases'] for k, p in files.items()}
        used = 0
        for label, (kind, key) in tp.CASES.items():
            if kind not in earlier:
                continue
            pred = self.a['experiments'][label]
            old = earlier[kind][key]
            self.assertTrue(old['accepted'])
            self.assertEqual(old['policy'], pred['policy'])
            for shock, state in [('demand', 'z_omega'), ('input', 'z_m')]:
                score = old['groups']['impact']['score'][state]
                now = pred['responses'][shock]['level'][0]
                close([now[tr.J[k]] for k in score], list(score.values()))
            used += 1
        self.assertEqual(used, 8)

    def test_documented_contrasts(self):
        # Characterize this release. These are not tests for accepting future models.
        def effect(label, shock, field):
            report = self.a['experiments'][label]['responses'][shock]
            return np.array(report['level'])[:, tr.J[field]]
        for label in tp.CASES:
            p = effect(label, 'demand', 'spot')
            self.assertTrue((p[:6] > 0).all() and (p[6:] < 0).all())
            self.assertTrue((effect(label, 'demand', 'q') > 0).all())
            self.assertTrue((effect(label, 'input', 'spot') > 0).all())
            self.assertTrue((effect(label, 'input', 'q') < 0).all())
        self.assertLess(effect('front', 'demand', 'inv')[0], 0)
        self.assertGreater(effect('front', 'demand', 'physical')[0], 0)
        for label, signs in [('buffer', [-1, 1]), ('equal', [1, 1])]:
            changes = [np.diff(effect(label, 'demand', k))[0] for k in ('spot', 'q')]
            np.testing.assert_array_equal(np.sign(changes), signs)
        self.assertLess(effect('buffer', 'input', 'q_salt')[1], 0)
        self.assertGreater(effect('active_buffer', 'input', 'q_salt')[1], 0)


def half_effects(x):
    """Pair each positive impact row to its negative twin in the same future stratum."""
    y = x.reshape(len(x), -1, 16, 34)
    hi = np.arange(16)
    pairs = []
    for bit in (8, 4, 2, 1):
        p = hi[(hi & bit) != 0]
        pairs.append(.5*(y[:, :, p] - y[:, :, p ^ bit]).mean(axis=(1, 2)))
    return np.stack(pairs, axis=1)


def archive_series(root, label, row, full, tape):
    """Use the original archived observations, never the signed-moment producer."""
    source = root/'共同冲击'/label
    primary = read(source/'audit.json')
    kind, key = tp.CASES[label]
    policy, receipt = (root/name/key for name in tp.FOLDERS[kind])
    require(primary['complete'] and not primary['failures'] and primary['name'] == label, 'Failure')
    require(digest(policy/'order6.npz') == primary['policy'] == row['policy'] == full['policy'], 'Policy')
    require(digest(receipt/'audit.json') == primary['source'] == full['source'], 'Source')
    require(digest(source/'audit.json') == row['archive'] == full['archive'], 'Archive')
    np.testing.assert_array_equal(primary['signs'], list(product([-1., 1.], repeat=4)))
    for part in ['draws', *PARTS]:
        require(digest(source/(part+'.npz')) == primary['files'][part], 'File')
    with np.load(source/'draws.npz', allow_pickle=False) as draws:
        np.testing.assert_array_equal(draws['tape'], tape)
    pieces = []
    vals = []
    for part in PARTS:
        file = root/'全状态正式'/label/(part+'.json')
        require(digest(file) == full['parts'][part], 'Replay digest')
        item = read(file)
        files = {k: primary['files'][k] for k in ('draws', 'initial', part)}
        fs.check_part(item, label, part, False, files)
        require(item['policy'] == primary['policy'] and item['source'] == primary['source'], 'Replay')
        pieces.append(item)
        with np.load(source/(part+'.npz'), allow_pickle=False) as v:
            if part == 'initial':
                head = np.concatenate([half_effects(v[k][None]) for k in ('a', 'b')])
                errors = [v['err0'], v['err1']]
            else:
                vals.append(np.concatenate((head, half_effects(v['data']))))
                errors.append(v['errors'].reshape(-1, 3))
    err = np.concatenate(errors)
    require(err.shape == (row['points'], 3), 'Path count')
    np.testing.assert_array_equal([err[:, 0].max(), err[:, 1].max(), err[:, 2].min(), primary['direct']],
                                  [row[k] for k in ['maximum', 'settlement', 'minimum', 'direct']])
    np.testing.assert_array_equal(np.max([a['columns'] for a in pieces], axis=0), full['columns'])
    for section in ['grid', 'errors']:
        for k, x in full[section].items():
            op = {'floor': min, 'points': sum, 'children': sum}.get(k, max)
            require(op(item[section][k] for item in pieces) == x, 'Aggregated replay metric')
    y = np.stack(vals)
    require(y.shape == (8, 37, 4, 34) and np.isfinite(y).all(), 'Histories')
    for i in range(4):
        check_series(label, y.mean(axis=0)[:, i])
    # Full-date facts reported in section 120 (not a policy selection criterion).
    mu = y.mean(0)
    np.testing.assert_array_equal(np.sign(mu[:, 0, tr.J['spot']]), np.where(np.arange(37) < 13, 1, -1))
    require((mu[:, 0, tr.J['q']] > 0).all() and (mu[:, 1, tr.J['spot']] > 0).all()
            and (mu[:, 1, tr.J['q']] < 0).all(), 'Full-date signs')
    return y


def verify_local(folder):
    """Independent byte, pairing, stock-flow, prefix and simulation-error comparison."""
    root = Path(folder)
    a, b = root/'响应汇总A', root/'响应汇总B'
    for name in ('audit.json', 'responses.csv'):
        require(digest(a/name) == digest(b/name), 'Replicas disagree')
    public = tr.validate(read(tr.OUT))
    replay = fs.validate(read(fs.OUT))
    require(public == read(a/'audit.json') and replay == read(root/'全状态正式'/'summary.json'), 'Release')
    require(public['local_sha256']['responses.csv'] == digest(a/'responses.csv'), 'CSV')
    tape = np.empty((8, 16, 36), dtype=np.int16)
    tape[:, :, 0] = np.arange(16)
    tape[:, :, 1:] = np.random.default_rng(202612230411).integers(16, size=(8, 16, 35), dtype=np.int16)
    with (a/'responses.csv').open(encoding='utf-8-sig', newline='') as stream:
        table = list(csv.DictReader(stream))
    lookup = {(row['experiment'], row['shock'], int(row['month'])): row for row in table}
    require(len(table) == len(lookup) == 3108, 'Duplicate or missing dates')
    obs, reports = {}, {}
    for label, row in public['experiments'].items():
        obs[label] = archive_series(root, label, row, replay['cases'][label], tape)
        reports[label] = row['responses']
    for label, report in public['changes'].items():
        first, second = label.split('__')
        obs[label] = obs[first] - obs[second]
        reports[label] = report
    for label, x in obs.items():
        mu = x.mean(axis=0)
        # Sum of squared pairwise block differences divided by B^2(B-1).
        se = np.sqrt(sum((u-v)**2 for u, v in combinations(x, 2))/(8*8*7))
        for i, shock in enumerate(INNOVATIONS):
            rows = [lookup[label, shock, h] for h in range(37)]
            for prefix, value in [('', mu), ('se_', se)]:
                close([[float(r[prefix+k]) for k in tp.FIELDS] for r in rows], value[:, i])
            if i < 2:
                report = reports[label][shock]
                close(report['level'], mu[DATES, i])
                close(report['mcse'], se[DATES, i])
                close(report['prefix_change'], abs(.5*(x[:4, :, i].mean(0)-x[4:, :, i].mean(0))).max(0))
                # Equivalent maxima may differ by roundoff, including identically zero series.
                close(abs(mu[report['peak'], i, np.arange(34)]), abs(mu[:, i]).max(0))
    print('Checked both copies, 11 archives, 99 replay parts and 3108 response rows.')


if __name__ == '__main__':
    if len(sys.argv) == 3 and sys.argv[1] == '--local':
        verify_local(sys.argv[2])
    else:
        unittest.main()
