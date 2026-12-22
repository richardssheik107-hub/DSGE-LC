"""Projection replay checks. Optional --local ROOT KEY needs the private frozen artefacts."""
import csv
from itertools import combinations_with_replacement
import json
from pathlib import Path
import sys
import unittest

import numpy as np
from scipy.spatial import cKDTree

if __name__ == '__main__':
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.lc_evidence import feed_domain as domain
from scripts.lc_evidence.record import check_hashes, digest, read, require

pa, audit = domain.pa, domain.fr.audit
PRODUCER = 'E35.bond_euler_WID[1]'
SIZES = dict(impact=(16, 1), matched=(32, 69), second=(8, 69), holdout=(16, 96))


def prices(m, now, future):
    """Producer bond, forward FOC and spot forecast, on the audited interior branch."""
    n = len(now['spot'])
    c = future['consumption'][:, 1].reshape(n, 16)
    w = m.p.beta * (now['consumption'][:, 1, None] / c) ** m.p.gamma[1]
    p = future['spot'].reshape(n, 16)
    return np.column_stack((now['bond_price'] - w.mean(1),
                            (w * (p - now['forward'][:, None])).mean(1), p.mean(1)))


class ProjectionRelease(unittest.TestCase):
    def test_single_rule_at_both_successor_depths(self):
        # A known increment on the producer's own consumption. This low-order
        # witness is intentionally inexact and must retain the failed point.
        e = audit.fj.engine('same_all_peak_4_joint_direct')
        m = e.Jets().policy
        e.prepare(m)
        base = audit.prior.pa.qp.frozen_class(e)
        events = []

        class Witness(base):
            def evaluate(self, z, only_price=False):
                v = super().evaluate(z, only_price)
                if not only_price:
                    v[:, 8] += 1.e-6
                return v

            def __call__(self, x):
                result = super().__call__(x)
                events.append((x.copy(), result))
                return result

        engine = audit.driver(6).au.replay()
        samples, probes = [], []
        engine.follow(m, Witness(m, False), 'anchor', 1., np.array([[1]]), samples, probes)
        self.assertEqual([len(x) for x, _ in events], [1, 16, 1, 16, 256])
        self.assertEqual(probes[0]['branches'], 256)
        self.assertFalse(samples[0]['valid'])
        self.assertFalse(samples[0]['error'])
        for i in [0, 2, 3]:
            states, controls = events[i]
            expected = m.successors(states, controls).reshape(-1, m.ns)
            np.testing.assert_array_equal(expected, events[i+1][0])
        np.testing.assert_array_equal(events[0][0], events[2][0])
        now, child = events[0][1], events[1][1]
        z = prices(m, now, child)[0]
        row = samples[0]
        np.testing.assert_allclose(z, [row['raw'][PRODUCER], row['raw']['E22.futures_I'], row['forecast']],
                                   atol=1.e-14, rtol=0.)
        mixed = prices(m, now, base(m, False)(events[1][0]))[0]
        self.assertGreater(abs(z[0]-mixed[0]), 1.e-7)

    def test_published_coverage_and_gates(self):
        obj = read(domain.OUT)
        check_hashes(obj, domain.FILES)
        self.assertEqual(obj['plan']['limits'], [1.e-8, 1.e-12])
        self.assertEqual(obj['plan']['projection'], pa.PLAN)
        for key in pa.fp.PLAN['cases']:
            group = obj['cases'][key]
            entry = group['projection']
            self.assertEqual(group['T6']['policy'], entry['policy'])
            self.assertNotEqual(entry['policy'], entry['frozen'])
            meta = entry['tests']
            self.assertEqual(meta['width'], 442)
            self.assertTrue(0 < meta['rank'] <= meta['width'])
            self.assertGreater(meta['smallest'], meta['largest'] * 1.e-5)
            self.assertLess(meta['rms_out'], meta['rms_in'])
            self.assertEqual(set(entry['groups']), set(SIZES))
            self.assertEqual(set(entry['probes']), {'matched', 'holdout'})
            passed = {}
            for tag, (n, horizon) in SIZES.items():
                g = entry['groups'][tag]
                windows = g['windows']
                self.assertEqual(g['batch'], windows[str(horizon)])
                self.assertEqual(set(map(int, windows)), {horizon} | {h for h in (16, 34, 69) if h < horizon})
                for h, b in windows.items():
                    self.assertEqual(b['requested'], n * int(h))
                    self.assertEqual(b['passed'] + b['failed_rows'] + b['after'], b['requested'])
                    self.assertLessEqual(b['producer'], b['failed_rows'])
                valid = True
                if tag in entry['probes']:
                    checks = entry['probes'][tag]
                    valid = [a['t'] for a in checks] == [0, 34, 68] and all(
                        'error' not in a and a['branches'] == 256 and a['minimum_slack'] > 0
                        and a['settlement'] <= 1.e-12 and abs(a['absolute']) <= 1.e-8
                        and max(map(abs, a['ore_residuals'])) <= 1.e-8 and a['allocation_error'] <= 1.e-8
                        for a in checks)
                self.assertEqual(g['direct_ok'], valid)
                b = g['batch']
                passed[tag] = (valid and b['passed'] == n*horizon and b['peak'] <= 1.e-8
                               and b['minimum_slack'] > 0 and b['settlement'] <= 1.e-12
                               and g['state_link'] <= 1.e-8)
                self.assertEqual(passed[tag], g['passed'])
            self.assertEqual(entry['original'], all(passed[t] for t in ('impact', 'matched', 'second')))
            self.assertEqual(entry['complete'], all(passed.values()))


def coordinates(m, x, spot):
    d = x - m.base
    capacity = x[:, 6] + x[:, 9:11] @ m.p.ramp_weights
    d[:, 6] = (capacity - m.k0)*m.k0/capacity
    d[:, 12:14] += (x[:, 14:16]*(spot-x[:, 16])[:, None]
                    - m.base[14:16]*(spot-m.base[16])[:, None])
    return (d/m.widths)[:, np.r_[0:3, 4:14, 17:m.ns]]


def independent(m, old, x, proj, beta):
    """Reuse only T6. Rebuild the correction and settlement outside the loaded rule."""
    price = x[:, 16]
    for _ in range(4):
        z = coordinates(m, x, price)
        values = old.evaluate(np.column_stack((z, np.ones(len(z)))))
        u = z @ proj
        terms = [np.ones(len(z))]
        for degree, dim in enumerate((16, 12, 9, 6, 4), 1):
            terms.extend(np.prod(u[:, idx], axis=1)
                         for idx in combinations_with_replacement(range(dim), degree))
        values[:, :24] += np.column_stack(terms) @ beta
        levels = m.positive_anchor * (1. + values[:, :24])
        h = m.base[14:16] + values[:, 24:]
        price = levels[:, 4]
    return m.recover(x, levels, np.column_stack((h, -h.sum(1))))


def local(root, key):
    # Read every archived state, but only reevaluate the two noninitial dates
    # prescribed for both checkpoint paths. No fitting or selection by error.
    rules = root/'原料投影政策'
    folder = root/'原料投影冻结'/key
    m, current, meta = pa.pr.load_rule(key, rules, root/'原料随机')
    old = type(current).__bases__[0](m, False)
    info = read(folder/'audit.json')
    check_hashes(info, pa.FILES)
    require(info['solution'] == meta['correction'] and info['policy'] == meta['policy']
            and info['manifest'] == digest(rules/key/'metadata.json'), 'Rule')
    with np.load(rules/key/'rule.npz', allow_pickle=False) as payload:
        proj, beta = payload['proj'], payload['beta']
    data = root/'原料投影输入'/key/'projection.npz'
    require(digest(data) == meta['sample'], 'Training')
    with np.load(data, allow_pickle=False) as tr:
        design = tr['now'][8*64:] @ proj
    require(design.shape == (5632, 16), 'Training coordinates')
    selected, coords, cost = [], [], {}
    for stem in ['原料冻结6', '原料投影冻结']:
        directory = root/stem/key
        receipt = read(directory/'audit.json')
        require(receipt['policy'] == info['policy']
                and digest(directory/'rows.csv') == receipt['local_sha256']['rows.csv'], 'Replay')
        with (directory/'rows.csv').open(encoding='utf-8-sig', newline='') as stream:
            for row in csv.DictReader(stream):
                tag = row['tag']
                if stem == '原料投影冻结':
                    coords.append((json.loads(row['state']), float(row['spot'])))
                    if tag in ('matched', 'holdout') and int(row['path']) == 0 and int(row['t']) in (34, 68):
                        selected.append(row)
                if not row['error']:
                    raw = json.loads(row['raw'])
                    errors = [raw[k] for k in [PRODUCER, 'stock_interior', 'E22.futures_I', 'E22.futures_D',
                                               'E22.futures_F_subgradient']]
                    cost[stem, tag] = np.maximum(cost.get((stem, tag), 0.), np.abs(errors))
    for k, errors in cost.items():
        print(*k, 'producer, stock, max futures', *errors[:2], errors[2:].max())
    states, spots = map(np.asarray, zip(*coords))
    distance = cKDTree(design).query(coordinates(m, states, spots) @ proj, p=np.inf)[0]
    require(distance.min() > 1.e-11 and len(selected) == 4, 'Projection overlap or checkpoint count')
    x = np.array([json.loads(r['state']) for r in selected])
    today = independent(m, old, x, proj, beta)
    successor = m.successors(x, today).reshape(-1, m.ns)
    child = independent(m, old, successor, proj, beta)
    gaps = [abs(ref[k] - found[k]).max()
            for ref, found in [(today, current(x)), (child, current(successor))]
            for k in ('spot', 'forward', 'consumption', 'inv', 'q', 'h', 'next_bonds', 'raw_buy')]
    actual = prices(m, today, child)
    expected = [[json.loads(r['raw'])[PRODUCER], json.loads(r['raw'])['E22.futures_I'],
                 float(r['forecast'])] for r in selected]
    np.testing.assert_allclose(actual, expected, rtol=0., atol=1.e-13)
    mixed = prices(m, today, old(successor))
    require(max(gaps) <= 1.e-13, 'Corrected control mismatch')
    print('min projected distance', distance.min(), 'controls', max(gaps),
          'archive', abs(actual-expected).max(), 'mixed E35 shift', abs(actual[:, 0]-mixed[:, 0]).max())


if __name__ == '__main__':
    if len(sys.argv) == 4 and sys.argv[1] == '--local':
        local(Path(sys.argv[2]), sys.argv[3])
    else:
        unittest.main()
