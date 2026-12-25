"""#377. Independent audit from daily archives, unscaled portfolio controls and saved tree transitions."""
import argparse
import json
from pathlib import Path
from statistics import median
import unittest

import numpy as np

from scripts.lc_evidence import live_interest as li, live_interest_run as ref
from scripts.lc_evidence.record import VERIFY, digest, mapped, read, require, rows


def month(code):
    return int(code[:4])*12+int(code[5:])-1


def symbol(m):
    return f'LC{(m//12)%100:02}{m%12+1:02}'


def daily(study, src):
    run = study/'真实校准_20261225'
    old = study/'第一阶段_产业依据与方程检验/研究复核/补采_期货'
    later = read(ref.ev.REG)['sources']
    records = {}
    date_set = set()
    for serial in range(month('2024-01'), month('2027-07')):
        code = symbol(serial)
        if code <= 'LC2609':
            file = old/('sina_'+code.lower()+'.txt')
            [spec] = [r for r in read(ref.ev.lo.FUTURES)['files'] if r['name'] == file.name]
        elif code <= 'LC2701':
            spec = later['sina'+code[2:]]
            file = run/'后段核对来源A'/spec['file']
        else:
            spec = read(li.REG)[code+'.txt']
            file = src/(code+'.txt')
        require(digest(file) == spec['sha256'] and spec['url'].endswith('symbol='+code), 'Archive')
        s = file.read_text('utf8')
        data = json.loads(s[s.index('['):s.rindex(']')+1])
        for x in data:
            day = x['d']
            require((day, code) not in records, 'Unique instrument')
            records[day, code] = (int(float(x['p'])), int(float(x['v'])))
            if code <= 'LC2612':
                date_set.add(day)
    return sorted(date_set), records


def market(study, src, out, cert):
    dates, ticks = daily(study, src)
    run = study/'真实校准_20261225'
    physical = mapped(rows(run/'工艺A/routes.csv', read(ref.ROUTES)['local_sha256']['routes.csv']), 'month')
    sha = cert['local_sha256']
    panel = mapped(rows(out/'market.csv', sha['market.csv']), 'month')
    lines = rows(out/'legs.csv', sha['legs.csv'])
    source = {(r['date'], r['contract']): r for r in lines}
    require(len(lines) == len(source) == 35*12, 'All contracts')
    actual = {}
    for t, r in panel.items():
        num = month(t)
        day = [d for d in dates if d.startswith(t)][9]
        require(day == r['day'], 'Session')
        a = physical[t]
        q = float(a['total_t'])-float(a['recycle_t'])
        require(q == float(r['primary']) and float(a['total_t']) == float(r['including_recycled']), 'Tonnes')
        positions = []
        for h in range(12):
            k = day, symbol(num+h)
            y = source[k]
            if k in ticks:
                require(ticks[k] == (int(y['oi']), int(y['volume'])), 'Raw p vs v')
            else:
                require(not y['oi'] and y['state'] == ('not_listed' if k[1] < 'LC2401' else 'absent'),
                        'No invented open interest')
            if h > 0:
                positions.append(ticks[k][0] if k in ticks else None)
        strip = sum(positions) if None not in positions else None
        for name, val in zip(('near', 'strip'), (positions[0], strip), strict=True):
            require(r[name] == (str(val) if val is not None else ''), 'Ceiling')
            if val is not None:
                actual[t, name, 'primary'] = val/q
                actual[t, name, 'including_recycled'] = val/float(a['total_t'])
    for field in ('near', 'strip'):
        v = [actual[t, field, 'primary'] for t in sorted(panel)[:9] if (t, field, 'primary') in actual]
        item = cert['early'][field]
        np.testing.assert_allclose([min(v), median(v), max(v)], [item[k] for k in ('min','median','max')],
                                   rtol=0., atol=1.e-13)
    for w in cert['windows']:
        key = w['measure'], w['unit']
        first, last = ref.P['windows'][w['window']]
        values = [v for (t, *args), v in actual.items() if first <= t <= last and tuple(args) == key]
        require((len(values), min(values), median(values), max(values)) ==
                tuple(w[k] for k in ['n', 'min', 'median', 'max']), 'Empirical ranges')
        count = [sum(v >= m['need'] for v in values) for m in cert['models']]
        require(w['parent'] == count[10] and w['focus'] == count[16] and
                w['some'] == sum(y > 0 for y in count) and
                w['every_observed'] == sum(y == len(values) for y in count), 'Case counts')
    ends = rows(out/'cfa.csv', sha['cfa.csv'])
    for r in ends:
        date = max(t for t in dates if t.startswith(r['month']))
        require(date == r['day'], 'Calendar end')
        if r['missing']:
            require(not r['oi'] and not r['matches'] and not r['next_matches'], 'No end-month imputation')
        else:
            all_lots = sum(pair[0] for (d, _), pair in ticks.items() if d == date)
            require(all_lots == int(r['oi']) == int(r['next_cfa']), 'Product-level check')
    print('Calendar, instrument slots, overlapping windows:', len(panel), len(lines), len(cert['windows']))


def policies(study, out, cert):
    live = study/'实据校核_20261225'
    with np.load(live/'上限树A/c016/worker/d3/solution.npz', allow_pickle=False) as base:
        qbar = base['x0'][0, 4]  # predetermined production at the common stationary anchor
    for row in cert['models']:
        i = row['case']
        f = live/'双标尺B'/str(i % 4)/f'p{i:03}.npz'
        require(digest(f) == read(ref.score.OUT)['cases'][i]['artifact'], 'Replicated model')
        with np.load(f, allow_pickle=False) as z:
            h = z['h']
            np.testing.assert_allclose(h, np.asarray(row['net'])*qbar, rtol=0., atol=1.e-12)
            for side in (-1, 1):
                require(abs(sum(max(0., side*a) for a in h)/qbar-row['need']) < 1.e-11, 'Both sides')
    nodes = rows(out/'nodes.csv', cert['local_sha256']['nodes.csv'])
    checked = 0
    for row in cert['trees']:
        if not row['eligible']:
            require(not row['levels'], 'No failed tree')
            continue
        depth = row['depth']
        require(row['engine'] == 372, 'No admitted continuation in this archive')
        folder = live/'上限树A/c016'/row['closure']/f'd{depth}'
        with np.load(folder/'solution.npz', allow_pickle=False) as z:
            for i in range(depth):
                # Read x_{t+1} from disk, not re-solved or recovered decisions.
                x = z[f'x{i+1}'].reshape(8**i, 8, -1)
                v = z[f'v{i}']
                require(abs(x[:, :, 4]-qbar*np.exp(v[:, :1])).max() < 1.e-11 and
                        abs(x[:, :, 14:16]-v[:, None, -8:-6]).max() < 1.e-11, 'State indexing')
                booked = x[:, 0, 14:16]
                net = np.c_[booked, -booked.sum(1)]
                ratio = np.maximum(net, 0).sum(1)/x[:, 0, 4]
                got = [float(t['ratio']) for t in nodes if t['closure'] == row['closure'] and
                       int(t['depth']) == depth and int(t['date']) == i]
                np.testing.assert_allclose(ratio, got, rtol=0., atol=1.e-11)
                summary = row['levels'][i]
                np.testing.assert_allclose([min(ratio), median(ratio), max(ratio)],
                                           [summary[k] for k in ('min','median','max')], rtol=0., atol=1.e-11)
                checked += len(got)
    require(checked == len(nodes) == 166, 'All nonterminal choices')
    print('Models and independent node reconstructions:', len(cert['models']), checked)


class InterestChecks(unittest.TestCase):
    def test_one_side(self):
        self.assertEqual(li.ratio([-1, 1, 0], 1), 1)
        np.testing.assert_array_equal(li.ratio([[-1, -2, 3], [6, -4, -2]], [1, 2]), [3, 3])
        for h, q in [([1, 2, 3], 1), ([1, -1], 1), ([2, 0, -2], 0), ([0, float('nan'), 0], 1)]:
            with self.assertRaises(ValueError):
                li.ratio(h, q)

    def test_missing(self):
        x = li.combine([1]*10+[None], [True]*11)
        self.assertIsNone(x['strip'])
        self.assertIsNone(x['listed'])
        self.assertEqual(x['near'], 1)
        y = li.combine([None]+[2]*10, [False]+[True]*10)
        self.assertIsNone(y['near'])
        self.assertIsNone(y['strip'])
        self.assertEqual(y['listed'], 20)
        self.assertEqual(li.combine([0]+[1]*10, [True]*11)['strip'], 10)

    def test_fields(self):
        day, c = '2024-05-17', 'LC2406'
        data = {c: {day: {'p': '3', 'v': '41'}}}
        db = {c: dict(expected_start='2023-07-21', checked_expiry='2024-06-17')}
        self.assertEqual(ref.leg(c, day, data, db)['oi'], 3)
        with self.assertRaises(ValueError):
            ref.leg(c, '2024-06-28', data, db)
        with self.assertRaises(ValueError):
            ref.lots(2.5)

    def test_provenance(self):
        cert = ref.check(read(li.OUT))
        self.assertEqual(cert['early']['strip']['n'], 5)
        self.assertEqual(cert['qa']['tick'], 165)
        self.assertEqual(len(cert['qa']['holes']), 3)


if __name__ == '__main__':
    args = argparse.ArgumentParser()
    args.add_argument('--local', nargs=3, type=Path, required=True)
    study, src, out = args.parse_args().local
    x = ref.check(read(out/'audit.json'))
    if li.OUT.exists():
        require(read(li.OUT) == x, 'Same record')
    market(study, src, out, x)
    policies(study, out, x)
