"""#311. Verify relative-load bounds from polygon vertices and common-date path shares."""
import argparse
from decimal import Decimal, localcontext
from itertools import product
import json
from pathlib import Path
import sys
import unittest

import numpy as np

from scripts.lc_evidence import sc_relative_floor as s
from scripts.lc_evidence.record import digest, mapped, read, require, rows
from tests import test_lc_sc_market as hist, test_lc_sc_util_floor as parent


U = 10**18
DATES = parent.DATES
DESIGN = list(product(('main', 'wide'), ('linked', 'independent')))
near = parent.near


def design():
    parent.design()
    require(s.DESIGN == DESIGN and s.DATES == DATES and
            digest(s.DOC, True) == 'd99abfe2a6f37fe484e66290e46a98ac0995c5534112f02663a17fa235a21a59',
            'Frozen rule')


def public():
    design()
    upstream = parent.public()
    require(s.OUT.is_file(), 'Need complete #311 certificate')
    v = s.validate(read(s.OUT))
    require(v['upstream'] == digest(s.u.OUT, True) and v['pooled']['n'] == 4224
            and v['pooled']['bad'] == upstream['pooled']['primary']['bad']
            and set(v['local_sha256']) == {'ratios.csv', 'bounds.csv', 'windows.csv'}, 'Publication')
    for row, (group, label) in zip(v['cases'], hist.CASES, strict=True):
        pair = [r for r in upstream['cases'] if (r['group'], r['label']) == (group, label)]
        require(len(pair) == 2 and all(r['source'] == row['source'] and r['bad'] == row['bad']
                                       for r in pair), 'Same source and retained flags')
    return v


def ratio_ticks(a, b):
    with localcontext() as ctx:
        ctx.prec = 90
        return int(((Decimal(a).ln()-Decimal(b).ln())*U).to_integral_value())


def polygon(tl, th, sl, sh, other):
    """All feasible vertices from intersections of vertical, horizontal and sum constraints."""
    zero = Decimal(0)
    rl, rh = other if other is not None else (zero, th)
    vertices = set()
    for x in [sl, sh, tl-rl, tl-rh, th-rl, th-rh]:
        for y in [rl, rh, tl-x, th-x]:
            if sl <= x <= sh and rl <= y <= rh and tl <= x+y <= th and y > 0:
                vertices.add((x, y))
    require(vertices, 'Nonempty polygon')
    return vertices


def individual(r, w):
    """At ratio z find a feasible value of R directly, without corner interpolation."""
    with localcontext() as ctx:
        ctx.prec = 80
        z = (Decimal(w)/U).exp()
        a, b, c, d = [Decimal(r[k]) for k in ('tl', 'th', 'sl', 'sh')]
        lower, upper = [a/(1+z), c/z], [b/(1+z), d/z]
        if r['mode'] == 'linked':
            lower.append(Decimal(r['rl']))
            upper.append(Decimal(r['rh']))
        require(max(lower) <= min(upper) and min(lower) > 0, 'Shared S+R and S/R at this level')


def intervals(night, chart, quantity, tab):
    vintage = mapped([r for r in rows(night/'产量延续A/核验/vintages.csv',
                     read(s.pf.OUT)['local_sha256']['vintages.csv']) if r['source'] == 'th0723'], 'month')
    output = {}
    it = iter(tab)
    for band, mode in DESIGN:
        suffix = '' if band == 'main' else '_wide'
        sequence = []
        for i, m in enumerate(DATES):
            r, p = next(it), vintage[m]
            require((r['band'], r['mode'], r['month']) == (band, mode, m), 'Calendar order')
            a, b = int(r['sc']), int(r['remaining'])
            require(a == int(p['sc']) == quantity['sc'][i] and b == int(p['mica'])+int(p['salt'])
                    and a+b == quantity['primary'][i], 'Physical volumes')
            limits = [Decimal(chart[m][k+suffix]) for k in ('primary_low', 'primary_high', 'sc_low', 'sc_high')]
            require([Decimal(r[k]) for k in ('tl', 'th', 'sl', 'sh')] == limits, 'Unmodified #292 bands')
            rem = tuple(Decimal(r[k]) for k in ('rl', 'rh'))
            if mode == 'linked':
                for delta, actual in zip((Decimal('-.5'), Decimal('.5')), rem):
                    implied = sum((Decimal(p[key])+delta)/(Decimal(p[key+'_rate'])/100-delta/100)
                                  for key in ('mica', 'salt'))
                    require(abs(actual-implied) < Decimal('.000001'), 'Rounded rates, not SC rates')
            vertices = polygon(*limits, rem if mode == 'linked' else None)
            require(rem == (min(y for x, y in vertices), max(y for x, y in vertices)), 'R extrema')
            z = [ratio_ticks(x, y) for x, y in vertices]
            require([int(r[k]) for k in ('y', 'lo', 'hi')] == [ratio_ticks(a, b), min(z), max(z)],
                    'Joint ratio endpoints')
            sequence.append(r)
        output[band, mode] = sequence
    require(not list(it), 'All date bands')
    return output


def proofs(v, paths, detail):
    it = iter(detail)
    n = 0
    for band, mode in DESIGN:
        points, records, raw = paths[band, mode], [], []
        for omit in ['', *DATES]:
            r = next(it)
            use = [a for a in points if a['month'] != omit]
            keep = parent.market.omit(omit)
            incidence = np.diff(np.eye(22, dtype=int), axis=0)[keep][:, [t != omit for t in DATES]]
            require((r['band'], r['mode'], r['omit'], int(r['n'])) == (band, mode, omit, len(keep))
                    and np.all(abs(incidence).sum(1) == 2), 'Full and non-bridged deletions')
            y, lo, hi = [[int(a[k]) for a in use] for k in ('y', 'lo', 'hi')]
            parent.verify_proof(r, y, lo, hi, incidence, False)
            for a, x in zip(use, json.loads(r['witness']), strict=True):
                individual(a, x)
                n += 1
            share = np.array([int(a['sc'])/(int(a['sc'])+int(a['remaining'])) for a in use])
            sd = np.std(incidence @ (np.log(share)-np.log1p(-share)), ddof=1)
            near(sd, float(r['raw']))
            raw.append(sd)
            records.append((float(r['lower']), float(r['upper']), omit))
        summary = v['floors'][band+'_'+mode]
        near(v['raw'], [raw[0], min(raw), max(raw)])
        near(summary['full'], records[0][:2])
        near(summary['relaxed'], [min(values) for values in list(zip(*records))[:2]])
        near(summary['gap'], max(b-a for a, b, t in records))
        require(summary['omit'] == min(records, key=lambda t: t[1])[2], 'Envelope witness')
    require(n == 4*(22+22*21) and not list(it), 'Every retained level checked')


def model(day, group, label, meta, reference):
    """Independent three-route linear solve. Compare log odds of SC share, same window."""
    line = 1+int(label in ('line', 'both'))
    ore = 1+int(label in ('ore', 'both'))
    simulated, flags = [], []
    for d, starts in hist.prior.STARTS.items():
        z = hist.archive(day, group, label, d, meta['inputs'][d])
        flow, _ = hist.route(reference, z['state'], z['q'], line, ore)
        if 'q_sc' in z:
            near(flow, np.stack([z['q_'+k][:, :-1] for k in ('sc', 'mica', 'salt')], axis=2), 1.e-12)
        share = flow[:, :, 0]/z['q'][:, :-1]
        require((share > 0).all() and (share < 1).all(), 'Positive other production')
        log_odds = np.log(share)-np.log1p(-share)
        for t in starts:
            delta = np.diff(log_odds[:, t:t+22], axis=1)
            simulated.extend(np.sqrt(((delta-delta.mean(axis=1, keepdims=True))**2).sum(1)/20))
            flags.extend((~z['passed'][:, t:t+22]).any(1))
    return simulated, flags


def verify_factors(r, values, floors):
    for key, f in floors.items():
        for span, b in zip(('full', 'relaxed'), r['bounds'][key], strict=True):
            near(b[3]*max(values), f[span][0])
            require(sum(x < f[span][0] for x in values) == b[0], 'Independent exclusions')


def local(base, night, archive, market, out, preview=None):
    design()
    v = read(out/'audit.json')
    if preview is not None:
        s.validate(v, preview)
        original = read(preview/'audit.json')
        require(v['upstream'] == digest(preview/'audit.json', True), 'Preview trace')
    else:
        require(v == public(), 'Full private/public record')
        original = read(s.u.OUT)
    data = {k: rows(out/k, h) for k, h in v['local_sha256'].items()}
    qty, chart, _ = parent.inputs(base, night, archive)
    paths = intervals(night, chart, qty, data['ratios.csv'])
    proofs(v, paths, data['bounds.csv'])
    ref = s.sm.t.rule.ss.ja.Joint(dict(s=4, label='separate'))
    panel = iter(data['windows.csv'])
    values, independent, bad = [], [], []
    configs = hist.CASES[:9] if preview is not None else hist.CASES
    for r, (g, label) in zip(v['cases'], configs, strict=True):
        path = market/g/label
        info = read(path/'summary.json')
        source = digest(path/'windows.npz')
        require(info['sha'] == source == r['source'] and
                [p['source'] for p in original['cases'] if (p['group'], p['label']) == (g, label)]
                == [source]*2, 'Same model archives')
        x, flags = model(market.parent, g, label, info, ref)
        with np.load(path/'windows.npz', allow_pickle=False) as z:
            np.testing.assert_array_equal(flags, z['flags'])
        archived = []
        for i, (value, failed) in enumerate(zip(x, flags, strict=True)):
            item = next(panel)
            require((item['group'], item['label'], int(item['index']), item['bad']) ==
                    (g, label, i, str(bool(failed))), 'No filtered path')
            archived.append(float(item['sd']))
            near(value, archived[-1], 1.e-13)
        # Reconcile the archived factors exactly, then verify against the
        # independent simulation in SD units, before division by a small SD.
        parent.check_window(r, archived, flags, v['floors'])
        verify_factors(r, x, v['floors'])
        values.extend(archived)
        independent.extend(x)
        bad.extend(flags)
    require(not list(panel), 'No extra model rows')
    parent.check_window(v['pooled'], values, bad, v['floors'])
    verify_factors(v['pooled'], independent, v['floors'])
    print('Preview' if preview is not None else 'Complete', '92 minima, 1936 joint capacity witnesses,',
          len(values), 'model windows.')


class Relative(unittest.TestCase):
    def test_public(self):
        public()

    def test_plan(self):
        design()

    def test_corners(self):
        fixed = list(map(Decimal, (100, 120, 40, 70)))
        for mode, bounds in [('linked', (50, 60)), ('independent', (30, 80))]:
            low, high = s.intervals(*fixed, mode)
            self.assertEqual((low, high), bounds)
            row = dict(tl=fixed[0], th=fixed[1], sl=fixed[2], sh=fixed[3], rl=low, rh=high, mode=mode)
            a, b = s.tick(row['sl'], high), s.tick(row['sh'], low)
            for w in (a+2, (a+b)//2, b-2):
                x, y = s.recover(row, w)
                individual(row, w)
                self.assertTrue(100 <= x+y <= 120)
                self.assertEqual(ratio_ticks(x, y), w)
            with self.assertRaises(ValueError):
                s.recover(row, b+10)
        with self.assertRaises(ValueError):
            s.intervals(100, 120, 40, 105, 'independent')

    def test_common_capacity(self):
        a = np.exp(np.array([.1, .4, .2, .5]))
        b = 1/a
        k = np.array([.2, .5, .6, .3])
        delta = lambda z: np.diff(np.log(z))
        near(delta(a/b), delta(a/k)-delta(b/k))
        near(np.std(delta(a), ddof=1)-np.std(delta(b), ddof=1), 0.)
        self.assertGreater(np.std(delta(a/b), ddof=1), .1)


if __name__ == '__main__':
    if sys.argv[1:2] == ['--local']:
        parser = argparse.ArgumentParser()
        parser.add_argument('paths', nargs=5, type=Path)
        parser.add_argument('--preview', type=Path)
        args = parser.parse_args(sys.argv[2:])
        local(*args.paths, args.preview)
    else:
        unittest.main()
