"""#315 archive, timing, market and process audit without loading high-order tensors.

--local DAY OUT reads all archived blocks, regenerates the shock tapes and
failure flags, and recomputes every window and paired difference from levels.
"""
import argparse
import csv
from itertools import product
import json
from pathlib import Path
import sys
import unittest

import numpy as np
from scipy.spatial import ConvexHull

from scripts.lc_evidence import sc_tail_market as s
from scripts.lc_evidence.record import check_hashes, digest, read, require
from tests import test_lc_sc_market as h, test_lc_sc_util_floor as floor


LABELS = ['ore', 'both']
VERSIONS = ['original', 'revised', 'independent']
DESIGN = dict(h.prior.SPEC, independent=(16, 240, 202612250310))
STARTS = dict(h.prior.STARTS, independent=h.prior.STARTS['long'])
VIEWS = list(product(h.VIEWS, h.WEIGHTS))
COLUMNS = 'pq pi partial_ib_pq lag_qi sd_p sd_q sd_i sd_b'.split()
PICK = [h.market.LABELS.index(c) for c in COLUMNS]
near = h.near


def design():
    require(digest(s.DOC, True) == 'bda3f1cd8e2335116518af8491fa2934abee0e1654567b458e1fae116acaa037'
            and s.PLAN['starts'] == STARTS and s.VARIANTS == VIEWS and s.LABELS == LABELS
            and s.IDX == PICK and s.VERSIONS == VERSIONS and s.COLS == COLUMNS
            and s.tail.OUT not in s.FILES and all(x in s.FILES for x in
            (s.sm.OUT, s.u.OUT, s.rel.OUT, s.tail.sol.OUT, s.sync.OUT)), 'Independent source lock')


def public():
    design()
    require(s.OUT.is_file(), 'Final #315 certificate required')
    v = s.validate(read(s.OUT))
    solution = read(s.tail.sol.OUT)
    for r in v['reports']:
        old, = [t for t in solution['cases'] if t['case'] == r['label']]
        require(old['orders'][-1] == r['policy'] and old['correction'] == r['previous']
                and len({x['archive'] for x in r['histories']}) == 5, 'Parent and five distinct archives')
        for name, data in zip(VERSIONS, r['results'], strict=True):
            d = data['production']
            n = 144 if name == 'independent' else 352
            require(set(d['sd']) == {'primary', 'sc', 'relative'} and d['n'] == n and
                    len(data['cases']) == 18 and [*d['by_design']] ==
                    (['independent'] if name == 'independent' else ['first', 'long']), 'Separate designs')
            for a in data['cases']:
                require(a['bad'] == d['bad'] and 0 <= a['hull']-a['hull_bad'] <= a['joint']-a['joint_bad']
                        <= n-d['bad'] and np.isfinite(a['med']).all() and min(a['med'][4:]) > 0, 'Market rows')
        for key in ('combined', 'first', 'long'):
            a = r['paired'][key]
            for (view, w), row in zip(VIEWS, a['comparisons'], strict=True):
                require((row['view'], row['weight']) == (view, w) and len(row['max_abs']) == 8
                        and np.all(np.abs(row['med']) <= row['max_abs'])
                        and len(row['lost']) == len(row['gained']) == 13
                        and np.all(np.add(row['lost'], row['gained']) <= a['n']), 'Paired comparisons')
    require({'market.csv', 'paired.csv', 'routes.csv', 'failures.csv'} <= v['local_sha256'].keys(),
            'Raw failure history must not disappear')
    return v


def stream(file, sha):
    require(digest(file) == sha, 'Private table '+file.name)
    with file.open(encoding='utf-8-sig', newline='') as src:
        yield from csv.DictReader(src)


def ancestry(day, r):
    label = r['label']
    for folder, names, files in [('重解A', ('prior', 'previous'), s.tail.rule.FILES),
                                 ('财富扩围A', ('sample', 'correction'), s.tail.t.FILES)]:
        path = day/folder/'rules'/label
        meta = read(path/'metadata.json')
        check_hashes(meta, files)
        require(meta['policy'] == r['policy'] and r[names[0]] == meta['sample'] == digest(path/'training.npz')
                and r[names[1]] == meta['correction'] == digest(path/'rule.npz'), 'Coefficients and sample')
    require(digest(day/'重解A/series'/label/'order6.npz') == r['policy'], 'Same sixth-order series')
    old, new = [day/k/'rules'/label for k in ('重解A', '财富扩围A')]
    with np.load(old/'rule.npz', allow_pickle=False) as a, np.load(new/'rule.npz', allow_pickle=False) as b:
        np.testing.assert_array_equal(a['proj'], b['proj'])
        require(a['beta'].shape == b['beta'].shape == (442, 24) and not np.array_equal(a['beta'], b['beta']),
                'Only correction coefficients changed')
    with np.load(old/'training.npz', allow_pickle=False) as x, np.load(new/'training.npz', allow_pickle=False) as y:
        for k in ('now', 'after', 'errors'):
            np.testing.assert_array_equal(x[k], y[k][:6144])
        states = x['states'].reshape(96, 64, 27)
        z = y['added'].reshape(4, 2, 64, 27)
        centers = []
        for j, t in enumerate((59, 71, 83, 95)):
            near(z[j, :, :, :11], np.stack([states[t, :, :11]]*2))
            near(z[j, :, :, 14:], np.stack([states[t, :, 14:]]*2))
            l, r_ = z[j, :, :, 11:14]
            origin = (l+r_)*.5
            centers.append(origin)
            near((l-r_)*.5, np.sqrt(360/(t+1))*(states[t, :, 11:14]-origin))
        near(np.ptp(np.vstack(centers), axis=0), np.zeros(3))


def history(day, r, rec, failed):
    key, d = rec['version'], rec['design']
    old = key == 'original'
    n, T, seed = DESIGN[d]
    used = {t for j in STARTS[d] for t in range(j, j+22)}
    root = day/('重解A' if old else '财富扩围A')/'histories'/r['label']/d
    a = read(root/'audit.json')
    m = a['meta']
    check_hashes(m, s.tail.rule.FILES if old else s.tail.pair.FILES)
    require(digest(root/'audit.json') == rec['archive'] and m['policy'] == rec['policy']
            and m['training_rows'] == rec['training'] and m['correction'] == rec['correction']
            and m['design'] == d and m['label'] == r['label'], 'History identity')
    keys = 'spot q inv physical forward state q_sc q_mica q_salt passed sign peak'.split()
    chunks, end, count = [], None, 0
    for t, block in zip(range(0, T, 12), a['blocks'], strict=True):
        file = root/f't{t}.npz'
        require(block['time'] == t and digest(file) == block['sha']
                and read(file.with_suffix('.json')) == dict(block, input=m), 'All 12-month blocks')
        with np.load(file, allow_pickle=False) as z:
            raw = abs(z['raw'])
            peak = raw.max(2)
            valid = (peak <= 1.e-8) & (z['floor'] > 0.) & (z['settlement'] <= 1.e-12)
            np.testing.assert_array_equal(peak, z['peak'])
            np.testing.assert_array_equal(valid, z['passed'])
            require(valid.shape == (12, n) and (~valid).sum() == block['failures'], 'Original thresholds')
            if end is not None:
                np.testing.assert_array_equal(end, z['state'][0])
            end = z['last']
            for i, j in np.argwhere(~valid):
                q = failed.pop((r['label'], key, d, t+int(i), int(j)))
                require(q['in_window'] == str(t+i in used) and float(q['peak']) == peak[i, j]
                        and q['binding'] == str(z['labels'][raw[i, j].argmax()])
                        and int(q['shock']) == z['sign'][i, j] and float(q['floor']) == z['floor'][i, j],
                        'Exact trigger and window membership')
                count += int(t+i in used)
            chunks.append({k: z[k] for k in keys})
    data = {k: np.vstack([p[k] for p in chunks]).swapaxes(0, 1) for k in keys}
    tape = np.random.default_rng(seed).integers(16, size=(n, T-1))
    np.testing.assert_array_equal(data['sign'], np.column_stack([np.arange(n) % 16, tape]))
    fail = ~data['passed']
    dates = np.flatnonzero(fail.any(0))
    require(rec['failures'] == fail.sum() and rec['in_window'] == count
            and rec['complete'] == (~fail.any(1)).sum() and rec['peak'] == data['peak'].max()
            and rec['first'] == (int(dates[0]) if len(dates) else None), 'Full-horizon failures')
    return data


def levels(z, d, ref, label):
    units, k = h.route(ref, z['state'], z['q'], 1+int(label == 'both'), 2)
    near(units, np.stack([z['q_'+key][:, :-1] for key in ('sc', 'mica', 'salt')], axis=2), 1.e-12)
    idx = [(d, j, i) for j in STARTS[d] for i in range(DESIGN[d][0])]
    def get(x):
        return np.stack([x[i, j:j+22] for _, j, i in idx])
    values = {key: get(z[key]) for key in ('spot', 'q', 'forward', 'inv', 'physical', 'q_sc')}
    values['k'] = get(k)
    return idx, values, (~get(z['passed'])).any(1)


def stats(x):
    a, b, y = x.transpose(2, 0, 1)
    def center(z):
        return (z-z.mean(1, keepdims=True)).ravel()
    cov = np.cov([center(t) for t in (a, b, y)])
    sd = np.sqrt(np.diag(cov))
    var = cov[0, 0]+cov[1, 1]-2*cov[0, 1]
    return dict(corr=cov[0, 1]/(sd[0]*sd[1]), opposite=np.mean(a*b < 0), relative=np.sqrt(var)/sd[2],
                amplitude=(sd[0]-sd[1])**2/var, imperfect=np.sqrt(var-(sd[0]-sd[1])**2)/sd[2])


def check_routes(r, idx, z, flags, tab, refs):
    x = np.stack([np.diff(np.log(q), axis=1) for q in (z['q_sc'], z['q']-z['q_sc'], z['q'])], axis=2)
    sd = np.stack([np.std(np.diff(np.log(q), axis=1), axis=1, ddof=1)
                   for q in (z['q']/z['k'], z['q_sc']/z['k'], z['q_sc']/(z['q']-z['q_sc']))], axis=1)
    mask = x[:, :, 0]*x[:, :, 1] < 0
    p = r['production']
    saved = []
    for i, (d, start, path) in enumerate(idx):
        row = next(tab)
        require((row['label'], row['version'], row['design'], int(row['start']), int(row['path']),
                 row['failed']) == (r['cases'][0]['label'], r['version'], d, start, path, str(bool(flags[i]))),
                'Route row order')
        np.testing.assert_array_equal(mask[i], [c == '1' for c in row['opposite']])
        saved.append([float(row[k]) for k in s.ROUTES])
    stored = np.array(saved)
    near(stored, sd, 1.e-13)
    for j, key in enumerate(s.ROUTES):
        record = p['sd'][key]
        floor.check_window(record, stored[:, j], flags, refs[key])
        for name, threshold in refs[key].items():
            for span, result in zip(('full', 'relaxed'), record['bounds'][name], strict=True):
                near(result[3]*sd[:, j].max(), threshold[span][0])
                require(sum(sd[:, j] < threshold[span][0]) == result[0], 'Load gap')
    for name, q in [('gross', x), *[(d, x[[k[0] == d for k in idx]]) for d in p['by_design']]]:
        target = p['gross'] if name == 'gross' else p['by_design'][name]
        for k, value in stats(q).items():
            near(value, target[k])
    shares = mask.mean(1)
    require(p['opposite'] == mask.sum() and p['maximum_opposite'] == max(shares), 'Gross directions')
    for view, counts in p['hits'].items():
        low, high = read(s.sync.OUT)['history'][view]['bounds']['opposite']
        require(counts == [sum(shares >= low), sum((shares >= low) & (shares <= high))], 'Direction ranges')
    return mask, sd


def checks(grid, x, flags, proofs):
    """Validate any joint hit with primal and dual witnesses and a separate facet screen."""
    lo, hi = grid.reshape(-1, 8).min(0), grid.reshape(-1, 8).max(0)
    ok = (lo <= x) & (x <= hi)
    joint, vol = ok[:, :4].all(1), ok[:, 4:].all(1)
    hull = np.zeros(len(flags), dtype=bool)
    clock = 0
    if joint.any():
        faces = ConvexHull(grid[..., :4].reshape(-1, 4)).equations
        for i in np.flatnonzero(joint):
            item = proofs.pop(int(i))
            point = x[i, :4]
            dist = h.proofs(grid, point, item)
            facets = (faces[:, :4] @ point+faces[:, 4])/abs(faces[:, :4]).sum(1)
            require(facets.max() <= dist+1.e-8 and (facets.max() >= -1.e-8 or dist <= 1.e-8),
                    'Convex support certificate')
            hull[i] = dist <= 1.e-8
            one = sum(np.all((z[:, :4].min(0) <= point) & (point <= z[:, :4].max(0))) for z in grid)
            require(item['failed'] == flags[i] and item['clocks'] == one, 'Same quote support')
            clock += int(one > 0)
    scale = lo[4:]/x[:, 4:]
    factor = scale.max(1)/np.min(hi[4:]/x[:, 4:], 1)
    match = np.column_stack([ok, joint, hull, vol, joint & vol, factor <= 1.])
    return match, clock, factor.min(), scale.min(0)


def market(r, idx, z, flags, grid, tab, proofs):
    table = {}
    for (view, w), row in zip(VIEWS, r['cases'], strict=True):
        key = row['label'], row['version'], view, w
        group, norm = view.split('_')
        y = z['q_sc'] if group == 'sc' else z['q']
        normed = y/z['k'] if norm == 'load' else y
        inv = (1-w)*z['inv']+w*z['physical']
        x = h.model_moments(np.stack([z['spot'], normed, inv, z['forward']], axis=2))[:, PICK]
        matches, clock, factor, span = checks(grid[view], x, flags, proofs.setdefault(key, {}))
        require(not proofs.pop(key), 'No extraneous LP')
        counts = matches.sum(0).tolist()
        require(row['single'] == counts[:8] and counts[8:] == [row[k] for k in s.CHECKS[8:]]
                and row['bad'] == sum(flags) and row['joint_bad'] == sum(matches[flags, 8])
                and row['hull_bad'] == sum(matches[flags, 9]) and row['clock'] == clock, 'Economic counts')
        near(row['med'], np.median(x, axis=0))
        near(row['best_ratio'], factor)
        near(row['min_multiplier'], span)
        values = []
        for i, (d, start, path) in enumerate(idx):
            a = next(tab)
            require((a['label'], a['version'], a['view'], float(a['weight'])) == key
                    and (a['design'], int(a['index']), int(a['start']), int(a['path']), a['failed']) ==
                    (d, i, start, path, str(bool(flags[i]))) and
                    a['passes'] == ''.join('1' if b else '0' for b in matches[i]), 'Market ordering and flags')
            values.append([float(a[c]) for c in COLUMNS])
        near(x, values, 5.e-12)
        table[view, w] = (matches, np.array(values))
    return table


def paired(row, old, new, tab):
    before, after = old['market'], new['market']
    require(old['keys'] == new['keys'], 'Only matched dates')
    for name, piece in [('combined', slice(None)), ('first', slice(64)), ('long', slice(64, None))]:
        summary = row['paired'][name]
        for key, comp in zip(VIEWS, summary['comparisons'], strict=True):
            am, x = before[key]
            bm, y = after[key]
            delta = y[piece]-x[piece]
            near(comp['max_abs'], np.max(abs(delta), axis=0), 1.e-15)
            near(comp['med'], np.median(delta, axis=0), 1.e-15)
            require(comp['lost'] == (am & ~bm)[piece].sum(0).tolist() and
                    comp['gained'] == (~am & bm)[piece].sum(0).tolist(), 'Both directions of every decision')
            if name == 'combined':
                values = []
                for d, j, i in old['keys']:
                    r = next(tab)
                    require((r['label'], r['view'], float(r['weight']), r['design'], int(r['start']),
                             int(r['path'])) == (row['label'], *key, d, j, i), 'Exact window pair')
                    values.append([float(r[k]) for k in COLUMNS])
                np.testing.assert_array_equal(values, delta)
        gap = new['sd'][piece]-old['sd'][piece]
        near(summary['sd_max_abs'], np.max(abs(gap), axis=0), 1.e-13)
        near(summary['sd_median'], np.median(gap, axis=0), 1.e-13)
        for k in ('opposite', 'flag'):
            a, b = old[k][piece], new[k][piece]
            require((b & ~a).sum() == summary[k+'_added'] and (a & ~b).sum() == summary[k+'_removed'],
                    'All flag and direction transitions')


def local(day, out):
    v = public()
    require(v == read(out/'audit.json'), 'Public/private comparison')
    raw = {k: stream(out/k, sha) for k, sha in v['local_sha256'].items()}
    failures, proofs = {}, {}
    for a in raw.pop('failures.csv'):
        tag = a['label'], a['version'], a['design'], int(a['t']), int(a['path'])
        require(tag not in failures, 'Unique failures')
        failures[tag] = a
    for a in raw.pop('support.csv', []):
        tag = a['label'], a['version'], a['view'], float(a['weight'])
        details = proofs.setdefault(tag, {})
        i = int(a['index'])
        require(i not in details, 'Unique LP')
        details[i] = {k: json.loads(a[k]) for k in ('distance', 'gap', 'contrast', 'weights', 'nearest', 'clocks')}
        details[i]['failed'] = a['failed'] == 'True'
    ref = s.sm.t.rule.ss.ja.Joint(dict(s=4, label='separate'))
    # Descriptive extrema after the registered checks. These do not gate a
    # candidate or alter dates. Keep historical ranges paired by output view.
    targets = read(s.sm.OUT)['targets']
    minima = {k: np.full(8, np.inf) for k in h.VIEWS}
    maxima = {k: np.full(8, -np.inf) for k in h.VIEWS}
    for report in v['reports']:
        ancestry(day, report)
        label = report['label']
        file = day/'市场窗口A/supply'/label/'windows.npz'
        require(digest(file) == report['baseline'], 'Exact #299 history')
        with np.load(file, allow_pickle=False) as z:
            grid = {key: z[key][:, :, PICK] for key in h.VIEWS}
        tapes = {}
        for rec in report['histories']:
            key, d = rec['version'], rec['design']
            z = history(day, report, rec, failures)
            if key == 'original':
                tapes[d] = (z['state'][:, 0], z['sign'])
            elif key == 'revised':
                np.testing.assert_array_equal(tapes[d][0], z['state'][:, 0])
                np.testing.assert_array_equal(tapes[d][1], z['sign'])
            else:
                np.testing.assert_array_equal(tapes['first'][0], z['state'][:, 0])
                require(not np.array_equal(z['sign'], tapes['long'][1][:16]), 'Separate innovation tape')
            tapes[key, d] = levels(z, d, ref, label)
        results = {}
        for item in report['results']:
            name = item['version']
            tabs = [tapes[name, d] for d in (('independent',) if name == 'independent' else ('first', 'long'))]
            idx = [r for keys, _, _ in tabs for r in keys]
            data = {k: np.vstack([t[k] for _, t, _ in tabs]) for k in tabs[0][1]}
            bad = np.concatenate([flags for _, _, flags in tabs])
            mask, sd = check_routes(item, idx, data, bad, raw['routes.csv'], v['floors'])
            tested = market(item, idx, data, bad, grid, raw['market.csv'], proofs)
            for (view, _), (_, x) in tested.items():
                minima[view] = np.minimum(minima[view], x.min(0))
                maxima[view] = np.maximum(maxima[view], x.max(0))
            results[name] = dict(keys=idx, opposite=mask, sd=sd, market=tested, flag=bad)
        paired(report, results['original'], results['revised'], raw['paired.csv'])
    require(not failures and not proofs and all(next(z, None) is None for z in raw.values()), 'Complete tables')
    print('Verified 10 histories, 1696 route windows, 30528 market rows and 12672 paired changes.')
    print('Partial correlation: largest historical ceiling, smallest model value',
          max(r['high'][2] for r in targets.values()), min(r[2] for r in minima.values()))
    print('Minimum historical SD lower endpoint / maximum model SD by matching view, then minimum per column',
          np.min([np.array(targets[k]['low'][7:])/maxima[k][4:] for k in h.VIEWS], axis=0))


class TailMarket(unittest.TestCase):
    def test_plan(self):
        design()

    def test_public(self):
        public()

    def test_convex_vs_scalar(self):
        gr = np.ones((5, 1, 8))
        gr[:, 0, :4] = np.vstack([np.eye(4), np.zeros(4)])
        x = np.ones((3, 8))
        x[0, :4] = .2
        x[1, :4] = .6
        x[2, :4] = .1
        x[2, 4:] = 2.
        bad = np.array([True, False, False])
        r, tests, proof = s.support(gr, x, bad)
        self.assertEqual([r[k] for k in ('joint', 'hull', 'hull_bad', 'volume', 'eight', 'common')],
                         [3, 2, 1, 2, 2, 3])
        independent, *_ = checks(gr, x, bad, {a['index']: a for a in proof})
        np.testing.assert_array_equal(independent, tests)

    def test_directions(self):
        growth = np.random.default_rng(315).normal(size=(13, 21, 3))
        growth[0, 1, 1] = 0.
        result = s.sync.stats(*growth.transpose(2, 0, 1))
        for k, value in stats(growth).items():
            near(value, result[k])

    def test_calendar(self):
        self.assertEqual([len(STARTS[k])*DESIGN[k][0] for k in DESIGN], [64, 288, 144])
        self.assertEqual(STARTS['independent'][-1]+21, 217)
        mask = np.arange(240)
        within = np.logical_or.reduce([(mask >= j) & (mask <= j+21) for j in STARTS['long']])
        self.assertTrue(within[217] and not within[218] and not within[19])


if __name__ == '__main__':
    if sys.argv[1:2] == ['--local']:
        parser = argparse.ArgumentParser()
        parser.add_argument('day', type=Path)
        parser.add_argument('out', type=Path)
        args = parser.parse_args(sys.argv[2:])
        local(args.day, args.out)
    else:
        unittest.main()
