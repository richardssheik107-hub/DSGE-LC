"""#315. Matched market and dispatch implications of a numerical projection change."""
import argparse
from itertools import product
import json
from pathlib import Path

import numpy as np

from . import sc_relative_floor as rel, sc_synchrony as sync, sc_tail_read as tail
from .record import (ROOT, VERIFY, check_hashes, digest, fingerprints, finish,
                     private_directory, read, require, rows, write_json)


u, sm = rel.u, rel.sm
DOC = ROOT/'references/lc_evidence_sc_tail_market_20261225.json'
PLAN = read(DOC)
OUT = VERIFY/DOC.name
# Deliberately no dependency on a later common-state regression report.
FILES = list(dict.fromkeys([*tail.FILES, *sync.FILES, sync.OUT, *rel.FILES, sm.OUT, u.OUT,
                            rel.OUT, DOC, Path(__file__).resolve()]))
VARIANTS = list(product(PLAN['views'], PLAN['stock']))
IDX = PLAN['indices']
COLS = PLAN['columns']
CHECKS = [*COLS, 'joint', 'hull', 'volume', 'eight', 'common']
ROUTES = ['primary', 'sc', 'relative']
LABELS = PLAN['labels']
VERSIONS = PLAN['versions']


def near(a, b):
    np.testing.assert_allclose(a, b, atol=2.e-12, rtol=0., equal_nan=False)


def parents():
    require(LABELS == tail.PLAN['labels'] and PLAN['designs'] == tail.t.DESIGNS and
            PLAN['starts'] == dict(sm.t.mc.PLAN['starts'], independent=sm.t.mc.PLAN['starts']['long'])
            and PLAN['levels'] == 22 and COLS == [sm.COLS[k] for k in IDX]
            and PLAN['distance'] == sm.t.mo.EPS and PLAN['stock'] == sm.PLAN['stock'], 'Design')
    p = sm.validate(read(sm.OUT))
    a, b = u.validate(read(u.OUT)), rel.validate(read(rel.OUT))
    require(list(p['targets']) == PLAN['views'] and b['upstream'] == digest(u.OUT, True), 'Market and load')
    floors = {k: {'wide_free': a['floors'][k]['wide_free']} for k in ROUTES[:2]}
    floors['relative'] = {k: b['floors'][k] for k in ('wide_linked', 'wide_independent')}
    return dict(floors=floors, original=tail.sol.validate(read(tail.sol.OUT)),
                market=p, synchrony=sync.validate(read(sync.OUT)), util=a['cases'], relative=b['cases'])


def ancestors(day, label, refs):
    supply, source = day/'重解A', day/'财富扩围A'
    m, _, c = tail.verify(supply, source, label)
    old, = [r for r in refs['original']['cases'] if r['case'] == label]
    require(c['prior'] == old['training'] and c['previous'] == old['correction'] != c['correction']
            and c['policy'] == old['orders'][-1] and c['sample'] != c['prior']
            and c['metrics']['width'] == 442, 'Same policy, revised projection')
    meta, file = sm.verify(day/'市场窗口A', 'supply', label)
    for ref in ('market', 'util', 'relative'):
        cases = refs[ref]['results'] if ref == 'market' else refs[ref]
        require({r['source'] for r in cases if r['group'] == 'supply' and r['label'] == label}
                == {meta['sha']}, 'Same baseline windows')
    info = {k: c[k] for k in ('policy', 'previous', 'correction', 'prior', 'sample')}
    return m, dict(label=label, **info, baseline=meta['sha']), meta, file


def history(day, label, d, version, m, info, meta, refs):
    old = version == 'original'
    h, z, failures = (tail.rule.unpack(day/'重解A', label, d) if old
                      else tail.pair.unpack(day/'财富扩围A', label, d))
    n, T, seed = PLAN['designs'][d]
    require(h['policy'] == info['policy'] and h['correction'] == info['previous' if old else 'correction']
            and h['training'] == info['prior' if old else 'sample'] and h['points'] == n*T, 'Frozen rule')
    if old:
        ref, = [r for r in refs['original']['paths'] if r['label'] == label and r['design'] == d]
        require(all(ref[k] == v for k, v in h.items()) and
                all(h[k] == v for k, v in meta['inputs'][d].items()), 'Old history')
    start = np.tile(m.base, (n, 1))
    start[:, :4] += m.eps[z['sign'][:, 0]]*m.p.shock_scales
    np.testing.assert_array_equal(start, z['state'][:, 0])
    starts = PLAN['starts'][d]
    used = np.zeros(T, dtype=bool)
    for j in starts:
        used[j:j+22] = True
    lost = int((~z['passed'][:, used]).sum())
    h.update(version=version, seed=seed, in_window=lost, outside=h['failures']-lost,
             balance=tail.sol.sr.inputs(m, z))
    failed = [dict(version=version, **r, in_window=bool(used[r['t']])) for r in failures]
    require(sum(r['in_window'] for r in failed) == lost, 'Failure placement')
    return h, z, failed


def block(z, m, d):
    """Use the exact #299 transformation. Only the count of paths changes on the third tape."""
    values, flags, gap = sm.t.model_windows(z, m, 'long' if d == 'independent' else d)
    n = PLAN['designs'][d][0]
    starts = PLAN['starts'][d]
    def changes(x):
        return np.diff(np.log(np.concatenate([x[:, j:j+22] for j in starts])), axis=1)
    sc, rest, primary = [changes(x) for x in (z['q_sc'], z['q_mica']+z['q_salt'], z['q'])]
    data = {(k, w): values[(*k.split('_'), w)] for k, w in VARIANTS}
    use = [data[k+'_load', .5][:, 8] for k in ROUTES[:2]]
    for key, sd in zip(ROUTES[:2], use, strict=True):
        for w in (0, 1):
            np.testing.assert_array_equal(sd, data[key+'_load', w][:, 8])
    route = np.column_stack([*use, (sc-rest).std(axis=1, ddof=1)])
    require(sc.shape == (n*len(starts), 21) and gap < 1.e-12, 'Dispatch windows')
    return dict(keys=[(d, j, i) for j in starts for i in range(n)], data=data, flags=flags, sd=route,
                growth=np.stack([sc, rest, primary], axis=-1))


def combine(parts):
    return dict(keys=[k for p in parts for k in p['keys']],
                data={key: np.vstack([p['data'][key] for p in parts]) for key in VARIANTS},
                **{k: np.concatenate([p[k] for p in parts]) for k in ('flags', 'sd', 'growth')})


def support(grid, x, bad):
    """Check the #299 four-correlation hull and four dispersions on arbitrary-sized blocks."""
    lo, hi = grid.min((0, 1)), grid.max((0, 1))
    ok = (lo <= x) & (x <= hi)
    joint = ok[:, :4].all(1)
    volume = ok[:, 4:].all(1)
    require(x.shape == (len(bad), 8) and x[:, 4:].min() > 0. and np.isfinite(x).all(), 'Model panel')
    scales = lo[4:]/x[:, 4:]
    ratio = scales.max(1)/(hi[4:]/x[:, 4:]).min(1)
    common = ratio <= 1.
    hull = np.zeros(len(bad), dtype=bool)
    proof = []
    for i in np.flatnonzero(joint):
        a = sm.t.mo.support(grid[:, :, :4], x[i, :4])
        hull[i] = a['distance'] <= PLAN['distance']
        proof.append(dict(index=int(i), failed=bool(bad[i]), **a))
    tests = np.column_stack((ok, joint, hull, volume, joint & volume, common))
    result = dict(n=len(x), bad=int(bad.sum()), single=ok.sum(0).tolist(), med=np.median(x, axis=0).tolist(),
                  joint=int(joint.sum()), joint_bad=int((joint & bad).sum()),
                  hull=int(hull.sum()), hull_bad=int((hull & bad).sum()),
                  clock=sum(int(a['clocks'] > 0) for a in proof), volume=int(volume.sum()),
                  eight=int((joint & volume).sum()), common=int(common.sum()),
                  best_ratio=float(ratio.min()), min_multiplier=scales.min(0).tolist())
    return result, tests, proof


def compare_record(r, old):
    for k in ('n', 'bad', 'joint', 'joint_bad', 'hull', 'hull_bad', 'clock', 'volume', 'eight', 'common'):
        require(r[k] == old[k], 'Match #299 '+k)
    for k in ('single', 'med'):
        near(r[k], np.asarray(old[k])[IDX])
    for k in ('best_ratio', 'min_multiplier'):
        near(r[k], old[k])


def variants(label, version, panel, grid, baseline, tables):
    cases, checks = [], {}
    for view, weight in VARIANTS:
        key = (view, weight)
        tag = dict(label=label, version=version, view=view, weight=weight)
        x = panel['data'][key][:, IDX]
        result, tests, proof = support(grid[view], x, panel['flags'])
        if version == 'original':
            compare_record(result, baseline[label, view, weight])
        cases.append(dict(**tag, **result))
        checks[key] = tests
        for a in proof:
            tables['support.csv'].append(dict(**tag, **a))
        for i, (d, start, path) in enumerate(panel['keys']):
            tables['market.csv'].append(dict(**tag, index=i, design=d, start=start, path=path,
                failed=bool(panel['flags'][i]), passes=''.join(map(str, tests[i].astype(int))),
                **dict(zip(COLS, x[i], strict=True))))
    panel['tests'] = checks
    return cases


def production(label, version, panel, refs, tables):
    flows, sd, bad = panel['growth'], panel['sd'], panel['flags']
    a, b, y = flows.transpose(2, 0, 1)
    mask = a*b < 0.
    scores = {key: u.evaluate(sd[:, j], bad, refs['floors'][key]) for j, key in enumerate(ROUTES)}
    stats = sync.stats(a, b, y)
    shares = mask.mean(1)
    observed = refs['synchrony']['history']
    counts = {}
    for key in ('other_monthly', 'other_daily'):
        low, high = observed[key]['bounds']['opposite']
        counts[key] = [int((shares >= low).sum()), int(((shares >= low) & (shares <= high)).sum())]
    split = {}
    for d in dict.fromkeys(k[0] for k in panel['keys']):
        ix = [i for i, r in enumerate(panel['keys']) if r[0] == d]
        split[d] = sync.stats(a[ix], b[ix], y[ix])
        if d == 'long' and version == 'original':
            prior = refs['synchrony']['cases'][label]['windows']['groups']['other']['gross']
            for k, value in prior.items():
                near(value, split[d][k])
    if version == 'original':
        for r in [*refs['util'], *refs['relative']]:
            if r['group'] == 'supply' and r['label'] == label:
                key = r.get('route', 'relative')
                for k, v in scores[key]['bounds'].items():
                    for x, old in zip(v, r['bounds'][k], strict=True):
                        require(x[:3] == old[:3], 'Old floor exclusions')
                        near(x[3]*scores[key]['maximum'], old[3]*r['maximum'])
                for k in ('minimum', 'median', 'maximum'):
                    near(scores[key][k], r[k])
    for i, (d, start, path) in enumerate(panel['keys']):
        tables['routes.csv'].append(dict(label=label, version=version, design=d, start=start, path=path,
            failed=bool(bad[i]), opposite=''.join(map(str, mask[i].astype(int))),
            **dict(zip(ROUTES, sd[i], strict=True))))
    return dict(n=len(bad), bad=int(bad.sum()), sd=scores, gross=stats, by_design=split,
                opposite=int(mask.sum()), changes=int(mask.size), maximum_opposite=float(shares.max()), hits=counts)


def gains(old, new):
    return dict(gained=(~old & new).sum(0).tolist(), lost=(old & ~new).sum(0).tolist())


def paired(label, before, after, tables):
    require(before['keys'] == after['keys'] and len(after['keys']) == 352, 'Paired clocks')
    by = {}
    for d in ('combined', 'first', 'long'):
        idx = [j for j, row in enumerate(before['keys']) if d == 'combined' or row[0] == d]
        rows_ = []
        for key in VARIANTS:
            old, new = (p['tests'][key][idx] for p in (before, after))
            delta = after['data'][key][idx][:, IDX]-before['data'][key][idx][:, IDX]
            rows_.append(dict(view=key[0], weight=key[1], **gains(old, new),
                              max_abs=abs(delta).max(0).tolist(), med=np.median(delta, axis=0).tolist()))
            if d == 'combined':
                for j, (design, start, path) in enumerate(before['keys']):
                    tables['paired.csv'].append(dict(label=label, view=key[0], weight=key[1], design=design,
                        start=start, path=path, **dict(zip(COLS, delta[j], strict=True))))
        gap = after['sd'][idx]-before['sd'][idx]
        a, b = [(p['growth'][idx, :, 0]*p['growth'][idx, :, 1] < 0.) for p in (before, after)]
        old, new = [p['flags'][idx] for p in (before, after)]
        by[d] = dict(n=len(old), comparisons=rows_, sd_max_abs=abs(gap).max(0).tolist(),
                     sd_median=np.median(gap, axis=0).tolist(),
                     opposite_added=int((b & ~a).sum()), opposite_removed=int((a & ~b).sum()),
                     flag_added=int((~old & new).sum()), flag_removed=int((old & ~new).sum()))
    return dict(label=label, **by)


def benchmark(day, refs):
    archive = day/'市场复核A'
    data = rows(archive/'comparisons.csv', refs['market']['local_sha256']['comparisons.csv'])
    return {(r['label'], r['view'], float(r['weight'])):
            {k: json.loads(v) for k, v in r.items() if k not in ('group', 'label', 'view', 'weight')}
            for r in data if r['group'] == 'supply' and r['label'] in LABELS}


def reference(file, before):
    with np.load(file, allow_pickle=False) as z:
        grid = {v: z[v][:, :, IDX] for v in PLAN['views']}
        require(all(g.shape == (28, 23, 8) for g in grid.values()), '644 observation vectors')
        np.testing.assert_array_equal(z['flags'], before['flags'])
        for v, w in VARIANTS:
            near(z[v+'_'+str(w)], before['data'][v, w])
    return grid


def compute(day, label, refs, baseline, tables):
    m, info, meta, file = ancestors(day, label, refs)
    parts = {k: [] for k in VERSIONS}
    records = []
    for d in PLAN['designs']:
        for version in (VERSIONS[:2] if d != 'independent' else ['independent']):
            h, z, failures = history(day, label, d, version, m, info, meta, refs)
            records.append(h)
            tables['failures.csv'].extend(failures)
            if version == 'original':
                tape, start = z['sign'].copy(), z['state'][:, 0].copy()
            elif version == 'revised':
                np.testing.assert_array_equal(z['sign'], tape)
                np.testing.assert_array_equal(z['state'][:, 0], start)
            parts[version].append(block(z, m, d))
            print(label, d, version, h['failures'], 'failures', flush=True)
    panels = {k: combine(parts[k]) for k in VERSIONS}
    grid = reference(file, panels['original'])
    outcomes = []
    for version, panel in panels.items():
        reports = variants(label, version, panel, grid, baseline, tables)
        mix = production(label, version, panel, refs, tables)
        outcomes.append(dict(version=version, cases=reports, production=mix))
    delta = paired(label, panels['original'], panels['revised'], tables)
    return dict(**info, histories=records, results=outcomes, paired=delta)


def validate(v):
    check_hashes(v, FILES)
    refs = parents()
    require(v['plan'] == PLAN and v['checks'] == CHECKS and v['floors'] == refs['floors']
            and [r['label'] for r in v['reports']] == LABELS, 'Protocol')
    for row in v['reports']:
        label = row['label']
        prior, = [r for r in refs['original']['cases'] if r['case'] == label]
        require(row['policy'] == prior['orders'][-1] and row['previous'] == prior['correction']
                and row['prior'] == prior['training'] and row['correction'] != row['previous']
                and row['sample'] != row['prior'] and
                {r['source'] for r in refs['relative'] if r['group'] == 'supply' and r['label'] == label}
                == {row['baseline']}, 'Certified policy ancestry')
        keys = list(product(('first', 'long'), VERSIONS[:2]))+[('independent', 'independent')]
        require([(h['design'], h['version']) for h in row['histories']] == keys, 'Whole tapes')
        for h in row['histories']:
            old = h['version'] == 'original'
            n, T, seed = PLAN['designs'][h['design']]
            require(h['policy'] == row['policy'] and h['training'] == row['prior' if old else 'sample']
                    and h['correction'] == row['previous' if old else 'correction']
                    and h['seed'] == seed and h['points'] == n*T and len(bytes.fromhex(h['archive'])) == 32
                    and 0 <= h['in_window'] <= h['failures'] == h['outside']+h['in_window']
                    and 0 <= h['balance'] < 1.e-12 and h['label'] == label, 'Whole-tape accounting')
            if old:
                rr, = [b for b in refs['original']['paths'] if b['label'] == label and b['design'] == h['design']]
                require(h['archive'] == rr['archive'] and h['failures'] == rr['failures'], 'Original failure count')
        for name, n, out in zip(VERSIONS, PLAN['windows'], row['results'], strict=True):
            z = out['production']
            require(name == out['version'] and z['n'] == n and z['changes'] == 21*n
                    and 0 <= z['opposite'] <= z['changes']
                    and z['bad'] <= sum(h['in_window'] for h in row['histories'] if h['version'] == name),
                    'Output pairing')
            near(z['gross']['opposite'], z['opposite']/z['changes'])
            for route, result in z['sd'].items():
                require(result['n'] == n and 0 < result['minimum'] <= result['median'] <= result['maximum']
                        and result['bad'] == z['bad'] and list(result['bounds']) == list(v['floors'][route]),
                        'Load dispersion')
                for k, pair in result['bounds'].items():
                    for span, a in zip(('full', 'relaxed'), pair, strict=True):
                        floor = v['floors'][route][k][span][0]
                        require(0 <= a[1] <= min(a[0], result['bad']) and 0 <= a[2] <= n-a[0]
                                and floor/result['maximum'] == a[3] and (a[0] == n) == (floor > result['maximum']),
                                'Certified exclusions')
            for (view, weight), a in zip(VARIANTS, out['cases'], strict=True):
                require((a['label'], a['version'], a['view'], a['weight']) == (label, name, view, weight)
                        and a['n'] == n and a['bad'] == z['bad']
                        and len(a['single']) == len(a['med']) == 8 and max(a['single']) <= n
                        and 0 <= a['hull_bad'] <= a['hull'] <= a['joint'] <= min(a['single'][:4])
                        and a['hull_bad'] <= a['joint_bad'] <= a['bad']
                        and 0 <= a['eight'] <= min(a['joint'], a['volume']) and a['volume'] <= min(a['single'][4:])
                        and a['volume'] <= a['common'] <= n and 0 < a['best_ratio']
                        and (a['best_ratio'] <= 1.) == (a['common'] > 0), 'Market counts')
                if name == 'original' and weight == .5:
                    ref, = [r for r in refs['market']['results'] if
                            (r['group'], r['label'], r['view']) == ('supply', label, view)]
                    compare_record(a, ref)
        both, first, long = (row['paired'][key] for key in ('combined', 'first', 'long'))
        require([z['n'] for z in (both, first, long)] == [352, 64, 288], 'No independent pairing')
        for k in ('flag_added', 'flag_removed', 'opposite_added', 'opposite_removed'):
            require(both[k] == first[k]+long[k], 'Paired switches')
        old, new = row['results'][:2]
        require(both['opposite_added']-both['opposite_removed'] ==
                new['production']['opposite']-old['production']['opposite'], 'Opposite change')
        for r, f, t, before, after in zip(both['comparisons'], first['comparisons'], long['comparisons'],
                                           old['cases'], new['cases'], strict=True):
            near(r['max_abs'], np.maximum(f['max_abs'], t['max_abs']))
            for key in ('gained', 'lost'):
                np.testing.assert_array_equal(r[key], np.add(f[key], t[key]))
            def counts(q):
                return q['single']+[q[name] for name in CHECKS[8:]]
            np.testing.assert_array_equal(np.subtract(r['gained'], r['lost']), np.subtract(counts(after), counts(before)))
    return v


def run(day, out):
    private_directory(out)
    refs = parents()
    baseline = benchmark(day, refs)
    tables = {k+'.csv': [] for k in ('market', 'paired', 'routes', 'support', 'failures')}
    reports = [compute(day, l, refs, baseline, tables) for l in LABELS]
    require(len(tables['market.csv']) == 30528 and len(tables['paired.csv']) == 12672
            and len(tables['routes.csv']) == 1696, 'All views and windows')
    info = dict(plan=PLAN, sha256_lf=fingerprints(FILES), checks=CHECKS, floors=refs['floors'], reports=reports)
    return finish(out, validate(info), {k: rows_ for k, rows_ in tables.items() if rows_})


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--day', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--publish', action='store_true')
    args = parser.parse_args()
    report = run(args.day, args.out)
    if args.publish:
        write_json(OUT, report)
    for row in report['reports']:
        for result in row['results']:
            print(row['label'], result['version'], result['production']['gross']['opposite'],
                  sum(r['joint'] for r in result['cases']), sum(r['hull'] for r in result['cases']))
