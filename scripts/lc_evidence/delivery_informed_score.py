"""#546. Forecast checks for the plan-conditioned #544 opening decisions."""
from pathlib import Path

import numpy as np

from . import delivery_history_directions as release, delivery_history_market as market
from .record import ROOT, fingerprints, read, require


REG = ROOT/'references/lc_evidence_delivery_informed_score_20261226.json'
FILES = list(dict.fromkeys([*market.FILES, *release.FILES, REG, Path(__file__).resolve()]))
seq = market.seq
BASES = market.BASES
FAMILIES = (*BASES, 544)
SCOPES = market.SCOPES
PAIRS = tuple(range(8))
DEPTH = 4


def benchmarks(base):
    where = Path(base).resolve()
    require(not where.is_relative_to(ROOT), 'Private receipt location')
    return market.signed({f: (where/f'\u8054\u5408510\u7ec4{f}a', where/f'\u8054\u5408514\u7ec4{f}a') for f in BASES})


def check_root(t, month, item, panel, number, state):
    require(item['first'] == market.month_offset(month, 1), 'Use the first decision after the measured opening')
    reference = seq.cv.a.root(t, float(item['amount']), 2*number+1, 1.)
    seq.cv.rr.close(np.delete(state, 17), np.delete(reference, 17), 1.e-11)
    plan = float(state[17])
    require(np.isfinite(plan) and plan > 0., 'Positive inherited plan')
    if item['first'] in panel:
        g = float(panel[item['first']]['g'])
        require(np.isfinite(g) and abs(np.log(plan/t.m.c0.q)-g) <= 1.e-10,
                'Inherited plan has the previously announced growth, at anchor output')
    return plan


def levels(t, x, v, first, last):
    require(len(x) == len(v) == DEPTH+1 and all(
        a.shape == (8**j, 27) and b.shape == (8**j, 32) and np.isrealobj(a) and np.isrealobj(b)
        and np.isfinite(a).all() and np.isfinite(b).all()
        for j, (a, b) in enumerate(zip(x, v, strict=True))), 'One complete four-step twin representative')
    require(0 <= first < last < DEPTH, 'Only nonterminal decisions')
    out = {}
    for j in range(first, last+1):
        z = t.allocation(x[j], v[j])
        y = np.column_stack([z[k] for k in market.LEDGER])
        require(y.shape == (8**j, 4) and np.isfinite(y).all() and (y > 0.).all(),
                'Positive finite market quantities')
        seq.cv.rr.close(y[:,2], z['inv']+z['client']+z['earmarked'])
        if j > first:
            previous = np.repeat(out[j-1][:,2], 8)
            seq.cv.rr.close(y[:,2], previous*t.m.p.inventory_survival+y[:,1]-z['physical_delivery'], market.TOL)
        if j < last:
            seq.cv.rr.close(t.move(x[j], z).reshape(-1, t.ns), x[j+1], 1.e-11)
        out[j] = y
    return out


def scan(t, loader, info, panel, blocks):
    targets = market.calendar(info)
    require(len(targets) == 21, 'Exactly the registered main-sample opening months')
    by_start = {d: [] for d in seq.DAYS}
    for h, windows in blocks.items():
        for w in windows:
            by_start[w[0]].append((h, w))
    series, failed, openings = {}, {}, {}
    paths = {str(h): {q: {} for q in SCOPES} for h in blocks}
    for month, selected in targets.items():
        layers = {d: j-1 for d, j in selected.items()}
        maximum = {d: max(h for h, _ in by_start[d]) for d in layers}
        first = min(layers.values())-1
        last = max(layers[d]+maximum[d]-1 for d in layers)
        samples = {d: [] for d in layers}
        missing = []
        plans = []
        for k in PAIRS:
            tree = loader(month, k)
            if tree is None:
                missing.append(k)
                continue
            x, v = tree
            y = levels(t, x, v, first, last)
            plans.append(check_root(t, month, info[month], panel, k, x[0][0]))
            del tree, x, v
            for d, j in layers.items():
                samples[d].append(market.transitions(y, j, maximum[d]))
        if plans:
            seq.cv.rr.close(plans, np.full(len(plans), plans[0]), 1.e-11)
        openings[month] = dict(targets=list(layers), missing_pairs=missing, accepted_pairs=len(plans))
        if missing:
            failed.update({d: dict(month=month, missing_pairs=missing, reason='missing_verified_root_pairs')
                           for d in layers})
            continue
        for d, j in layers.items():
            values = [np.concatenate(z, axis=0) for z in zip(*samples[d], strict=True)]
            require(len(values[0]) == 8**(j+1), 'Complete equal-probability twin representatives')
            series[d] = market.measure(values[0], month, j)
            series[d]['remaining'] = DEPTH-j
            for h, w in by_start[d]:
                for q in SCOPES:
                    paths[str(h)][q][d] = seq.evaluate(values[:h], market.observed(panel, w, q))
    require(set(series).isdisjoint(failed) and set(series) | set(failed) == set(seq.DAYS),
            'Every main target has a result or a declared failure')
    return (series, failed, paths), openings


def describe(raw, starts, dates, common, panel):
    series, failed, paths = raw
    chains = {}
    for h, windows in starts.items():
        i = str(h)
        own = [w[0] for w in windows if w[0] in series]
        paired = [w[0] for w in windows if w[0] in common]
        chains[i] = dict(eligible=len(windows), available=own, common=paired,
                         missing=[w for w in windows if w[0] not in series],
                         scopes={q: dict(available=market.chain_summary(paths[i][q], own),
                                         common=market.chain_summary(paths[i][q], paired)) for q in SCOPES})
    return dict(coverage=dict(expected=len(seq.DAYS), n=len(dates), missing=failed),
                series=series, paths=paths, chains=chains,
                monthly=dict(available=market.monthly(series, dates, panel),
                             common=market.monthly(series, common, panel)))


def contrast(before, after, dates, panel):
    result = dict(n=len(dates), dates=dates, scopes={})
    if dates:
        a, b = [np.array([series[d]['mean'] for d in dates]) for series in (before, after)]
        result['scopes'] = {q: seq.news.contrast(market.observed(panel, dates, q), a, b, dates) for q in SCOPES}
    return result


def score(t, loader, info, panel, base):
    """One original positioning rule and edition. Return a private JSON-ready report."""
    require(read(REG)['id'] == 546 and (t.ix, t.mode) in set(seq.r.keys())
            and (t.ns, t.nu) == (27, 32) and np.array_equal(t.prob, np.full(8, 1/8))
            and np.array_equal(t.m.prob, np.full(16, 1/16)), 'Original signed tree and kernel')
    before = fingerprints(FILES)
    signed = benchmarks(base)
    readout = market.observation_data(panel)
    blocks = seq.cohorts()
    key = f'i{t.ix}_{t.mode}'
    raw = {f: market.legacy(f, key, signed[f], blocks) for f in BASES}
    raw[544], openings = scan(t, loader, info, panel, blocks)
    dates = {f: [d for d in seq.DAYS if d in raw[f][0]] for f in FAMILIES}
    common = [d for d in seq.DAYS if all(d in dates[f] for f in FAMILIES)]
    models = {str(f): describe(raw[f], blocks, dates[f], common, readout) for f in FAMILIES}
    paired = {}
    for f in BASES:
        within_pair = [d for d in dates[f] if d in dates[544]]
        paired[str(f)] = {label: contrast(raw[f][0], raw[544][0], keep, readout)
                          for label, keep in (('common', common), ('within_pair', within_pair))}
    require(fingerprints(FILES) == before, 'Stable scored design and input definitions')
    return dict(id=546, family=544, policy=key, fields=list(market.FIELDS), market=readout,
                openings=openings, models=models, contrasts_to_544=paired, sha256_lf=before,
                comparators={str(f): {str(z['id']):z['sha256_lf'] for z in signed[f]} for f in BASES})


def path_release(models, h, starts):
    n = len(starts)
    chains = {f: row['chains'][str(h)] for f, row in models.items()}
    require(all(z['common'] == starts for z in chains.values()), 'Exactly comparable sequence starts')
    if n < release.MIN_OBSERVATIONS:
        return None
    out = {}
    for f, chain in chains.items():
        out[f] = {}
        for q in SCOPES:
            scope = chain['scopes'][q]['common']
            require(all(release.count(scope[k]['n'], n) == n for k in release.GROUPS),
                    'Same path denominator for every direction')
            out[f][q] = {k: dict(same_path=release.count(scope[k]['any_path'], n),
                                 lost_chaining=release.count(scope[k]['lost_chaining'], n))
                         for k in release.GROUPS}
    return dict(common_starts=n, families=out)


def summary(result):
    """Publish fixed common-window counts and signs after the caller's A/B comparison."""
    require((result['id'], result['family']) == (546, 544)
            and set(result['models']) == set(map(str, FAMILIES)), 'One checked #546 result')
    models = result['models']
    rows = {f: r['monthly']['common'] for f, r in models.items()}
    dates = rows['544']['dates']
    common = set(dates)
    n = len(dates)
    require(dates == [d for d in seq.DAYS if d in common]
            and all(r['dates'] == dates and release.count(r['n'], n) == n for r in rows.values()),
            'Whole-window common cohort only')
    out = dict(targets=len(seq.DAYS), common_months=None, families=None,
               direct=None, contrasts_to_544=None, chains={str(h): None for h in (1, 2, 3)})
    if n < release.MIN_OBSERVATIONS:
        return out
    actual = {}
    for q in SCOPES:
        original = rows['544']['market'][q]
        hits = release.hits(original['direct']['direction_hits'], n)
        cov = original['covariance']
        require(all(release.hits(r['market'][q]['direct']['direction_hits'], n) == hits
                    and r['market'][q]['covariance'] == cov for r in rows.values()),
                'Direct baseline and observed covariance agree over the common targets')
        actual[q] = dict(direction_hits=hits,
                         observed_price_output_covariance=release.sign(cov, seq.market.EPS))
    out.update(common_months=n, families={f: release.monthly(row, dates) for f, row in rows.items()},
               direct=actual, contrasts_to_544={})
    for f in map(str, BASES):
        z = result['contrasts_to_544'][f]['common']
        require(z['dates'] == dates and release.count(z['n'], n) == n, 'Error gains use exactly the common targets')
        out['contrasts_to_544'][f] = {q: release.gains(z['scopes'][q], dates) for q in SCOPES}
    for h, windows in seq.cohorts().items():
        out['chains'][str(h)] = path_release(models, h, [w[0] for w in windows if w[0] in common])
    return out
