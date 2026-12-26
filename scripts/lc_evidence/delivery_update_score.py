"""#552. Same-target market comparisons for the announced-plan #550 forest."""
from pathlib import Path

import numpy as np

from . import (delivery_history_directions as release, delivery_history_market as market,
               delivery_informed_report as report, delivery_informed_score as informed)
from .record import ROOT, check_hashes, digest, fingerprints, read, require


REG = ROOT/'references/lc_evidence_delivery_update_score_20261226.json'
FILES = list(dict.fromkeys([*report.FILES, REG, Path(__file__).resolve()]))
seq = market.seq
SCOPES = market.SCOPES
ARMS = ('544', 'plan_only', '550', 'direct')
CONTRASTS = (('544', 'plan_only'), ('plan_only', '550'), ('544', '550'))
COMPONENTS = ('old_plan', 'announced_plan', 'old_execution', 'new_execution',
              'plan_information', 'execution_change', 'total_output_change')


def signed(base, t, panel):
    base = Path(base).resolve()
    require(not base.is_relative_to(ROOT), 'Private signed #547 comparator')
    key = f'i{t.ix}_{t.mode}'
    location = base/'\u6392\u4ea7\u6bd4\u8f83547'/key
    paths = [location/edition/'audit.json' for edition in 'AB']
    stamps = [digest(path) for path in paths]
    a, b = map(read, paths)
    check_hashes(a, report.FILES)
    require(a == b and stamps == [digest(path) for path in paths], 'Stable identical #547 A/B reports')
    original = a['scored']
    check_hashes(original, informed.FILES)
    require((original['id'], original['family'], original['policy']) == (546, 544, key)
            and original['market'] == panel, 'Same #544 policy and market editions')
    legacy = original['models']['544']
    available, missing = set(legacy['series']), set(legacy['coverage']['missing'])
    require(available.isdisjoint(missing) and available | missing == set(seq.DAYS)
            and legacy['coverage']['n'] == len(available), 'Complete comparator coverage ledger')
    return legacy, stamps


def updated_levels(t, x, X, V, j, g, earlier):
    n = 8**j
    require(len(X) == len(V) == informed.DEPTH+1-j and all(
        a.shape == (n*8**k, 27) and b.shape == (n*8**k, 32)
        and np.isrealobj(a) and np.isrealobj(b) and np.isfinite(a).all() and np.isfinite(b).all()
        for k, (a, b) in enumerate(zip(X, V, strict=True))), 'Complete target-rooted forest')
    seq.cv.rr.close(np.delete(X[0], 17, axis=1), np.delete(x[j], 17, axis=1), 1.e-11)
    inherited = np.repeat(earlier[:, 1], 8)
    seq.cv.rr.close(X[0][:, 4], inherited, 1.e-11)
    seq.cv.rr.close(X[0][:, 17], np.exp(g)*inherited, market.TOL)
    require((X[0][:, 17] > 0.).all(), 'Positive target-announced plan')
    z = t.allocation(X[0], V[0])
    y = np.column_stack([z[k] for k in market.LEDGER])
    require(y.shape == (n, 4) and np.isfinite(y).all() and (y > 0.).all(),
            'Positive target decisions in the same branch order')
    seq.cv.rr.close(y[:, 2], z['inv']+z['client']+z['earmarked'])
    seq.cv.rr.close(y[:, 2], np.repeat(earlier[:, 2], 8)*t.m.p.inventory_survival+y[:, 1]
                    -z['physical_delivery'], market.TOL)
    seq.cv.rr.close(t.move(X[0], z).reshape(-1, t.ns), X[1], 1.e-11)
    return y


def pair(t, trees, j, g):
    x, v, X, V = trees
    previous = informed.levels(t, x, v, j-1, j)
    announced = updated_levels(t, x, X, V, j, g, previous[j-1])
    old = market.transitions(previous, j, 1)[0]
    new = market.transitions({j-1: previous[j-1], j: announced}, j, 1)[0]
    inherited = np.repeat(previous[j-1][:, 1], 8)
    old_inherited = x[j][:, 17]
    new_inherited = X[0][:, 17]
    require((old_inherited > 0.).all(), 'Original target-opening plan')
    plan = np.log(old_inherited/inherited)
    announced_plan = np.log(new_inherited/inherited)
    actual_g = np.full(len(plan), g)
    seq.cv.rr.close(announced_plan, actual_g, 1.e-11)
    old_execution = np.log(previous[j][:, 1]/old_inherited)
    new_execution = np.log(announced[:, 1]/new_inherited)
    seq.cv.rr.close(old[:, 1], plan+old_execution, 1.e-11)
    seq.cv.rr.close(new[:, 1], actual_g+new_execution, 1.e-11)
    information = actual_g-plan
    execution = new_execution-old_execution
    total = new[:, 1]-old[:, 1]
    seq.cv.rr.close(total, information+execution, 1.e-11)
    only = old.copy()
    only[:, 1] = actual_g+old_execution
    seq.cv.rr.close(only[:, 1]-old[:, 1], information, 1.e-11)
    seq.cv.rr.close(new[:, 1]-only[:, 1], execution, 1.e-11)
    accounting = np.column_stack((plan, actual_g, old_execution, new_execution, information, execution, total))
    return old, only, new, accounting


def branch_check(values, actual):
    matched = seq.signs(values) == seq.signs(actual)
    err = values-actual
    return dict(n=len(values), matches={k:int(matched[:, axes].all(1).sum()) for k, axes in seq.GROUPS.items()},
                absolute_error=np.abs(err).mean(0).tolist(), squared_error=np.square(err).mean(0).tolist())


def scan(t, loader, info, original_panel, panel, baseline):
    dates = {d: (month, j-1) for month, targets in market.calendar(info).items() for d, j in targets.items()}
    arms = {k: {} for k in ARMS}
    decomposition = {}
    missing = {}
    for d in seq.DAYS:
        month, j = dates[d]
        g = panel[d]['g']
        pieces = []
        absent = []
        for k in informed.PAIRS:
            tree = loader(d, k)
            if tree is None:
                absent.append(k)
                continue
            informed.check_root(t, month, info[month], original_panel, k, tree[0][0][0])
            pieces.append(pair(t, tree, j, g))
            del tree
        if absent:
            missing[d] = dict(month=month, missing_update_pairs=absent,
                              original_missing=baseline['coverage']['missing'].get(d))
            continue
        require(d in baseline['series'], 'Fully updated decision must have certified original support')
        old, only, updated, decomp = [np.concatenate(z, axis=0) for z in zip(*pieces, strict=True)]
        n = 8**(j+1)
        require(all(z.shape == (n, 4) for z in (old, only, updated)) and decomp.shape == (n, len(COMPONENTS)),
                'Include all originally equally probable first pair and target branches')
        direct = np.repeat(market.direct(panel, [d]), n, axis=0)
        for label, values in zip(ARMS, (old, only, updated, direct), strict=True):
            stats = market.measure(values, month, j)
            stats['remaining'] = informed.DEPTH-j
            stats['by_scope'] = {q: branch_check(values, market.observed(panel, [d], q)[0]) for q in SCOPES}
            arms[label][d] = stats
        signed_case = baseline['series'][d]
        computed = arms['544'][d]
        require(all(computed[k] == signed_case[k] for k in ('month', 'child_layer', 'remaining', 'branches')),
                'The #547 dated baseline and original controls have the same clock')
        for k in ('mean', 'cov', 'directions', 'stock_down'):
            seq.cv.rr.close(computed[k], signed_case[k], 1.e-11)
        decomposition[d] = dict(zip(COMPONENTS, decomp.mean(0).tolist(), strict=True))
    return arms, decomposition, missing


def branches(series, dates):
    result = {}
    for q in SCOPES:
        months = [series[d]['by_scope'][q] for d in dates]
        hits = {k: sum(z['matches'][k] > 0 for z in months) for k in seq.GROUPS}
        full = {k: sum(z['matches'][k] == z['n'] for z in months) for k in seq.GROUPS}
        scope = dict(n=len(dates), days_any=hits, days_all=full)
        if months:
            scope.update(mean_match_mass={k:float(np.mean([z['matches'][k]/z['n'] for z in months]))
                                          for k in seq.GROUPS},
                         mean_branch_rmse=np.sqrt(np.mean([z['squared_error'] for z in months], 0)).tolist(),
                         mean_branch_mae=np.mean([z['absolute_error'] for z in months], 0).tolist())
        result[q] = scope
    return result


def score(t, loader, info, panel, base):
    """Private A/B score. The caller verifies the original and re-solved controls."""
    require(read(REG)['id'] == 552 and (t.ix, t.mode) in set(seq.r.keys()) and (t.ns, t.nu) == (27, 32)
            and np.array_equal(t.prob, np.full(8, 1/8)) and np.array_equal(t.m.prob, np.full(16, 1/16)),
            'One original tree design and probability kernel')
    proofs = fingerprints(FILES)
    readout = market.observation_data(panel)
    old, stamps = signed(base, t, readout)
    arms, decomposition, missing = scan(t, loader, info, panel, readout, old)
    dates = [d for d in seq.DAYS if d in arms['550']]
    require(set(dates).isdisjoint(missing) and set(dates) | set(missing) == set(seq.DAYS)
            and all(set(rows) == set(dates) for rows in arms.values()), 'Same complete common-window accounting')
    aggregate = {k:float(np.mean([decomposition[d][k] for d in dates])) for k in COMPONENTS} if dates else None
    contrasts = {f'{a}_to_{b}': informed.contrast(arms[a], arms[b], dates, readout) for a, b in CONTRASTS}
    require(fingerprints(FILES) == proofs, 'Stable market diagnostic sources')
    return dict(id=552, family=550, policy=f'i{t.ix}_{t.mode}', sha256_lf=proofs, baseline=stamps, market=readout,
                coverage=dict(targets=len(seq.DAYS), dates=dates, missing=missing),
                arms={k:dict(series=rows, monthly=market.monthly(rows, dates, readout),
                             branches=branches(rows, dates)) for k, rows in arms.items()},
                contrasts=contrasts, decomposition=dict(monthly=decomposition, whole_window=aggregate))


def summary(record):
    """Publish whole-window counts and signs only after matching private editions."""
    require((record['id'], record['family']) == (552, 550) and set(record['arms']) == set(ARMS),
            'One checked update result')
    dates = record['coverage']['dates']
    keep = set(dates)
    n = len(dates)
    total = len(seq.DAYS)
    require(dates == [d for d in seq.DAYS if d in keep] and record['coverage']['targets'] == total,
            'Whole common-window calendar only')
    out = dict(targets=total, common_months=None, arms=None, contrasts=None, decomposition=None)
    if n < release.MIN_OBSERVATIONS:
        return out
    models = {}
    for name in ARMS:
        z = record['arms'][name]
        month = z['monthly']
        require(month['dates'] == dates and release.count(month['n'], n) == n,
                'Same complete calendar in each arm')
        checked = release.monthly(month, dates)
        for scope in SCOPES:
            support = z['branches'][scope]
            require(release.count(support['n'], n) == n, 'Same branch-support date denominator')
            checked['scopes'][scope]['days_any_branch'] = release.hits(support['days_any'], n)
            checked['scopes'][scope]['days_all_branches'] = release.hits(support['days_all'], n)
        models[name] = checked
    gaps = {}
    for a, b in CONTRASTS:
        key = f'{a}_to_{b}'
        z = record['contrasts'][key]
        require(z['dates'] == dates and release.count(z['n'], n) == n, 'Use the same dates in every loss contrast')
        gaps[key] = {q: release.gains(z['scopes'][q], dates) for q in SCOPES}
    decomp = record['decomposition']['whole_window']
    effects = {k: release.sign(decomp[k], seq.market.EPS)
               for k in ('plan_information', 'execution_change', 'total_output_change')}
    out.update(common_months=n, arms=models, contrasts=gaps, decomposition=effects)
    return out
