"""#559. Score the market implications of a certified inherited-history shift."""
from pathlib import Path

import numpy as np

from . import (delivery_history_directions as release, delivery_history_market as market,
               delivery_informed_score as informed, delivery_memory_tangent as tangent,
               delivery_memory_verify as verify, delivery_update_score as update)
from .record import ROOT, fingerprints, read, require


REG = ROOT/'references/lc_evidence_delivery_memory_score_20261226.json'
FILES = list(dict.fromkeys([*update.FILES, *tangent.FILES, *verify.FILES, REG, Path(__file__).resolve()]))
seq = market.seq
SCOPES = market.SCOPES
ARMS = ('544', '558', 'same_information', 'later_quote')
MOMENTS = ('plan_growth', 'prior_basis')
CONTRASTS = (('544', '558'), ('same_information', '544'), ('same_information', '558'),
             ('later_quote', '544'), ('later_quote', '558'), ('same_information', 'later_quote'))


def root_shift(original, shifted, radii):
    delta = shifted-original
    demand, materials = float(delta[23]), float(delta[1])
    change = np.zeros(27)
    change[[0, 23]] = demand
    change[1] = materials
    seq.cv.rr.close(delta, change, tangent.STATE)
    z = np.array([demand, materials])
    require(np.all(abs(z) <= radii+tangent.STATE), 'Same original inventory and bounded history')
    return z


def date_values(t, x, v, j):
    y = informed.levels(t, x, v, 0, j)
    parent = t.allocation(x[j-1], v[j-1])
    check = tangent.observed(parent)
    anchor = np.asarray(t.m.positive_anchor)
    require(anchor.shape == (24,) and np.isfinite(anchor).all() and (anchor > 0.).all(),
            'Original positive-control anchors for output and conditioning moments')
    num, den = list(tangent.NUM), list(tangent.DEN)
    u = v[j-1]
    logged = np.log(anchor[num]/anchor[den])+u[:, num]-u[:, den]
    seq.cv.rr.close(check, logged, tangent.STATE)
    for k in (j-1, j):
        seq.cv.rr.close(np.log(y[k][:, 1]), np.log(anchor[0])+v[k][:, 0], tangent.STATE)
    p = np.repeat(parent['planned'], 8)
    q = np.repeat(parent['q'], 8)
    seq.cv.rr.close(x[j][:, 17], p, tangent.STATE)
    seq.cv.rr.close(x[j][:, 4], q, tangent.STATE)
    values = market.transitions(y, j, 1)[0]
    plan = np.repeat(check[:,0], 8)
    execution = np.log(y[j][:,1]/p)
    seq.cv.rr.close(values[:,1], plan+execution, tangent.STATE)
    output = dict(planned_growth=float(plan.mean()), execution=float(execution.mean()),
                  realized_growth=float(values[:,1].mean()))
    return values, check, output


def references(panel, d, n):
    row = panel[d]
    earlier = np.array([[row['prev'], row['g'], 0., 0.]])
    later = market.direct(panel, [d])
    return np.repeat(earlier, n, axis=0), np.repeat(later, n, axis=0)


def scan(t, loader, info, raw_panel, panel, signed, radii):
    dates = {d: (month, j-1) for month, targets in market.calendar(info).items() for d, j in targets.items()}
    arms = {k: {} for k in ARMS}
    fit = {}
    missing = {}
    for d in seq.DAYS:
        month, j = dates[d]
        offsets, original, shifted = [], [], []
        absent = []
        for k in informed.PAIRS:
            tree = loader(d, k)
            if tree is None:
                absent.append(k)
                continue
            x, v, X, V = tree
            informed.check_root(t, month, info[month], raw_panel, k, x[0][0])
            offsets.append(root_shift(x[0][0], X[0][0], radii))
            original.append(date_values(t, x, v, j))
            shifted.append(date_values(t, X, V, j))
            del tree, x, v, X, V
        if offsets:
            seq.cv.rr.close(offsets, np.broadcast_to(offsets[0], (len(offsets), 2)), tangent.STATE)
        if absent:
            missing[d] = dict(month=month, missing_pairs=absent,
                              original_missing=signed['coverage']['missing'].get(d))
            continue
        require(d in signed['series'], 'Only the original signed complete comparison cohort')
        old, new = [np.concatenate([z[0] for z in group], axis=0) for group in (original, shifted)]
        n = 8**(j+1)
        require(old.shape == new.shape == (n, 4), 'Original equally probable pair and branch denominators')
        for k, values in zip(ARMS, (old, new, *references(panel, d, n)), strict=True):
            row = market.measure(values, month, j)
            row['remaining'] = informed.DEPTH-j
            row['by_scope'] = {q:update.branch_check(values, market.observed(panel, [d], q)[0]) for q in SCOPES}
            arms[k][d] = row
        a, b = arms['544'][d], signed['series'][d]
        require(all(a[k] == b[k] for k in ('month', 'child_layer', 'remaining', 'branches')),
                'The #547 scored starting controls have the original observation clock')
        for k in ('mean', 'cov', 'directions', 'stock_down'):
            seq.cv.rr.close(a[k], b[k], tangent.STATE)
        targets = np.array([panel[d]['g'], panel[d]['prev']])
        fit[d] = dict(control=offsets[0].tolist(), target=targets.tolist(), models={})
        for name, group in (('544', original), ('558', shifted)):
            nodes = np.concatenate([z[1] for z in group], axis=0)
            require(nodes.shape == (8**j, 2), 'Same equal-weight pre-target parent denominator')
            values = nodes.mean(0)
            output = {key:float(np.mean([z[2][key] for z in group])) for key in group[0][2]}
            seq.cv.rr.close(output['planned_growth'], values[0], tangent.STATE)
            fit[d]['models'][name] = dict(mean_moments=values.tolist(), error=(values-targets).tolist(),
                                         output_identity=output)
    return arms, fit, missing


def conditioning(fit, dates):
    result = dict(n=len(dates), monthly=fit, whole_window=None)
    if dates:
        before, after = [np.array([fit[d]['models'][k]['error'] for d in dates]) for k in ('544', '558')]
        summary = {}
        for j, k in enumerate(MOMENTS):
            old, new = before[:, j], after[:, j]
            mae = np.array([np.mean(abs(z)) for z in (old, new)])
            rmse = np.array([np.sqrt(np.mean(z*z)) for z in (old, new)])
            summary[k] = dict(mae_544=float(mae[0]), mae_558=float(mae[1]), mae_gain=float(mae[0]-mae[1]),
                              rmse_544=float(rmse[0]), rmse_558=float(rmse[1]), rmse_gain=float(rmse[0]-rmse[1]),
                              improved=int((abs(old)-abs(new) > seq.market.EPS).sum()))
        result['whole_window'] = summary
    return result


def score(t, loader, info, panel, base):
    """Private score from caller-checked target/pair witnesses in one vintage."""
    require(read(REG)['id'] == 559 and (t.ix, t.mode) in set(seq.r.keys()) and (t.ns, t.nu) == (27, 32)
            and np.array_equal(t.prob, np.full(8, 1/8)) and np.array_equal(t.m.prob, np.full(16, 1/16)),
            'One original tree design and probability kernel')
    proofs = fingerprints(FILES)
    readout = market.observation_data(panel)
    old, stamps = update.signed(base, t, readout)
    arms, fit, missing = scan(t, loader, info, panel, readout, old, verify.bounds(t))
    dates = [d for d in seq.DAYS if d in arms['558']]
    require(set(dates).isdisjoint(missing) and set(dates) | set(missing) == set(seq.DAYS)
            and set(fit) == set(dates) and all(set(r) == set(dates) for r in arms.values()), 'Complete date ledger')
    contrasts = {f'{a}_to_{b}': informed.contrast(arms[a], arms[b], dates, readout) for a, b in CONTRASTS}
    require(fingerprints(FILES) == proofs, 'Stable diagnostic sources')
    return dict(id=559, family=558, policy=f'i{t.ix}_{t.mode}', sha256_lf=proofs, baseline=stamps, market=readout,
                coverage=dict(targets=len(seq.DAYS), dates=dates, missing=missing), contrasts=contrasts,
                arms={k:dict(series=rows, monthly=market.monthly(rows, dates, readout),
                             branches=update.branches(rows, dates)) for k, rows in arms.items()},
                conditioning_fit=conditioning(fit, dates))


def summary(record):
    """Return only whole common-window counts and signs after the caller matches A and B."""
    require((record['id'], record['family']) == (559, 558) and set(record['arms']) == set(ARMS),
            'One checked history-update result')
    dates = record['coverage']['dates']
    chosen = set(dates)
    n = len(dates)
    total = len(seq.DAYS)
    require(dates == [d for d in seq.DAYS if d in chosen] and record['coverage']['targets'] == total,
            'One registered common-window calendar')
    out = dict(targets=total, common_months=None, arms=None, contrasts=None, conditioning_fit=None)
    if n < release.MIN_OBSERVATIONS:
        return out
    models = {}
    for k, row in record['arms'].items():
        month = row['monthly']
        require(month['dates'] == dates and release.count(month['n'], n) == n, 'Same dates throughout')
        z = release.monthly(month, dates)
        for q in SCOPES:
            dest = z['scopes'][q]
            del dest['direct_to_model']
            a = row['branches'][q]
            require(release.count(a['n'], n) == n, 'Same market branch coverage')
            dest['days_any_branch'] = release.hits(a['days_any'], n)
            dest['days_all_branches'] = release.hits(a['days_all'], n)
        models[k] = z
    gaps = {}
    for a, b in CONTRASTS:
        key = f'{a}_to_{b}'
        row = record['contrasts'][key]
        require(row['dates'] == dates and release.count(row['n'], n) == n, 'Use the same loss-comparison dates')
        gaps[key] = {q:release.gains(row['scopes'][q], dates) for q in SCOPES}
    fit = record['conditioning_fit']
    require(release.count(fit['n'], n) == n, 'Same fitted-date coverage with separate outcomes')
    fitted = {k:dict(improved=release.count(fit['whole_window'][k]['improved'], n),
                     **{f:release.sign(fit['whole_window'][k][f], seq.market.EPS)
                        for f in ('mae_gain', 'rmse_gain')}) for k in MOMENTS}
    out.update(common_months=n, arms=models, contrasts=gaps, conditioning_fit=fitted)
    return out
