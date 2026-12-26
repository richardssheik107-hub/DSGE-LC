"""#563. Private five-calendar-month physical scores on caller-verified trees."""
from pathlib import Path

import numpy as np

from . import (delivery_informed_score as informed, delivery_informed_verify as opening,
               delivery_tail as tail, delivery_update_score as update)
from .record import ROOT, fingerprints, read, require


REG = ROOT/'references/lc_evidence_delivery_late_score_20261226.json'
FILES = list(dict.fromkeys([*update.FILES, *tail.FILES, REG, Path(__file__).resolve()]))
seq = update.seq
market = update.market
DATES = tuple(tail.DATES)
ARMS = ('announcement', 'old', 'plan_only', 'updated')
GROUPS = dict(output=(0,), stock=(1,), joint=(0, 1))
STATE = 1.e-11


def observations(announcements, actual):
    require(len(DATES) == 5 and set(announcements) == set(actual) == set(DATES),
            'Both inputs cover all five registered extension dates')
    results = {}
    for d in DATES:
        row = announcements[d]
        month, first = [market.month_offset(d, -i) for i in (2, 1)]
        require((row['month'], row['first']) == (month, first), 'Original #483 natural-month clock')
        for k in ('cover', 'ratio', 'revision'):
            opening._positive(row[k], 'Positive dated physical and plan input')
        y = np.asarray(actual[d], dtype=float)
        require(y.shape == (2,) and np.isfinite(y).all(), 'Finite Steel Union and physical-inventory log changes')
        results[d] = dict(month=month, first=first, cover=float(row['cover']), ratio=float(row['ratio']),
                          revision=float(row['revision']), log_revision=float(np.log(row['revision'])),
                          actual=y.tolist())
    return results


def hit(means, actual):
    same = seq.signs(means) == seq.signs(actual)
    return {k:int(same[:, axes].all(1).sum()) for k, axes in GROUPS.items()}


def estimate(values, actual, branch):
    mean = values.mean(0)
    err = mean-actual
    detail = dict(mean=mean.tolist(), error=err.tolist(), direction_hits=hit(mean[None, :], actual))
    if branch:
        differences = values-actual
        detail['branches'] = dict(n=len(values), matched=hit(values, actual),
                                  mae=np.abs(differences).mean(0).tolist(),
                                  mse=np.square(differences).mean(0).tolist())
    return detail


def evaluate_date(t, loader, d, data):
    actual = np.array(data['actual'])
    g = data['log_revision']
    forecasts = {k:None for k in ARMS}
    forecasts['announcement'] = estimate(np.array([[g, 0.]]), actual, False)
    pieces, missing = [], []
    for k in informed.PAIRS:
        tree = loader(d, k)
        if tree is None:
            missing.append(k)
            continue
        reference = opening.root(t, data['cover'], 2*k+1, data['ratio'])
        seq.cv.rr.close(tree[0][0][0], reference, STATE)
        pieces.append(update.pair(t, tree, 1, g))
        del tree
    result = dict(**data, missing_pairs=missing, accepted_pairs=len(pieces), forecasts=forecasts,
                  observed_execution=float(actual[0]-g), accounting=None)
    if missing:
        return result
    old, replaced, updated, book = [np.concatenate(z, axis=0) for z in zip(*pieces, strict=True)]
    require(all(z.shape == (64, 4) for z in (old, replaced, updated))
            and book.shape == (64, len(update.COMPONENTS)), 'All original equal-weight physical branch pairs')
    for name, z in zip(ARMS[1:], (old, replaced, updated), strict=True):
        forecasts[name] = estimate(z[:, [1, 2]], actual, True)
    result['accounting'] = dict(zip(update.COMPONENTS, book.mean(0).tolist(), strict=True))
    return result


def losses(rows, forecasts):
    errors = forecasts-rows
    den = np.square(rows).sum(0)
    relative = [float(np.sqrt(a/b)) if b > seq.market.EPS else None
                for a, b in zip(np.square(errors).sum(0), den, strict=True)]
    joint = None if None in relative else float(np.sqrt(np.mean(np.square(relative))))
    return dict(direction_hits=hit(forecasts, rows), mae=np.abs(errors).mean(0).tolist(),
                relative_rmse=relative, joint_relative_rmse=joint,
                output_up=int((seq.signs(forecasts[:,0]) > 0).sum()),
                stock_down=int((seq.signs(forecasts[:,1]) < 0).sum()))


def whole_window(dates):
    actual = np.array([r['actual'] for r in dates.values()])
    forecasts = {k:np.array([z['forecasts'][k]['mean'] for z in dates.values()]) for k in ARMS}
    observed_execution = np.array([z['observed_execution'] for z in dates.values()])
    components = {k:float(np.mean([z['accounting'][k] for z in dates.values()])) for k in update.COMPONENTS}
    execution = {}
    for name, key in (('old', 'old_execution'), ('updated', 'new_execution')):
        values = np.array([z['accounting'][key] for z in dates.values()])
        errors = values-observed_execution
        execution[name] = dict(mean=float(values.mean()), mae=float(np.abs(errors).mean()),
                               direction_matches=int((seq.signs(values) == seq.signs(observed_execution)).sum()))
    contrasts = {}
    for i, a in enumerate(ARMS):
        for b in ARMS[i+1:]:
            contrasts[f'{a}_to_{b}'] = seq.news.contrast(actual, forecasts[a], forecasts[b], DATES)
    return dict(n=len(DATES), arms={k:losses(actual, z) for k, z in forecasts.items()}, contrasts=contrasts,
                execution=dict(observed_mean=float(observed_execution.mean()), models=execution, **components))


def score(t, loader, announcements, actual):
    """Return a private audit, keeping all five dates even when a pair failed."""
    require(read(REG)['id'] == 563 and (t.ix, t.mode) in set(seq.r.keys()) and (t.ns, t.nu) == (27, 32)
            and np.array_equal(t.prob, np.full(8, 1/8)) and np.array_equal(t.m.prob, np.full(16, 1/16)),
            'Original #483 tree design and equal-probability kernel')
    proofs = fingerprints(FILES)
    obs = observations(announcements, actual)
    dates = {d:evaluate_date(t, loader, d, obs[d]) for d in DATES}
    missing = {d:r['missing_pairs'] for d, r in dates.items() if r['missing_pairs']}
    require(fingerprints(FILES) == proofs, 'Stable physical-extension scoring sources')
    return dict(id=563, policy=f'i{t.ix}_{t.mode}', fields=['steel_output', 'physical_stock'],
                sha256_lf=proofs, coverage=dict(expected=len(DATES), complete=len(DATES)-len(missing),
                                               status='incomplete' if missing else 'complete', missing=missing),
                dates=dates, aggregate=None if missing else whole_window(dates))
