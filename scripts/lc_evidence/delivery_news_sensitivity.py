"""#564. Compare signed announcement and history updates on the same market targets."""
import argparse
import json
from math import ceil, floor
from pathlib import Path

import numpy as np

from . import delivery_informed_sensitivity as prior
from . import delivery_memory_report as memory
from . import delivery_update_report as update
from .record import ROOT, check_hashes, digest, fingerprints, read, require

REG = ROOT / 'references/lc_evidence_delivery_news_sensitivity_20261226.json'
REG_SHA = 'e3a0af8c282c09822d4e2b1f6b29138c14b505ab0f574894f98898887cf3afc3'
FILES = list(dict.fromkeys([*update.FILES, *memory.FILES, *prior.FILES, REG, Path(__file__).resolve()]))
market = prior.market
DAYS, MIN, EPS = prior.DAYS, prior.MIN, prior.EPS
GRID = {'covariance': 1.e-5, 'joint_gain': .05}
DELETIONS = ('target', 'opening', 'span', 'announcement')
COMPARISONS = {
    '550_vs_544': ('544', '550'), '550_vs_direct': ('direct_550', '550'),
    '558_vs_544': ('544', '558'), '558_vs_direct': ('direct_558', '558'),
}
SOURCES = {
    '547': ('排产比较547', prior.report, prior.report.market, (546, 544)),
    '556': ('公告复查556', update, update.price, (552, 550)),
    '560': ('历史核验560', memory, memory.score, (559, 558)),
}


def read_pair(base, key, family):
    folder, verifier, score, ids = SOURCES[family]
    paths = [base / folder / key / edition / 'audit.json' for edition in 'AB']
    require(all(path.resolve().is_relative_to(base) for path in paths), 'Private score-copy path')
    stamps = [digest(path) for path in paths]
    a, b = map(read, paths)
    for record in (a, b):
        check_hashes(record, verifier.FILES)
        original = record['scored']
        check_hashes(original, score.FILES)
        require((original['id'], original['family']) == ids and original['policy'] == key,
                'Original score, update family and policy identity')
    require(a == b and stamps == [digest(path) for path in paths], 'Exact stable private A/B copies')
    return a['scored'], stamps


def covered(scored, names):
    coverage = scored['coverage']
    days = coverage['dates']
    missing = set(coverage['missing'])
    require(days == [d for d in DAYS if d in set(days)] and coverage['targets'] == len(DAYS)
            and not set(days) & missing and set(days) | missing == set(DAYS)
            and set(scored['arms']) == set(names), 'Complete original coverage and ordered unique targets')
    for arm in scored['arms'].values():
        require(set(arm['series']) == set(days) and arm['monthly']['dates'] == days
                and arm['monthly']['n'] == len(days), 'Private coverage and monthly scores agree')
    return set(days)


def mean_panel(rows, dates, links):
    for d in dates:
        z = rows[d]
        require(z['month'] == links[d]['opening'] == market.opening(d)[0],
                'Each target retains its original measured opening')
    values = np.asarray([rows[d]['mean'] for d in dates], dtype=float)
    require(values.shape == (len(dates), len(market.FIELDS)) and np.isfinite(values).all(),
            'One finite original mean per target and each of the four axes')
    return values


def arms(original, a, b, dates, links):
    anchor = original['models']['544']['series']

    def values(report, key):
        return mean_panel(report['arms'][key]['series'], dates, links)

    frozen = mean_panel(anchor, dates, links)
    for edition in (a, b):
        np.testing.assert_allclose(values(edition, '544'), frozen, atol=1.e-11, rtol=0.,
                                   err_msg='Embedded #544 means must match the signed original')
    direct_a = values(a, 'direct')
    direct_b = values(b, 'same_information')
    np.testing.assert_allclose(direct_a, market.direct(original['market'], dates), atol=1.e-11, rtol=0.,
                               err_msg='Use the #556 same-bulletin direct benchmark')
    earlier = np.array([[original['market'][d][k] for k in ('prev', 'g')] + [0., 0.] for d in dates])
    np.testing.assert_allclose(direct_b, earlier, atol=1.e-11, rtol=0.,
                               err_msg='Use #560 same-information direct, with previous basis')
    return {'544': frozen, '550': values(a, '550'), '558': values(b, '558'),
            'direct_550': direct_a, 'direct_558': direct_b}


def scores(actual, forecasts, keep):
    y = actual[keep]
    arms_used = {name: f[keep] for name, f in forecasts.items()}
    covariance = {name: float(market.signs.moments(f)[0, 1]) for name, f in
                  {'observed': y, **arms_used}.items()}
    den = np.square(y).sum(axis=0)
    informed = bool((den > EPS).all())
    err = {name: np.square(f - y).sum(axis=0) for name, f in arms_used.items()}
    gain = {name: float(np.mean((err[base] - err[candidate]) / den)) if informed else None
            for name, (base, candidate) in COMPARISONS.items()}
    return {'covariance': covariance, 'joint_gain': gain}


def interval(values, step):
    informed = [v for v in values if v is not None]
    if not informed:
        return None
    return {'lower_bin': floor(min(informed) / step), 'upper_bin': ceil(max(informed) / step)}


def full_counts(full, deletions):
    out = {}
    for measure, values in full.items():
        out[measure] = {
            name: {'direction': prior.directions.sign(value, EPS) if value is not None else None,
                   'full_interval': interval([value], GRID[measure]),
                   'pooled_deletion_interval': interval([z[measure][name] for z in deletions], GRID[measure])}
            for name, value in values.items()
        }
    return out


def signs(full, retained):
    return {measure: {name: prior.frequency(
        [prior.directions.sign(value, EPS) if value is not None else None
         for value in (r[measure][name] for r in retained)],
        prior.directions.sign(original, EPS) if original is not None else None)
        for name, original in values.items()}
        for measure, values in full.items()}


def project(y, forecasts, masks):
    require(y.shape == (len(DAYS), len(market.FIELDS)) and np.isfinite(y).all(),
            'Complete finite common outcomes')
    all_targets = np.ones(len(DAYS), dtype=bool)
    full = scores(y, forecasts, all_targets)
    evaluated = {}
    sensitivity = {}
    for name, group in masks.items():
        valid = []
        for keep in group:
            if int(keep.sum()) < MIN:
                continue
            mask = tuple(keep)
            if mask not in evaluated:
                evaluated[mask] = scores(y, forecasts, keep)
            valid.append(evaluated[mask])
        sensitivity[name] = {'panels': len(group), 'suppressed_panels': len(group) - len(valid),
                             **signs(full, valid)}
    pooled = {tuple(row) for name in DELETIONS for row in masks[name] if int(row.sum()) >= MIN}
    return dict(full=full_counts(full, [evaluated[mask] for mask in pooled]), sensitivity=sensitivity)


def summary(original, a, b, links, baseline_hashes):
    """Compute only on the original unbroken common scoring window."""
    require(a['baseline'] == b['baseline'] == baseline_hashes and
            a['policy'] == b['policy'] == original['policy'] and
            a['market'] == b['market'] == original['market'] and set(original['market']) == set(DAYS),
            'Same signed baseline bytes, policy and observations')
    old = original['models']['544']
    old_days = set(old['series'])
    missing = set(old['coverage']['missing'])
    require(not (old_days & missing) and old_days | missing == set(DAYS) and
            old['coverage']['n'] == len(old_days), 'Complete original #544 coverage')
    joint = old_days & covered(a, update.price.ARMS) & covered(b, memory.score.ARMS)
    complete = len(joint) == len(DAYS)
    out = dict(required_months=len(DAYS), common_months=len(joint) if len(joint) >= MIN else None,
               incomplete_common_window=int(not complete), scopes=None)
    if complete:
        dates = list(DAYS)
        forecasts = arms(original, a, b, dates, links)
        masks = prior.perturbations(dates, links)
        out['scopes'] = {scope: project(market.observed(original['market'], dates, scope),
                                       forecasts, masks) for scope in market.SCOPES}
    return out


def run(base, dest):
    require(digest(REG, True) == REG_SHA and len(DAYS) == 22 and MIN == 6, 'Fixed sensitivity registration')
    base, dest = base.resolve(), dest.resolve()
    require(dest.parent == base and not base.is_relative_to(ROOT), 'Private study output')
    stamp = fingerprints(FILES)
    (clocks_a, source_a), (clocks_b, source_b) = (prior.clock_read(base.parent, v) for v in 'AB')
    require(clocks_a == clocks_b, 'Independent #548 signed source calendars')
    groups = {}
    receipts = {}
    for ix, mode in prior.report.src.h.r.keys():
        key = f'i{ix}_{mode}'
        original, old_sha = read_pair(base, key, '547')
        a, a_sha = read_pair(base, key, '556')
        b, b_sha = read_pair(base, key, '560')
        groups[key] = summary(original, a, b, clocks_a, old_sha)
        receipts[key] = {'baseline': old_sha, 'announcement': a_sha, 'history': b_sha}
    require(fingerprints(FILES) == stamp, 'Stable input definitions')
    result = dict(id=564, sha256_lf=stamp, survey_sha256={'A': source_a, 'B': source_b},
                  score_sha256=receipts, groups=groups)
    if dest.exists():
        require(read(dest) == result, 'Existing sensitivity certificate differs')
    else:
        with dest.open('x', encoding='utf8', newline='\n') as stream:
            json.dump(result, stream, ensure_ascii=False, allow_nan=False, indent=2)
            stream.write('\n')
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base', type=Path, required=True)
    parser.add_argument('--dest', type=Path)
    args = parser.parse_args()
    result = run(args.base, args.dest or args.base / '公告敏感564.json')
    print(f"Verified #564 paired score sensitivities for {len(result['groups'])} rules")
