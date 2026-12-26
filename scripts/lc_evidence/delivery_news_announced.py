"""#570. Announced-plan market checks without a history-update arm."""
import argparse
import json
from pathlib import Path

import numpy as np

from . import delivery_informed_sensitivity as prior
from . import delivery_news_timing as timing
from . import delivery_update_report as report
from .delivery_history_release import validate_counts
from .record import ROOT, check_hashes, digest, fingerprints, read, require

REG = ROOT / 'references/lc_evidence_delivery_news_announced_20261226.json'
REG_SHA = '11625df6ce6eecde3a762a9768a870dc09a031168aa4db9264f9e2f274dd4ad5'
FILES = list(dict.fromkeys([*report.FILES, *prior.FILES, *timing.FILES, REG, Path(__file__).resolve()]))
MARKET = prior.market
DAYS, MIN, EPS = prior.DAYS, prior.MIN, prior.EPS
ARMS = ('544', 'plan_only', '550', 'direct', 'previous')
CONTRASTS = {
    '550_vs_544': ('544', '550'),
    '550_vs_plan_only': ('plan_only', '550'),
    '550_vs_direct': ('direct', '550'),
    '550_vs_previous': ('previous', '550'),
    'plan_only_vs_544': ('544', 'plan_only'),
    'direct_vs_previous': ('previous', 'direct'),
}


def read_score(base, key):
    """Authenticate only the signed announced-plan market records."""
    locations = [base / '公告复查556' / key / v / 'audit.json' for v in 'AB']
    original = [base / '排产比较547' / key / v / 'audit.json' for v in 'AB']
    require(all(f.resolve().is_relative_to(base) for f in (*locations, *original)),
            'Inputs stay inside the private study base')
    receipts = [digest(f) for f in locations]
    signed = [digest(f) for f in original]
    a, b = map(read, locations)
    for note in (a, b):
        check_hashes(note, report.FILES)
        result = note['scored']
        check_hashes(result, report.price.FILES)
        require((result['id'], result['family'], result['policy']) == (552, 550, key)
                and result['baseline'] == signed, 'Registered update and unchanged #544 signoff')
    require(a == b and receipts == [digest(f) for f in locations] and signed == [digest(f) for f in original],
            'Identical and stable signed A/B inputs')
    return a['scored']


def coverage(score):
    original = score['coverage']
    dates = original['dates']
    kept, missing = set(dates), set(original['missing'])
    require(original['targets'] == len(DAYS) and not kept & missing and kept | missing == set(DAYS)
            and dates == [d for d in DAYS if d in kept] and set(score['arms']) == set(report.price.ARMS),
            'Original ordered target calendar and complete arm roster')
    for arm in score['arms'].values():
        require(set(arm['series']) == kept and arm['monthly']['dates'] == dates and
                arm['monthly']['n'] == len(dates), 'Identical target coverage on all signed arms')
    return dates


def forecasts(score, dates, links):
    forecasts = {}
    for name, arm in score['arms'].items():
        series = arm['series']
        require(all(series[d]['month'] == links[d]['opening'] == MARKET.opening(d)[0] for d in dates),
                'Keep the original measured opening at each scored target')
        values = np.asarray([series[d]['mean'] for d in dates], dtype=float)
        require(values.shape == (len(dates), len(MARKET.FIELDS)) and np.isfinite(values).all(),
                'One finite unweighted mean per original target')
        forecasts[name] = values
    panel = score['market']
    np.testing.assert_allclose(forecasts['plan_only'][:, [0, 2, 3]],
                               forecasts['544'][:, [0, 2, 3]], atol=1.e-11, rtol=0.,
                               err_msg='The arithmetic plan comparison must hold the other axes fixed')
    np.testing.assert_allclose(forecasts['direct'], MARKET.direct(panel, dates), atol=1.e-11, rtol=0.,
                               err_msg='Use the original pre-announcement futures baseline')
    forecasts['previous'] = np.array([[panel[d]['prev'], panel[d]['g'], 0., 0.] for d in dates])
    return forecasts


def direction(x):
    return prior.directions.sign(float(x), EPS)


def metric_signs(y, models):
    den = np.square(y).sum(axis=0)
    valid = bool((den > EPS).all())
    loss = {k: np.square(f - y).sum(axis=0) for k, f in models.items()}

    def gain(before, after):
        if not valid:
            return None
        z = (loss[before] - loss[after]) / den
        return dict(joint=direction(z.mean()), **{
            k: direction(v) for k, v in zip(MARKET.FIELDS, z, strict=True)
        })

    covariance = {k: direction(MARKET.signs.moments(panel)[0, 1])
                  for k, panel in {**models, 'observed': y}.items()}
    return dict(covariance=covariance, gains={k: gain(*pair) for k, pair in CONTRASTS.items()})


def summary(y, models, mask):
    """Return a #568-style count and direction table with exactly five arms."""
    require(y.shape == (len(DAYS), len(MARKET.FIELDS)) and
            mask.shape == (len(DAYS),) and mask.dtype.kind == 'b' and set(models) == set(ARMS) and
            np.isfinite(y).all() and all(z.shape == y.shape and np.isfinite(z).all() for z in models.values()),
            'Original finite panel, five arms and one boolean mask')
    n = int(mask.sum())
    if n < MIN:
        return None
    actual = y[mask]
    forecasts = {k: z[mask] for k, z in models.items()}
    return dict(
        n=n,
        hits={k: MARKET.directions(z, actual) for k, z in forecasts.items()},
        destock={k: int((MARKET.seq.signs(z)[:, 2] < 0).sum())
                 for k, z in {**forecasts, 'observed': actual}.items()},
        **metric_signs(actual, forecasts),
    )


def stability(y, models, masks, full):
    measured = {}
    out = {}
    for name, group in masks.items():
        kept = []
        for mask in group:
            if int(mask.sum()) < MIN:
                continue
            key = tuple(mask)
            if key not in measured:
                measured[key] = metric_signs(y[mask], {k: f[mask] for k, f in models.items()})
            kept.append(measured[key])
        out[name] = {
            'panels': len(group), 'suppressed_panels': len(group) - len(kept),
            'covariance': {k: prior.frequency([r['covariance'][k] for r in kept], label)
                           for k, label in full['covariance'].items()},
            'joint_gain': {k: prior.frequency(
                [r['gains'][k]['joint'] if r['gains'][k] is not None else None for r in kept],
                label['joint'] if label is not None else None) for k, label in full['gains'].items()},
        }
    return out


def report_case(score, links, flags):
    require(set(flags) == set(DAYS) and all(type(v) is bool for v in flags.values()),
            'One signed #567 conservative timing flag per original target')
    dates = coverage(score)
    complete = len(dates) == len(DAYS)
    out = dict(targets=len(DAYS), common_months=len(dates) if len(dates) >= MIN else None,
               incomplete_common_window=int(not complete), scopes=None)
    if not complete:
        return out
    panel = score['market']
    require(set(panel) == set(dates), 'Same whole-window observed market calendar')
    fits = forecasts(score, dates, links)
    all_targets = np.ones(len(dates), dtype=bool)
    subset = np.array([flags[d] for d in dates], dtype=bool)
    changes = prior.perturbations(dates, links)
    out['scopes'] = {}
    for scope in MARKET.SCOPES:
        y = MARKET.observed(panel, dates, scope)
        full = summary(y, fits, all_targets)
        out['scopes'][scope] = {
            'all_targets': full,
            'before_quote': summary(y, fits, subset),
            'perturbations': stability(y, fits, changes, full),
        }
    return out


def run(base):
    """Read authorized score and timing inputs, returning only portable counts and signs."""
    base = Path(base).resolve()
    require(not base.is_relative_to(ROOT) and digest(REG, True) == REG_SHA and
            len(DAYS) == 22 and MIN == 6, 'Registered private study and unchanged calendar')
    stamp = fingerprints(FILES)
    (a, _), (b, _) = (prior.clock_read(base.parent, v) for v in 'AB')
    require(a == b, 'Both #548 signed source links agree')
    flags = timing.private_flags(base.parent)
    groups = {}
    for ix, mode in report.src.old.h.r.keys():
        key = f'i{ix}_{mode}'
        groups[key] = report_case(read_score(base, key), a, flags)
    require(fingerprints(FILES) == stamp, 'Unchanged scoring and timing definitions')
    result = dict(id=570, groups=groups)
    validate_counts(result)
    return result


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--base', type=Path, required=True)
    print(json.dumps(run(cli.parse_args().base), indent=2))
