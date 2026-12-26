"""#541. Count-only clock and source-period sensitivity for a matched #538 record."""
from pathlib import Path

import numpy as np

from . import delivery_history_directions as directions
from . import delivery_history_market as market
from . import delivery_source_deletion as deletion
from .record import ROOT, digest, months, require

REG = ROOT / 'references/lc_evidence_delivery_history_clock_20261226.json'
REG_SHA = '10b09722b16a8df94828b52fd9414bc679badda82a6cc417bcaa4add65dc3737'
FILES = [REG, Path(__file__).resolve()]
TARGETS = 22
RULES = ('opening', 'span')
EPS = deletion.EPS


def shared_masks(models, dates):
    """Authenticate the measured opening behind the #507 month masks."""
    require(all(set(model['series']) == set(dates) for model in models.values()),
            'Each model covers precisely the full registered target set')
    derived = {}
    for day in dates:
        opening, _ = market.opening(day)
        prior = market.seq.market.PRIOR[day]
        require(all(model['series'][day]['month'] == opening for model in models.values()),
                'All three signed rows use the same measured opening')
        require(deletion.dependencies(day, 'opening') == {opening, prior, day}
                and deletion.dependencies(day, 'span') == set(months(opening, day)),
                'The #507 dependencies match the signed calendar, without a skipped-month splice')
        derived[day] = opening
    require(len(set(derived.values())) < len(dates), 'Retain the shared measured opening')
    return {rule: deletion.masks(dates, rule)[1] for rule in RULES}


def tally(gains, informative):
    valid = gains[informative]
    wins = int((valid > EPS).sum())
    losses = int((valid < -EPS).sum())
    return {
        'model_better': wins,
        'direct_better': losses,
        'tied': len(valid) - wins - losses,
        'uninformative': len(gains) - len(valid),
    }


def score(y, base, fitted, keep):
    """Refit no model. Recompute both errors and their common denominators on kept targets."""
    n = len(y)
    require(y.shape == base.shape == fitted.shape == (n, len(market.FIELDS))
            and np.isfinite([y, base, fitted]).all(), 'One finite paired market panel')
    require(keep.ndim == 2 and keep.shape[1] == n and keep.shape[0] > 0 and
            keep.dtype == np.bool_ and (~keep).any(axis=1).all(), 'One real omission per source month')
    retained = keep.sum(axis=1)
    denominator = keep @ np.square(y)
    error_difference = keep @ (np.square(base - y) - np.square(fitted - y))
    informative = (denominator > EPS) & (retained[:, None] >= 3)
    gains = np.divide(error_difference, denominator, out=np.zeros_like(denominator),
                      where=informative)
    return {
        'source_omissions': len(keep),
        'minimum_retained': int(retained.min()),
        'price': tally(gains[:, 0], informative[:, 0]),
        'output': tally(gains[:, 1], informative[:, 1]),
        'joint': tally(gains.mean(axis=1), informative.all(axis=1)),
    }


def summary(a):
    """Use one already verified #538 receipt in memory and return aggregate counts only."""
    require(digest(REG, True) == REG_SHA, 'Registered clock and source-month comparison')
    scored = a['scored']
    require(a['id'] == 538 and scored['id'] == 535 and a['ix'] in (1, 3)
            and a['mode'] in ('free', 'near') and a['denom'] in ('ratio', 'level')
            and scored['denominator'] == a['denom'] and
            scored['policy'] == f"i{a['ix']}_{a['mode']}" and scored['values'] == list(market.FIELDS),
            'One matched #538 case and its #535 axis order')
    models, _, dates = directions.shared_models(scored)
    require(len(market.seq.DAYS) == TARGETS, 'Fixed 22-month target calendar')
    complete = len(dates) == TARGETS
    out = {
        'id': 541,
        'required_months': TARGETS,
        'common_months': len(dates),
        'incomplete_common_window': int(not complete),
        'comparisons': None,
    }
    if not complete:
        return out
    masks = shared_masks(models, dates)
    panel = scored['market']
    require(set(panel) == set(dates), 'Same observation calendar for the three forecasts')
    direct = market.direct(panel, dates)
    measured = {scope: market.observed(panel, dates, scope) for scope in market.SCOPES}
    out['comparisons'] = {}
    for family, model in models.items():
        fitted = np.asarray([model['series'][d]['mean'] for d in dates], dtype=float)
        out['comparisons'][family] = {
            scope: {rule: score(actual, direct, fitted, keep) for rule, keep in masks.items()}
            for scope, actual in measured.items()
        }
    return out
