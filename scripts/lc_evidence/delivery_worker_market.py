"""#576. Project caller-verified worker-complementarity scores into public counts."""

from pathlib import Path

import numpy as np

from . import (
    delivery_memory_score as score,
    delivery_news_distance as distance,
    delivery_news_sensitivity as sensitivity,
    delivery_news_timing as timing,
)
from .delivery_history_release import validate_counts
from .record import ROOT, read, require


REG = ROOT / 'references/lc_evidence_delivery_worker_market_20261226.json'
FILES = list(dict.fromkeys([
    *score.FILES, *distance.FILES, *sensitivity.FILES, *timing.FILES, REG,
    Path(__file__).resolve(),
]))
market = sensitivity.market
DAYS = tuple(sensitivity.DAYS)
EPS = sensitivity.EPS
EARLY = 6
ARMS = {'544': '544', '575': '558', 'same_information': 'same_information', 'later_quote': 'later_quote'}
REFERENCES = ('544', 'same_information', 'later_quote')
SIGNS = ('down', 'flat', 'up')


def census(values):
    positions = market.seq.signs(values)
    return {
        field: {name: int((positions[:, j] == k).sum()) for k, name in enumerate(SIGNS, -1)}
        for j, field in enumerate(market.FIELDS)
    }


def sign(value):
    return score.release.sign(float(value), EPS)


def gains(actual, candidate, comparator):
    """Unrounded #564 normalized squared loss difference on the requested window."""
    denom = np.square(actual).sum(axis=0)
    diff = np.square(comparator-actual).sum(axis=0) - np.square(candidate-actual).sum(axis=0)
    require(np.isfinite(denom).all() and np.isfinite(diff).all(), 'Finite original squared losses')
    informed = denom > EPS
    relative = np.divide(diff, denom, out=np.zeros_like(diff), where=informed)
    return {
        **{k: sign(v) if ok else None for k, v, ok in zip(market.FIELDS, relative, informed, strict=True)},
        'joint': sign(relative.mean()) if informed.all() else None,
    }


def arms(scored):
    result = {}
    panel = scored['market']
    require(set(panel) == set(DAYS), 'Original complete scored market panel')
    for name, internal in ARMS.items():
        rows = scored['arms'][internal]['series']
        for d, row in rows.items():
            opening, layer = market.opening(d)
            require((row['month'], row['child_layer'], row['branches']) == (opening, layer-1, 8**layer),
                    'All eight authenticated pairs and the original scoring layer')
        means = np.asarray([rows[d]['mean'] for d in DAYS], dtype=float)
        cov = np.asarray([rows[d]['cov'] for d in DAYS], dtype=float)
        n, p = len(DAYS), len(market.FIELDS)
        require(means.shape == (n, p) and cov.shape == (n, p, p)
                and np.isfinite(means).all() and np.isfinite(cov).all(), 'Original finite four-axis scores')
        result[name] = (means, cov[:, 0, 1])
    earlier = np.array([[panel[d]['prev'], panel[d]['g'], 0., 0.] for d in DAYS])
    later = market.direct(panel, DAYS)
    for name, expected in (('same_information', earlier), ('later_quote', later)):
        require(np.max(abs(result[name][0]-expected)) <= score.tangent.STATE,
                'Reuse the original #559 direct baseline and information date')
    return result


def describe(means, within):
    between = market.signs.moments(means)[0, 1]
    within = within.mean()
    s = market.seq.signs(means)
    return dict(direction=census(means),
                mean_stock_down=int((s[:, 2] < 0).sum()),
                price_up_output_down=int(((s[:, 0] > 0) & (s[:, 1] < 0)).sum()),
                price_output_covariance=dict(within=sign(within), between=sign(between),
                                             total=sign(within+between)))


def panel_summary(panel, forecasts, keep):
    dates = [d for d, yes in zip(DAYS, keep, strict=True) if yes]
    used = {k: (mean[keep], within[keep]) for k, (mean, within) in forecasts.items()}
    scopes = {}
    for scope in market.SCOPES:
        y = market.observed(panel, dates, scope)
        require(y.shape == (len(dates), len(market.FIELDS)) and np.isfinite(y).all(),
                'Original realized observations and scope')
        scopes[scope] = dict(
            observed_direction=census(y),
            observed_price_output_covariance=sign(market.signs.moments(y)[0, 1]),
            mean_direction_hits={k: market.directions(mean, y) for k, (mean, _) in used.items()},
            gains_575={k: gains(y, used['575'][0], used[k][0]) for k in REFERENCES},
        )
    return dict(months=len(dates), arms={k: describe(*row) for k, row in used.items()}, scopes=scopes)


def summarize(base, ix, mode, scored, terms):
    """Use an authenticated private score and its date-keyed #557 detail mapping."""
    base = Path(base).resolve()
    require(not base.is_relative_to(ROOT) and read(REG)['id'] == 576 and
            len(DAYS) == 22 and (ix, mode) in set(market.seq.r.keys())
            and (scored['id'], scored['family'], scored['policy']) == (559, 558, f'i{ix}_{mode}'),
            'Original comparison format and private worker rule')
    covered = sensitivity.covered(scored, tuple(ARMS.values()))
    n = len(covered)
    result = dict(id=576, family=575, targets=len(DAYS), common_months=n, missing_months=len(DAYS)-n)
    if n == len(DAYS):
        fit = scored['conditioning_fit']
        require(fit['n'] == n and set(fit['monthly']) == set(terms) == covered,
                'Full original tangent and fitted moment populations')
        forecasts = arms(scored)
        for d in DAYS:
            panel = scored['market'][d]
            distance._close(fit['monthly'][d]['target'], [panel['g'], panel['prev']], (2,),
                            'Conditioning targets match the scoring panel')
        flags = timing.private_flags(base.parent)
        require(set(flags) == covered and all(type(x) is bool for x in flags.values()) and sum(flags.values()) == EARLY,
                'Exactly the six original conservative pre-tenth-day targets')
        early = np.array([flags[d] for d in DAYS], dtype=bool)
        result.update(
            full_window=panel_summary(scored['market'], forecasts, np.ones(n, dtype=bool)),
            early_clock=panel_summary(scored['market'], forecasts, early),
            conditioning_distance=distance._counts(terms, fit['monthly']),
        )
    validate_counts(result)
    return result
