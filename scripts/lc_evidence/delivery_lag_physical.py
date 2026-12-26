"""#571. Physical stock and exit tests on the caller's paired one-lag scan."""
from pathlib import Path

import numpy as np

from . import delivery_news_physical as physical
from .record import ROOT, read, require

REG = ROOT/'references/lc_evidence_delivery_lag_physical_20261226.json'
PLAN = read(REG)
FILES = list(dict.fromkeys([*physical.FILES, ROOT/'references/lc_evidence_delivery_flow_20261226.json',
                            ROOT/'references/lc_evidence_delivery_lag_20261226.json',
                            REG, Path(__file__).resolve()]))
EPS = PLAN['direction_tolerance']
market = physical.report.score.market
DAYS = physical.src.DAYS


def collect(t, x, v, X, V, j):
    """Called once for a certified representative; no new load or equilibrium solve."""
    return physical.inspect(t, x, v, X, V, j)


def ratios(pairs, arm):
    """#486 coordinates in units of each branch's own preceding output, then averaged."""
    def column(k):
        return np.concatenate([pairs[i][arm]['values'][k] for i in range(8)])
    q, start, end, delivery, loss, growth = map(column, (
        'output', 'opening', 'closing', 'delivery', 'loss', 'log_output'))
    require(min(q.min(), start.min(), end.min(), delivery.min()) > 0. and loss.min() >= 0.,
            'Positive quantities for comparison')
    a = np.exp(growth)
    scale = a/q
    b = (end-start)*scale
    d, l = delivery*scale, loss*scale
    c = d+l
    physical.check(a-b-c, 'Net exits equal deliveries and loss on every branch', EPS)
    physical.check(b-column('physical')*scale, 'Physical accumulation on common units')
    rate = loss/start
    physical.check(rate-rate[0], 'Common modeled spoilage rate')
    require(0. <= rate[0] < 1., 'Original survival')
    return np.array([a.mean(), b.mean(), c.mean(), d.mean(), l.mean()]), c, float(rate[0])


def survey(row, rate):
    """Only the aggregate exit is identified by the survey balance. Loss is imposed."""
    cover, steel, stock = (float(row[k]) for k in ('cover', 'steel', 'stock'))
    require(cover > 0. and np.isfinite([cover, steel, stock]).all(), 'Signed steel stock and output panel')
    a = np.exp(steel)
    end = a*cover
    start = end*np.exp(-stock)
    b, loss = end-start, rate*start
    result = np.array([a, b, a-b, a-b-loss, loss])
    require(min(a, start, end) > 0. and np.isfinite(result).all(), 'Positive survey denominators')
    return result


def sign(x):
    return 1 if x > EPS else -1 if x < -EPS else 0


def tests(values, exits, observed):
    a, b, c, d, loss = values
    ao, bo, co, do, lo = observed
    physical.check((a-ao)-(c-co)-(b-bo), 'Production and exit error identity', EPS)
    physical.check((c-co)-(d-do)-(loss-lo), 'Delivery and loss error identity', EPS)
    direction = sign(bo)
    wrong = sign(b)*direction == -1
    needed = wrong and sign(ao-c)*direction == -1
    all_wrong = wrong and bool(np.all((ao-exits)*direction < -EPS))
    require((not needed or (co-c)*direction < -EPS) and (not all_wrong or needed),
            'Exit discrepancy necessary at fixed observed production')
    return dict(
        delivery_above_loss=d-loss > EPS,
        exit_error_above_output_error=abs(c-co)-abs(a-ao) > EPS,
        implied_delivery_error_above_loss_error=abs(d-do)-abs(loss-lo) > EPS,
        implied_loss_error_above_delivery_error=abs(loss-lo)-abs(d-do) > EPS,
        opposite_accumulation=wrong,
        exit_change_required=needed,
        exit_too_high_when_required=needed and direction > 0,
        exit_too_low_when_required=needed and direction < 0,
        every_branch_requires_exit_change=all_wrong,
        observed_output_alone_restores_sign=wrong and sign(ao-c) == direction,
        observed_exit_alone_restores_sign=wrong and sign(a-co) == direction,
    )


def exit_counts(records, panel):
    daily = {'544': [], '571': [], 'difference': []}
    for d in DAYS:
        old, new = [ratios(records[d], arm) for arm in physical.ARMS]
        physical.check(old[2]-new[2], 'Same survival convention for both histories')
        observed = survey(panel[d], old[2])
        for key, (means, exits, _) in zip(('544', '571'), (old, new), strict=True):
            daily[key].append(tests(means, exits, observed))
        _, _, exit_change, delivery, loss = new[0]-old[0]
        physical.check(exit_change-delivery-loss, 'Net exit differential identity')
        gap = abs(delivery)-abs(loss)
        daily['difference'].append(dict(delivery_change_larger=gap > EPS, loss_change_larger=gap < -EPS,
                                        similar_magnitude=abs(gap) <= EPS,
                                        opposite_changes=sign(delivery)*sign(loss) == -1))
    return {key:{name:sum(int(row[name]) for row in rows) for name in rows[0]}
            for key, rows in daily.items()}


def summary(records, scored, panel):
    """Consume the original #559 score before relabeling, and the same raw market panel."""
    require(PLAN['id'] == 571 and (scored['id'], scored['family']) == (559, 558)
            and set(records) == set(DAYS) and len(DAYS) == 22,
            'All target slots and the original internal score')
    require(market.observation_data(panel) == scored['market'], 'Same uncropped market input')
    rows, missing = {}, {}
    for d in DAYS:
        pairs = records[d]
        require(isinstance(pairs, dict) and all(type(k) is int and k in range(8) for k in pairs),
                'Representatives indexed zero through seven')
        month, layer = market.opening(d)
        absent = sorted(set(range(8))-set(pairs))
        if absent:
            missing[d] = (month, absent)
            rows[d] = None
        else:
            rows[d] = physical.target(pairs, scored, d, month, layer-1)
    dates = [d for d in DAYS if d not in missing]
    coverage = scored['coverage']
    require(coverage['targets'] == 22 and coverage['dates'] == dates
            and {d:(r['month'], r['missing_pairs']) for d, r in coverage['missing'].items()} == missing
            and all(set(scored['arms'][k]['series']) == set(dates) for k in physical.ARMS),
            'No replacement, lost or misdated representative')
    out = physical.summary(rows)
    if not missing:
        stats = out['diagnostics']
        stats['571'] = stats.pop('558')
        stats['net_exit'] = exit_counts(records, panel)
    physical.report.validate_counts(out)
    return out
