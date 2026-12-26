"""#542. Cross-check one matched #538 record and project stock counts."""

from collections import Counter
from math import isfinite
from pathlib import Path

from . import delivery_history_stock as history
from .record import ROOT, require


REG = ROOT/'references/lc_evidence_delivery_history_bridge_20261226.json'
FILES = [REG, Path(__file__)]
STOCKS = ('physical', 'flexible', 'protected')
DIRECTIONS = ('down', 'flat', 'up')
MARKET_FIELDS = ['spot', 'output', 'stock', 'premium']
KKT = ('raw_kkt', 'scaled_kkt', 'feasibility', 'inventory_feasibility',
       'complementarity', 'interior_slack', 'corner_slack')
COUNTS = ('kkt_exceeded_targets', 'parent_corner_targets', 'child_corner_targets')


def number(value):
    require(type(value) in (float, int) and isfinite(value), 'Finite stock diagnostic required')
    return value


def corner(row, field, limit):
    value = row[field]
    require(type(value) is int and 0 <= value <= limit, 'Integer corner count within the verified support')
    return value > 0


def same_target(report, stock, layer, opening):
    n, parents = 8**layer, 8**(layer-1)
    require((report['month'], report['child_layer'], report['remaining'], report['branches']) ==
            (opening, layer, 5-layer, n) and
            (stock['parent_layer'], stock['child_layer'], stock['future_layer'],
             stock['parent_nodes'], stock['nodes']) == (layer-1, layer, layer+1, parents, n),
            'The market and stock diagnostics must use the same transition and compressed support')
    require(len(report['mean']) == len(MARKET_FIELDS) and
            abs(number(report['mean'][2])-number(stock['log_physical'])) <= history.storage.LINK,
            'The branch mean log physical inventory change differs across diagnostics')
    levels = {k: number(stock['change_per_anchor_output'][k]) for k in STOCKS}
    require(abs(levels['physical']-levels['flexible']-levels['protected']) <= history.storage.ACCOUNT,
            'Additive physical stock must equal flexible plus protected')
    residuals = [number(stock['euler_maxima'][key]) for key in KKT]
    require(min(residuals) >= 0., 'KKT maxima are nonnegative')
    events = (max(residuals) > history.storage.RAW,
              corner(stock, 'parent_corners', parents), corner(stock, 'corners', n))
    return levels, events


def summary(a):
    """Return only whole-window counts or null from a compared #538 receipt."""
    market = a['scored']
    require(a['id'] == 538 and market['id'] == 535 and a['denom'] in history.DENOMS
            and market['denominator'] == a['denom'] and market['policy'] == f"i{a['ix']}_{a['mode']}"
            and market['values'] == MARKET_FIELDS, 'One comparable market and stock report')
    dates = set(history.DATES)
    require(len(dates) == 22, 'The registered market window has 22 targets')
    model = market['models']['532']
    series, coverage = model['series'], model['coverage']
    failed = coverage['missing']
    require(set(series).isdisjoint(failed) and set(series)|set(failed) == dates
            and coverage['expected'] == len(dates) and coverage['n'] == len(series),
            'Preserve the full registered market target partition')
    matched = {}
    for opening, item in a['details'].items():
        stock = item['stock']
        require(stock['id'] == 536 and stock['measured_month'] == opening and stock['denom'] == a['denom'],
                'The stock report must retain the same measured end and denominator')
        targets = stock['targets']
        main_targets = history.target_layers(opening, targets)
        require(main_targets.keys().isdisjoint(matched), 'Each main stock target is unique')
        for d, layer in main_targets.items():
            require(d in series, 'The stock target lacks an accepted market counterpart')
            matched[d] = same_target(series[d], targets[d], layer, opening)
    require(set(matched) == set(series), 'The two diagnostics have different accepted target months')
    for d, failure in failed.items():
        opening = failure['month']
        require(opening not in a['details'] and failure['reason'] == a['missing'].get(opening)
                and d in history.target_layers(opening, [d]), 'The rejected target lacks its original cause and clock')

    result = dict(window_months=None,
                  mean_level_direction={k: dict.fromkeys(DIRECTIONS) for k in STOCKS},
                  **dict.fromkeys(COUNTS))
    if len(matched) != len(dates):
        return result
    counts = {k: Counter(history.storage.direction(levels[k]) for levels, _ in matched.values()) for k in STOCKS}
    result.update(window_months=len(dates),
                  mean_level_direction={k: {s: counts[k][s] for s in DIRECTIONS} for k in STOCKS},
                  **{k: sum(events[j] for _, events in matched.values()) for j, k in enumerate(COUNTS)})
    return result
