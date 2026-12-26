"""#536. Inventory checks on one already certified #532 parent-history tree."""

from datetime import date
from pathlib import Path

import numpy as np

from . import delivery_storage_terms as storage
from .delivery_components import BOOK, DATES
from .record import ROOT, require


REG = ROOT/'references/lc_evidence_delivery_history_stock_20261226.json'
FILES = [BOOK, storage.REG, Path(storage.__file__), Path(__file__).with_name('delivery_history.py'),
         REG, Path(__file__)]
DENOMS = ('ratio', 'level')
STOCKS = ('physical', 'flexible', 'earmarked', 'client', 'protected')


def balances(z):
    stock = dict(physical=z['physical'], flexible=z['inv'], earmarked=z['earmarked'],
                 client=z['client'], protected=z['earmarked']+z['client'])
    require(storage.peak(stock['physical']-stock['flexible']-stock['protected']) <= storage.LINK
            and stock['physical'].min() > 0. and stock['flexible'].min() >= -storage.RAW
            and min(stock['earmarked'].min(), stock['client'].min()) >= -storage.LINK,
            'Physical, flexible and protected stocks share one balance')
    return stock


def parent_bridge(t, z, cover, denom):
    """Bridge measured end of #532's parent to #489's fixed-cover opening."""
    m = t.m
    q_anchor = float(m.c0.q)
    require(denom in DENOMS and np.isfinite(cover) and cover > 0.
            and np.isfinite(q_anchor) and q_anchor > 0., 'Positive cover and registered denominator')
    require(abs(m.loss-m.p.inventory_survival) <= storage.LINK
            and m.loss > 0., 'Original physical stock survival')
    q_observed = float(z['q'][0])
    require(np.isfinite(q_observed) and q_observed > 0. and len(z['q']) == 1, 'Unique parent production')
    q_denom = q_observed if denom == 'ratio' else q_anchor
    end = {key: float(values[0]) for key, values in balances(z).items()}
    fixed_phys = cover*q_anchor
    fixed_protected = float(m.e*m.c0.commitment/m.loss)
    fixed_flexible = fixed_phys-fixed_protected
    require(fixed_protected >= 0. and fixed_flexible >= -storage.LINK, 'Feasible #489 fixed-cover opening')
    benchmark = dict(physical=fixed_phys, flexible=fixed_flexible, protected=fixed_protected)
    cover_error = end['physical']-cover*q_denom
    require(max(abs(cover_error), abs(cover_error/q_denom), abs(cover_error/q_anchor)) <= storage.RAW,
            'Original #532 cover condition')
    free_difference = end['flexible']-fixed_flexible
    denominator_term = cover*(q_denom-q_anchor)
    protected_difference = end['protected']-fixed_protected
    reconciliation = free_difference-(denominator_term-protected_difference+cover_error)
    require(abs(reconciliation) <= storage.LINK and abs(reconciliation/q_anchor) <= storage.ACCOUNT,
            'Exact fixed-cover flexible stock comparison including measured equation residual')
    terms = dict(flexible_difference=free_difference, denominator_term=denominator_term,
                 protected_difference=protected_difference, cover_equation_residual=cover_error,
                 reconciliation_error=reconciliation)
    return dict(parent_end_532=end, fixed_opening_489=benchmark, observed_parent_output=q_observed,
                anchor_output=q_anchor, fitted_denominator=q_denom, cover=cover,
                bridge=terms, bridge_per_anchor_output={key: value/q_anchor for key, value in terms.items()})


def target_layers(measured, targets):
    def number(month):
        parsed = date.fromisoformat(month+'-01')
        return parsed.year*12+parsed.month

    require(len(targets) == len(set(targets)), 'Unique calendar targets for this measured end')
    selected = {}
    for goal in targets:
        if goal in DATES:
            layer = 3 if goal == storage.DELAYED else 2
            require(number(goal)-number(measured) == layer, 'Preserve the #532 parent clock')
            selected[goal] = layer
    return selected


def transition(x, z, layer, earlier, child, q_anchor):
    prior = balances(z[layer-1])
    current = balances(z[layer])
    delta = {key: current[key]-np.repeat(prior[key], 8) for key in STOCKS}
    require(storage.peak(delta['physical']-delta['flexible']-delta['protected']) <= storage.LINK
            and storage.peak(delta['protected']-delta['earmarked']-delta['client']) <= storage.LINK,
            'Exact physical and protected stock flow accounts')
    require(storage.peak(x[layer][:, 18]-np.repeat(prior['flexible'], 8)) <= storage.LINK,
            'Same flexible opening as the original Euler account')
    euler = storage.merge([child])
    for key in ('physical', 'flexible', 'protected'):
        require(storage.peak(delta[key]/q_anchor-child['values'][key]) <= storage.ACCOUNT,
                'Same level difference as #527 Euler accounting')
    mean_change = {key: float(values.mean()) for key, values in delta.items()}
    peaks = euler['errors']
    return dict(parent_layer=layer-1, child_layer=layer, future_layer=layer+1,
                parent_nodes=earlier['nodes'], nodes=euler['nodes'], parent_corners=earlier['corners'],
                corners=euler['corners'], positive_multipliers=euler['positive_multipliers'],
                parent_mean={k: float(v.mean()) for k, v in prior.items()},
                child_mean={k: float(v.mean()) for k, v in current.items()},
                level_change=mean_change,
                change_per_anchor_output={k: v/q_anchor for k, v in mean_change.items()},
                log_physical=euler['log_physical'], euler_terms={k: euler['values'][k] for k in storage.TERMS},
                raw_marginal_means=euler['raw'], euler_maxima=peaks)


def inspect(t, x, v, month, item, denom):
    """Account for one caller-accepted full tree; return private JSON-ready measurements."""
    require(denom in DENOMS and (t.ns, t.nu) == (27, 32) and len(x) == len(v) == 6 and
            all(a.shape == (8**j, 27) and u.shape == (8**j, 32)
                for j, (a, u) in enumerate(zip(x, v, strict=True))),
            'One original #532 tree with all five steps and the registered denominator')
    cover = float(item['amount'])
    layers = target_layers(month, item['dates'])
    root = t.allocation(x[0], v[0])
    measured = parent_bridge(t, root, cover, denom)
    inherited_free = x[1][:, 18]
    inherited_protected = t.m.e*x[1][:, 19]/t.m.loss
    require(storage.peak(inherited_free-root['inv'][0]) <= storage.LINK and
            storage.peak(inherited_free+inherited_protected-root['physical'][0]) <= storage.LINK,
            'Measured end-of-parent stock is passed to every first child')
    targets = {}
    if layers:
        last = max(layers.values())
        rule, anchor = storage.stock_rule(t)
        blocks = storage.euler_series(t, rule, anchor, x[:last+2], v[:last+2], {})
        z = {j: t.allocation(x[j], v[j]) for j in {i for top in layers.values() for i in (top-1, top)}}
        for goal, j in layers.items():
            targets[goal] = transition(x, z, j, blocks[j-1], blocks[j], rule.output)
    return dict(id=536, measured_month=month, denom=denom, measurement=measured, targets=targets)
