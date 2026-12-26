"""#527. Inventory Euler accounting on saved preterminal decisions."""

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import date, timedelta
import json
import os
from pathlib import Path

from .record import ROOT, digest, finish, fingerprints, private_directory, read, require

if __name__ == '__main__':
    for key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS',
                'BLIS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
        os.environ[key] = '1'

import numpy as np


REG = ROOT / 'references/lc_evidence_delivery_storage_terms_20261226.json'
DELAYED = '2026-03'
RAW = 1.e-8
LINK = 1.e-11
ACCOUNT = 2.e-12
DEAD = 1.e-10
TERMS = ('current_spot', 'current_urgency', 'linear_storage', 'inherited_convex',
         'inherited_adjustment', 'future_spot', 'future_urgency', 'discount_at_anchor',
         'future_stock_adjustment', 'multiplier', 'equation_error')
VARIABLES = ('physical', 'flexible', 'protected', *TERMS)


@dataclass(frozen=True)
class Rule:
    survival: float
    share: float
    linear: float
    convex: float
    adjustment: float
    beta: float
    gamma: float
    output: float


@dataclass(frozen=True)
class Anchor:
    spot: float
    urgency: float
    stock: float


def peak(array):
    error = float(np.max(np.abs(array)))
    require(np.isfinite(error), 'Finite verification errors')
    return error


def split(rule, anchor, old, current, future, probabilities):
    """Return stock-unit contributions, marginal terms, and the original Euler slack."""
    a, d, b, k = rule.survival, rule.share, rule.convex, rule.adjustment
    s, u, i, c = (current[key] for key in ('spot', 'U', 'inv', 'producer_c'))
    sn, un, inn, cn = (future[key] for key in ('spot', 'U', 'inv', 'producer_c'))
    require(min(c.min(), cn.min()) > 0. and np.all(probabilities > 0.)
            and abs(probabilities.sum() - 1.) <= ACCOUNT, 'Original positive SDF domain')
    weight = probabilities * rule.beta * (c[:, None] / cn)**rule.gamma

    def pv(x):
        return (weight*x).sum(axis=1)

    mass = weight.sum(axis=1)
    delta = i - old
    raw = dict(current_net_sale=s-d*u, linear_cost=np.full_like(i, rule.linear),
               convex_cost=b*i, current_adjustment=k*delta, future_sale=a*pv(sn),
               future_urgency=a*(1-d)*pv(un), future_adjustment=k*pv(inn-i[:, None]),
               discount_mass=mass)
    gap = (raw['current_net_sale'] + raw['linear_cost'] + raw['convex_cost']
           + raw['current_adjustment'] - raw['future_sale'] - raw['future_urgency']
           - raw['future_adjustment'])
    anchor_future = anchor.spot + (1-d)*anchor.urgency
    anchor_gap = (anchor.spot - d*anchor.urgency + rule.linear + b*anchor.stock
                  - a*rule.beta*anchor_future)
    corner = np.abs(i) <= RAW
    multiplier = np.where(corner, np.maximum(gap, 0.), 0.)
    anchor_multiplier = max(anchor_gap, 0.) if abs(anchor.stock) <= RAW else 0.
    denominator = b + k*(1+mass)
    require(denominator.min() > 0. and rule.output > 0., 'Positive Euler stock coefficient')
    inherited = old - anchor.stock
    numerator = dict(current_spot=-(s-anchor.spot), current_urgency=d*(u-anchor.urgency),
                     linear_storage=np.zeros_like(i), inherited_convex=-b*inherited,
                     inherited_adjustment=-k*mass*inherited, future_spot=a*pv(sn-anchor.spot),
                     future_urgency=a*(1-d)*pv(un-anchor.urgency),
                     discount_at_anchor=a*(mass-rule.beta)*anchor_future,
                     future_stock_adjustment=k*pv(inn-anchor.stock),
                     multiplier=multiplier-anchor_multiplier,
                     equation_error=(gap-multiplier)-(anchor_gap-anchor_multiplier))
    contributions = {key: term/denominator/rule.output for key, term in numerator.items()}
    identity = peak(sum(contributions.values()) - delta/rule.output)
    require(identity <= ACCOUNT, 'Anchor-centered Euler stock identity')
    return dict(gap=gap, anchor_gap=anchor_gap, anchor_multiplier=anchor_multiplier,
                contributions=contributions, raw=raw, denominator=denominator,
                identity_error=identity, corner=corner, multiplier=multiplier)


def stock_rule(t):
    m, p = t.m, t.m.p
    require(abs(m.kI - m.factor*m.c0.spot/m.c0.q) <= ACCOUNT, 'Original adjustment coefficient')
    rule = Rule(p.inventory_survival, m.share, p.storage_linear, p.storage_quadratic,
                m.kI, p.beta, p.gamma[1], m.c0.q)
    x = t.center[None]
    z = t.allocation(x, t.start(x))
    anchor = Anchor(float(z['spot'][0]), float(z['U'][0]), float(x[0, 18]))
    require(peak(z['inv'] - anchor.stock) <= LINK and
            abs(anchor.spot + p.storage_linear + p.storage_quadratic*anchor.stock - m.share*anchor.urgency
                - rule.survival*p.beta*(anchor.spot+(1-m.share)*anchor.urgency)) <= RAW,
            'Stock and Euler equation aligned at the steady anchor')
    return rule, anchor


def euler_series(t, rule, anchor, states, decisions, signed):
    m = t.m
    blocks = []
    z = t.allocation(states[0], decisions[0])
    for j in range(len(states)-1):
        x, y = states[j:j+2]
        n = len(x)
        next_z = t.allocation(y, decisions[j+1])
        f = {key: a.reshape(n, 8, *a.shape[1:]) for key, a in next_z.items()}
        move_error = peak(t.move(x, z).reshape(y.shape)-y)
        require(move_error <= LINK, 'One stored successor per signed state')
        ans = split(rule, anchor, x[:, 18], dict(z, producer_c=z['consumption'][:, 1]),
                    dict(f, producer_c=f['consumption'][:, :, 1]), t.prob)
        raw, scaled = (m.conditions(x, z, f, scale, t.prob).reshape(n, m.nu)[:, 19]
                       for scale in (False, True))
        g, i = ans['gap'], z['inv']
        q, price = i/m.qref, g/m.pref
        normalized = np.minimum(q, price)
        conventional = np.where(q < price, i, g)
        errors = dict(identity=ans['identity_error'], state=move_error, derivative=peak(g-raw),
                      scaled_derivative=peak(price-scaled), raw_kkt=peak(conventional),
                      scaled_kkt=peak(normalized), feasibility=peak(np.minimum(0., g)),
                      inventory_feasibility=peak(np.minimum(0., i)),
                      complementarity=peak(i*g), interior_slack=peak(np.where(ans['corner'], 0., g)),
                      corner_slack=peak(np.where(ans['corner'], g-ans['multiplier'], 0.)),
                      anchor_slack=abs(ans['anchor_gap']))
        require(max(errors.values()) <= RAW and
                peak(z['physical'] - (i+z['earmarked']+z['client'])) <= LINK, 'Original Euler and stock constraints')
        old_physical = x[:, 18] + m.e*x[:, 19]/rule.survival
        if j:
            require(peak(old_physical - np.repeat(prior['physical'], 8)) <= LINK and
                    peak(x[:, 18] - np.repeat(prior['inv'], 8)) <= LINK, 'Inherited within-tree stocks')
            for row, index in signed.get(j, ()):
                for name in ('physical', 'inv', 'earmarked', 'client', 'spot', 'q'):
                    require(abs(z[name][index]-float(row['c_'+name])) <= LINK and
                            abs(prior[name][index//8]-float(row['p_'+name])) <= LINK,
                            'Recovered allocations match the accepted branch p/c')
        require(peak(z['physical'] - (rule.survival*old_physical + z['q']
                                      - z['physical_delivery'])) <= RAW and old_physical.min() > 0.,
                'Physical stock flow identity')
        physical = (z['physical']-old_physical)/rule.output
        flexible = (i-x[:, 18])/rule.output
        contributions = dict(physical=physical, flexible=flexible, protected=physical-flexible,
                             **ans['contributions'])
        blocks.append(dict(values=contributions, raw=ans['raw'], nodes=n,
                           log_physical=np.log(z['physical']/old_physical),
                           corners=int(ans['corner'].sum()),
                           positive_multipliers=int((ans['multiplier'] > DEAD).sum()), errors=errors))
        prior, z = z, next_z
    return blocks


def calendar(dates):
    prev = {d: (date.fromisoformat(d+'-01')-timedelta(days=1)).isoformat()[:7] for d in dates}
    result = {d: p for d, p in prev.items() if p in dates and DELAYED not in (d, p)}
    require(len(result) == 18, 'Unchanged #523 ordinary calendar')
    return result


def require_private(base, dest):
    require(not base.resolve().is_relative_to(ROOT) and dest.resolve().is_relative_to(base.resolve())
            and dest.resolve() != base.resolve(), 'Separate private output inside signed study base')


def inherited_receipt(base):
    paths = [base/'继承523组489'/version/'audit.json' for version in 'AB']
    a, b = (read(path) for path in paths)
    require(a.pop('version') == 'A' and b.pop('version') == 'B' and a == b and
            (a['id'], a['family']) == (523, 489), 'Identical antecedent #523 A/B receipts')
    for path in a['signed_paths']:
        require(not Path(path).resolve().is_relative_to(ROOT), 'Antecedent retained under private custody')
    return a['cases'], [digest(path) for path in paths]


def accepted_witness(source, t, case, folder, opening, amount, needed):
    entry = case['ledger'][opening]
    label = entry['attempt']
    path = folder/opening/label
    event, = (e for e in case['events'] if (e['month'], e['attempt']) == (opening, label))
    audit = read(path/'audit.json')
    require(event['passed'] and audit['passed'] and audit['scale'] == 1. and audit['cover'] == amount and
            audit['branch'] == 2*case['pair']+1 and
            digest(path/'audit.json') == event['stamp'] and
            digest(path/'solution.npz') == event['artifact'] == entry['artifact'] == audit['artifact'] and
            all(audit[key] == value for key, value in t.stamp.items()) and
            len(audit['checks']) == 2 and all(probe['passed'] for probe in audit['checks']),
            'Accepted hashed full-scale tree, both collateral signs')
    with np.load(path/'solution.npz', allow_pickle=False) as saved:
        levels = range(needed+2)
        states, controls = ([saved[f'{key}{j}'] for j in levels] for key in ('x', 'v'))
    require(all(x.shape == (8**j, t.ns) and v.shape == (8**j, t.nu)
                for j, (x, v) in enumerate(zip(states, controls, strict=True))) and
            peak(states[0][0]-source.a.root(t, audit['cover'], audit['branch'], 1.)) <= LINK,
            'Signed arrival root and complete dynamic tree')
    return states, controls


def merge(blocks):
    """Keep exact equal branch weights within each compressed tree layer."""
    nodes = sum(block['nodes'] for block in blocks)

    def average(key, col=None):
        return float(sum((block[key] if col is None else block[key][col]).sum()
                         for block in blocks)/nodes)

    return dict(nodes=nodes, corners=sum(block['corners'] for block in blocks),
                positive_multipliers=sum(block['positive_multipliers'] for block in blocks),
                values={name: average('values', name) for name in VARIABLES},
                raw={name: average('raw', name) for name in blocks[0]['raw']},
                log_physical=average('log_physical'),
                errors={key: max(block['errors'][key] for block in blocks)
                        for key in blocks[0]['errors']})


def read_group(source, study, base, report, ix, mode, dates):
    a, b = (source.observations(base, v, ix, mode, report) for v in 'AB')
    require(a == b, 'Signed A and B p/c coverage and levels agree')
    good, _ = a
    t, openings = source.a.setup(study, base, 'A', ix, mode)
    source.a.s.old.direct.center(t)
    rule, anchor = stock_rule(t)
    targets = defaultdict(list)
    for d in dates:
        if d in good:
            opening = good[d][0]['opening_month']
            require(all(row['opening_month'] == opening for row in good[d]), 'One signed opening date')
            targets[opening].append(d)
    result = defaultdict(list)
    receipts = [r for r in report['cases'] if (r['ix'], r['mode']) == (ix, mode)]
    for receipt in receipts:
        pair = receipt['pair']
        folder = source.a.group(base/'首月创新A', ix, mode, pair)
        require(digest(folder/'index.json') == receipt['index'], 'Exact accepted index')
        index = read(folder/'index.json')
        require(index['pair'] == pair, 'Correct signed pair index')
        for opening, months in targets.items():
            signed = defaultdict(list)
            for d in months:
                layer = 2 if d == DELAYED else 1
                filtered = [r for r in good[d] if int(r['root_pair']) == pair]
                require(len(filtered) == 8**layer and d in index['ledger'][opening]['dates'],
                        'Whole retained branch set in accepted index')
                signed[layer] = [(r, n) for n, r in enumerate(filtered)]
            states, decisions = accepted_witness(source, t, index, folder, opening,
                                                 openings[opening]['amount'], 3)
            blocks = euler_series(t, rule, anchor, states, decisions, signed)
            for d in months:
                if d != DELAYED:
                    for layer, row in enumerate(blocks):
                        result[d, layer].append(merge([row]))
                else:
                    result[d, 2].append(merge([blocks[2]]))
    require(all(len(rows) == 8 for rows in result.values()), 'Full eight stored root pairs')
    return {key: combine(rows) for key, rows in result.items()}


def combine(rows):
    nodes = sum(row['nodes'] for row in rows)
    require(all(row['nodes'] == rows[0]['nodes'] for row in rows), 'Equal compressed layers per pair')
    return dict(nodes=nodes, corners=sum(row['corners'] for row in rows),
                positive_multipliers=sum(row['positive_multipliers'] for row in rows),
                values={k: sum(row['values'][k] for row in rows)/len(rows) for k in VARIABLES},
                raw={k: sum(row['raw'][k] for row in rows)/len(rows) for k in rows[0]['raw']},
                log_physical=sum(row['log_physical'] for row in rows)/len(rows),
                errors={k: max(row['errors'][k] for row in rows) for k in rows[0]['errors']})


def direction(x):
    return 'down' if x < -DEAD else 'up' if x > DEAD else 'flat'


def aggregate(table):
    groups = defaultdict(list)
    for key, row in table:
        groups[key].append(row)
    require(groups and len({len(v) for v in groups.values()}) == 1, 'Equal setting support within a window')
    means = {k: [sum(row['values'][k] for row in rows)/len(rows) for rows in groups.values()]
             for k in VARIABLES}
    grand = {k: sum(monthly)/len(monthly) for k, monthly in means.items()}
    require(abs(sum(grand[k] for k in TERMS)-grand['flexible']) <= ACCOUNT, 'Equal date Euler accounting')
    return dict(months=len(groups), nodes=sum(row['nodes'] for _, row in table),
                corners=sum(row['corners'] for _, row in table),
                positive_multipliers=sum(row['positive_multipliers'] for _, row in table),
                direction={k: direction(v) for k, v in grand.items()},
                monthly_directions={k: dict(Counter(map(direction, v))) for k, v in means.items()},
                mean_by_anchor_output=grand,
                maxima={k: max(row['errors'][k] for _, row in table) for k in table[0][1]['errors']})


def check_inherited(expected, d, p, reset, inherited):
    item = expected[d]
    require((item['previous'], item['kind']) == (p, 'ordinary'), 'Same #523 calendar entry')
    for label, have, layer in [('reset', reset, 1), ('inherited', inherited, 2)]:
        prior = item[label]
        require(prior['layer'] == layer and prior['outputs']['primary']['branches'] == have['nodes']
                and abs(prior['outputs']['primary']['mean'][2]-have['log_physical']) <= LINK,
                'Same #523 reset or inherited branch population and physical log change')


def run(study, base, dest, family):
    require(family == '489', 'The reserved #495 adapter awaits its independent receipt')
    require_private(base, dest)
    from . import delivery_arrival_verify as source

    registration = read(REG)
    require(registration['id'] == 527, 'Registered decomposition')
    report = source.validate()
    dates = source.b.DATES
    pairs = calendar(dates)
    old, inherited_hashes = inherited_receipt(base)
    windows = defaultdict(list)
    details = []

    def add(window, date, setting, row):
        windows[window].append((date, row))
        raw_margins = {'raw_'+key: value for key, value in row['raw'].items()}
        details.append(dict(window=window, month=date, setting=setting, nodes=row['nodes'],
                            corners=row['corners'], positive_multipliers=row['positive_multipliers'],
                            log_physical=row['log_physical'], **row['values'], **raw_margins))

    for ix, mode in source.keys():
        name = f'i{ix}_{mode}'
        rows = read_group(source, study, base, report, ix, mode, dates)
        for d in dates:
            key = (d, 2 if d == DELAYED else 1)
            require(key in rows, 'Complete main #489 support')
            add('main', d, name, rows[key])
            if d != DELAYED:
                for layer in range(4):
                    add(f'ordinary_layer_{layer}', d, name, rows[d, layer])
            if d in pairs:
                p = pairs[d]
                reset, inherited = rows[d, 1], rows[p, 2]
                check_inherited(old[name]['dates'], d, p, reset, inherited)
                add('paired_reset', d, name, reset)
                add('paired_inherited', d, name, inherited)
        print('Recomputed #527', name, flush=True)
    summaries = {key: aggregate(table) for key, table in windows.items()}
    require(summaries['main']['months'] == 22 and summaries['paired_reset']['months'] == 18
            and summaries['paired_inherited']['months'] == 18
            and all(summaries[f'ordinary_layer_{j}']['months'] == 21 for j in range(4)),
            'Complete registered windows')
    result = dict(id=527, family=489, version=registration['version'], summaries=summaries,
                  sha256_lf=fingerprints([REG, Path(__file__), *source.FILES, source.a.OUT]),
                  inherited_receipts=inherited_hashes)
    finish(private_directory(dest), result, {'monthly.csv': details})
    return {key: {k: v for k, v in row.items() if k != 'mean_by_anchor_output'}
            for key, row in summaries.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('study', 'base', 'dest'):
        parser.add_argument('--'+key, type=Path, required=True)
    parser.add_argument('--family', choices=('489', '495'), required=True)
    print(json.dumps(run(**vars(parser.parse_args())), ensure_ascii=False))


if __name__ == '__main__':
    main()
