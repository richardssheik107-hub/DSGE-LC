"""#531b. Count-only review of accepted #489 and #495 historical receipts."""

import argparse
from contextlib import redirect_stdout
from io import StringIO
import json
from math import isfinite
from numbers import Real
from pathlib import Path

from . import (
    delivery_checkpoint as checkpoint,
    delivery_cost_pass as cost,
    delivery_inherited_month as inherited,
    delivery_ore_sign as ore,
    delivery_prior_monotone as stock,
    delivery_route_aggregation as route,
)
from .record import ROOT, check_hashes, digest, fingerprints, read, require


REG = ROOT / 'references/lc_evidence_delivery_history_baselines_20261226.json'
PLAN = read(REG)
FAMILIES = (489, 495)
RULES = tuple(f'i{i}_{mode}' for i, mode in inherited.r.keys())
FILES = [
    REG, inherited.REG, ore.DESIGN, route.DOC, stock.DOC, cost.DESIGN,
    *(Path(module.__file__).resolve() for module in (
        checkpoint, checkpoint.pre, checkpoint.resource, inherited, inherited.directions,
        inherited.sequences, ore, route, stock, cost,
    )),
    Path(__file__).resolve(),
]


def private_child(base, path):
    path = path.resolve()
    require(path != base and path.is_relative_to(base), 'Keep sources within the authorized private directory')
    return path


def sign(value):
    require(isinstance(value, Real) and not isinstance(value, bool) and isfinite(value),
            'Finite signed mean or observation')
    dead = inherited.sequences.DEAD
    return 'up' if value > dead else 'down' if value < -dead else 'tie'


def point(row, scope, observed):
    sample = row['outputs'][scope]
    require(len(sample['mean']) == len(inherited.KEYS), 'Original four signed mean axes')
    mean = dict(zip(inherited.KEYS, map(sign, sample['mean']), strict=True))
    actual = dict(zip(inherited.KEYS, (sign(observed[k]) for k in ('spot', scope, 'stock', 'basis')),
                      strict=True))
    match = {k: all(mean[inherited.KEYS[j]] == actual[inherited.KEYS[j]] for j in axes)
             for k, axes in inherited.GROUPS.items()}
    require(mean == sample['mean_direction'] and actual == sample['observed_direction']
            and match == sample['mean_match'], 'Mean signs reconcile to signed observations')
    return mean, match


def price_volume(cases, actual):
    schedule = inherited.targets()
    require(set(cases) == set(RULES) and set(schedule).issubset(actual), 'Full signed settings and observations')
    output = {}
    for rule in RULES:
        days = cases[rule]['dates']
        require(set(days) == set(schedule), 'Original reset calendar')
        reset_points, ordinary = [], {'reset': [], 'inherited': []}
        for month in schedule:
            entry = days[month]
            require(entry['reset'] is not None and not entry['reset_missing'], 'Full reset sample required')
            left = [point(entry['reset'], scope, actual[month]) for scope in inherited.OUTPUTS]
            require(left[0][0] == left[1][0] and left[0][1]['spot'] == left[1][1]['spot'],
                    'Common model mean and market price across output measures')
            reset_points.append(left)
            if schedule[month]['kind'] == 'ordinary':
                require(entry['inherited'] is not None and not entry['inherited_missing'],
                        'Full ordinary paired sample required')
                right = [point(entry['inherited'], scope, actual[month]) for scope in inherited.OUTPUTS]
                require(right[0][0] == right[1][0], 'Common inherited model mean')
                ordinary['reset'].append(left[0][0])
                ordinary['inherited'].append(right[0][0])
        n, paired = len(reset_points), len(ordinary['inherited'])
        require(n == PLAN['reset_months'] == 22 and paired == PLAN['ordinary_pairs'] == 18,
                'Use only the full registered reset and ordinary populations')
        scopes = {
            name: dict(output_match=sum(row[j][1]['output'] for row in reset_points),
                       joint_price_output_match=sum(row[j][1]['price_output'] for row in reset_points))
            for j, name in enumerate(inherited.OUTPUTS)
        }
        output[rule] = dict(
            reset=dict(n=n, price_match=sum(row[0][1]['spot'] for row in reset_points),
                       price_and_both_outputs_match=sum(all(z[1]['price_output'] for z in row)
                                                        for row in reset_points),
                       output_measures=scopes),
            ordinary_pairs=dict(n=paired, **{
                arm: dict(price_up_output_down=sum(s['spot'] == 'up' and s['output'] == 'down'
                                                  for s in series),
                          destocking=sum(s['stock'] == 'down' for s in series))
                for arm, series in ordinary.items()
            }),
        )
    return output


def dated_baselines(study, base, family):
    folder = private_child(base, base / f'继承523组{family}')
    files = [private_child(base, folder / v / 'audit.json') for v in 'AB']
    first = read(files[0])
    signed = tuple(private_child(base, Path(p)) for p in first['signed_paths'])
    require(len(signed) == 2, 'Both signed direction and path sources')
    for directory in signed:
        for version in 'AB':
            private_child(base, directory / version / 'audit.json')
    direction_receipt = inherited.directions.validated(signed[0], family)
    inherited.sequences.validate(signed[1], family)
    receipt = inherited.compare(folder, family)
    require(receipt['signed_paths'] == first['signed_paths'], 'Unchanged inherited inputs')
    a, b = (inherited.news.market.panel(study, version) for version in 'AB')
    require(a == b, 'Actual market panels agree in both signed copies')
    cases = receipt['cases']
    panels = price_volume(cases, a)
    for name in RULES:
        original = direction_receipt['cases'][name]['series']
        require(set(original) == set(cases[name]['dates']), 'Same full #510 reset population')
        for month, row in cases[name]['dates'].items():
            for scope in inherited.OUTPUTS:
                inherited.cv.rr.close(row['reset']['outputs'][scope]['mean'],
                                      original[month]['mean'], 1.e-11)
    return panels


def predecessor(base, source, family):
    for task, table in (('budgets', 'antecedents.csv'), ('resources', 'resources.csv')):
        for version in 'AB':
            for name in ('binding.json', 'audit.json', table):
                private_child(base, source / (task + version) / name)
    budgets = checkpoint.pair(source, 'budgets', family)
    resources = checkpoint.pair(source, 'resources', family)
    broad = checkpoint.pre.compare(*budgets)
    money = checkpoint.resource.compare(*resources, antecedent_dirs=budgets)
    require(broad['source'] == money['source'] == family, 'Same signed predecessor family')
    total = broad['totals']
    completed = total['outcomes']['complete']
    opened = PLAN['preceding_openings'] * len(RULES)
    require(total['n'] == money['totals']['n'] == opened and not total['outcomes']['audit_error'],
            'Complete ledger of registered openings, including missing roots')
    return dict(
        registered_cases=opened, complete_cases=completed,
        production_check_exclusions=total['status']['production']['contradicted'],
        budget_check_exclusions=total['status']['budget']['contradicted'],
        assigned_plan_exclusions=total['plan_excluded'],
        assigned_portfolio_exclusions=total['portfolio_excluded'],
        resource_check_exclusions=money['totals']['status']['contradicted'],
    )


def inverse_order(base, source, family):
    folder = base / f'前库序524组{family}'
    receipt = read(private_child(base, folder / 'audit.json'))
    check_hashes(receipt, stock.paths(family))
    require((receipt['id'], receipt['source'], receipt['population']) ==
            (524, family, 'recovered_candidates_only') and receipt['replicas_match'] is True,
            'Verified prior-inventory scope and independent upstream claim')
    (a, pa), (b, pb) = (stock.load(source, base, family, v) for v in 'AB')
    require(a == b and receipt['receipts'] == dict(A=pa, B=pb),
            'Single #524 receipt binds both complete source copies')
    groups = receipt['candidates']
    measure = PLAN['inverse_order_measurement']
    actual = {k: v[measure] for k, v in receipt['observations'].items()}
    require(len(groups) == PLAN['preceding_openings'] and set(groups) == set(actual),
            'Same fixed-anchor population')
    counts = {}
    for mode in stock.CUSTODY:
        checked = stock.diagnose({k: [r[mode] for r in rows] for k, rows in groups.items()}, actual)
        require(checked == receipt['tests'][measure][mode] and checked['status'] == 'covered',
                'Strict inverse-order counts agree with rounded-display audit')
        counts[mode] = checked['wide']['strict_pairs']
    return dict(openings=len(groups), strict_reversed_pairs=counts)


def ore_coverage(study, base, family):
    receipt = read(private_child(base, base / f'矿价方向520组{family}b' / 'audit.json'))
    require((receipt['id'], receipt['family']) == (520, family)
            and digest(ore.DESIGN, True) == ore.DESIGN_SHA, 'Registered ore direction replay')
    check_hashes(receipt, [ore.DESIGN, Path(ore.__file__).resolve(), ore.ore.OUT, ore.clock.OUT,
                           *ore.dispatch.inputs(family)])
    dates = tuple(ore.joint.DATES)
    quotes, exact, q_pins = ore.signed_quotes(study, read(ore.DESIGN), dates)
    wedge, w_pins = ore.signed_dispatch(base, read(ore.DESIGN), family, dates)
    summary = ore.summarize(quotes, wedge, ore.inverse_q(study, dates, exact))
    require(summary == receipt['summary'] and {**q_pins, **w_pins} == receipt['source_sha256'],
            'Single #520 receipt must agree with the signed A/B upstreams')
    return dict(registered=summary['target_months'],
                quote_covered=summary['available_unique_target_months'])


def route_coverage(base, family):
    folder = base / f'工艺合计521组{family}'
    a, b = [read(private_child(base, folder / v / 'audit.json')) for v in 'AB']
    check_hashes(a, route.FILES + ([route.joint.cv.c.OUT] if family == 495 else []))
    require(a['family'] == family, 'Original route family')
    route.counts(a, b)
    return dict(registered=len(route.DATES),
                compared={k: len(a['cases'][k]['series']) for k in RULES})


def cost_coverage(study, base, family):
    folder = private_child(base, base / f'成本幅度525组{family}')
    archive = private_child(base, base / '先决求解495A') if family == 495 else None
    for v in 'AB':
        private_child(base, folder / v / 'audit.json')
    summary = cost.compare(study, base, family, folder, archive)
    plan = read(cost.DESIGN)
    _, _, source_pins = cost.model_receipts(base, family, plan)
    for v in 'AB':
        _, cost_pins = cost.cost_sources(study, v, plan)
        receipt = read(private_child(base, folder / v / 'audit.json'))
        require(receipt['source_sha256'] == {**cost_pins, **source_pins},
                'Signed expense, event and dispatch inputs')
    require(set(summary) == set(RULES) and all(set(summary[k]) == set(cost.CLOCKS) for k in RULES),
            'All expense coverage settings and clocks')
    return {k: {
        clock: dict(registered=summary[k][clock]['n'],
                    fixed_covered_lower=summary[k][clock]['fixed_months_lower'],
                    fixed_covered_upper=summary[k][clock]['fixed_months_upper'])
        for clock in cost.CLOCKS
    } for k in RULES}


def review(study, base, family, *, cost_signed_off=False):
    require(family in FAMILIES and PLAN['families'] == list(FAMILIES) and PLAN['id'] == '531b',
            'Only registered historical families')
    study, base = inherited.private(study), inherited.private(base)
    require(base == (study / read(ore.DESIGN)['receipts']['base']).resolve()
            and base.is_relative_to(study), 'Authorized historical archive')
    source = private_child(base, base / f'同窗检验{family}a')
    stamp = fingerprints(FILES)
    with redirect_stdout(StringIO()):
        panels = dated_baselines(study, base, family)
        prior = predecessor(base, source, family)
        reversed_pairs = inverse_order(base, source, family)
        ore_counts = ore_coverage(study, base, family)
        routes = route_coverage(base, family)
        expenses = cost_coverage(study, base, family) if cost_signed_off else None
    require(stamp == fingerprints(FILES), 'Publication source fingerprints unchanged')
    return dict(id='531b', family=family, panels=panels, preceding_checks=prior,
                inverse_order_524=reversed_pairs, ore_520=ore_counts, route_521=routes,
                cost_525=expenses, sha256_lf=stamp)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--study', type=Path, required=True)
    cli.add_argument('--base', type=Path, required=True)
    cli.add_argument('--family', type=int, choices=FAMILIES, required=True)
    cli.add_argument('--cost-signed-off', action='store_true',
                     help='Read #525 only after independent private sign-off of this family')
    try:
        report = review(**vars(cli.parse_args()))
    except (OSError, ValueError, TypeError, ArithmeticError, LookupError, RuntimeError):
        cli.exit(1, '#531b evidence failed validation. Check the authorized sources locally.\n')
    print(json.dumps(report, sort_keys=True, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
