"""#506b. Post-hoc September stock bridge without counting refinery twice."""
import argparse
from decimal import Decimal as D
from pathlib import Path

from . import delivery_offsite as offsite
from . import delivery_trade as trade
from . import delivery_use as use
from .record import ROOT, VERIFY, digest, fingerprints, mapped, read, require, rows, write_csv, write_json

NAME = 'lc_evidence_delivery_transfer_20261226.json'
DESIGN = ROOT / 'references' / NAME
OUT = VERIFY / NAME
PLAN = read(DESIGN)
PLAN_HASH = 'd27a38ca9302b508521ff64db8d772541003ceca18ead97a566ce5df04edbf3d'
TEST = ROOT / 'tests/test_lc_delivery_transfer.py'
FILES = [Path(__file__), TEST, DESIGN, offsite.DESIGN, offsite.OUT, trade.OUT, use.OUT]
WEIGHTS = D(0), D(1)
HALF = D('.5')
PRIMARY_FIELDS = ('outside_drawdown', 'outside_required_monthly_refinery',
                  'outside_required_weekly_refinery', 'combined_accumulation')


def outside(fields, weight, precision):
    require(0 <= weight <= 1, 'Merchant share is outside the registered range')
    center = D(fields['material_terminal']) + weight * D(fields['trader'])
    half = HALF * precision * (1 + weight)
    return center - half, center + half


def refinery(fields, precision):
    center = D(fields['refinery'])
    half = HALF * precision
    return center - half, center + half


def bridge(h, aug_monthly, sep_monthly, aug_weekly, sep_weekly, weight, precision):
    d = use.subtract
    a = use.add
    aug_w, sep_w = (refinery(w, precision) for w in (aug_weekly, sep_weekly))
    drawdown = d(outside(aug_weekly, weight, precision), outside(sep_weekly, weight, precision))
    required_monthly = d(a(h, d(sep_monthly, aug_monthly)), drawdown)
    required_weekly = d(a(h, d(sep_w, aug_monthly)), drawdown)
    pure_reallocation = d(aug_w, aug_monthly)
    # Cancel the identical August monthly stock before evaluating endpoints.
    combined = d(a(h, d(sep_w, aug_w)), drawdown)
    naive = d(required_weekly, pure_reallocation)
    require(naive[0] <= combined[0] <= combined[1] <= naive[1],
            'Shared August month-end stock did not cancel correctly')
    return dict(outside_drawdown=drawdown, outside_required_monthly_refinery=required_monthly,
                outside_required_weekly_refinery=required_weekly, pure_reallocation=pure_reallocation,
                combined_accumulation=combined)


def full_range(endpoints):
    left, right = endpoints
    require(left.keys() == right.keys(), 'Endpoint metrics differ')
    return {field: (min(left[field][0], right[field][0]), max(left[field][1], right[field][1]))
            for field in left}


def stock_inputs(study):
    panel = offsite.archive_panel(study)
    by_month = [mapped(use.sources(study, v), 'month') for v in ('A', 'B')]
    keys = ('2026-08', '2026-09')
    require(all(by_month[0][t] == by_month[1][t] for t in keys), 'Two stock and production receipts differ')
    old, sep = [by_month[0][t] for t in keys]
    require(sep['i0'] == old['i'], 'August month-end anchor mismatch')
    return sep, panel[offsite.START]['fields'], panel[offsite.END]['fields']


def trade_inputs(study):
    remainders = offsite.september_trade_rows(study)
    target = trade.location(study)
    receipt = read(target / 'calculation_receipt.json')
    name = 'bridge_sensitivity_private.csv'
    data = rows(target / name, receipt['sha256'][name])
    net = {(int(r['precision']), r['both_publishers'] == 'True'):
           (D(r['trade_low_t']), D(r['trade_high_t'])) for r in data if r['month'] == '2026-09'}
    require(set(net) == set(remainders) == offsite.CASES, 'Missing matched trade intervals')
    return net, remainders


def case_fields(sep, aug_w, sep_w, net, remainder, precision):
    aug_m, sep_m = (use.band(sep[k], precision) for k in ('i0', 'i'))
    reported_use, output = (use.band(sep[k], precision) for k in ('use', 'q'))
    h = use.subtract(use.subtract(reported_use, output), net)
    require(use.add(h, use.subtract(sep_m, aug_m)) == remainder, 'Stored September residual differs')
    bands = [bridge(h, aug_m, sep_m, aug_w, sep_w, weight, precision) for weight in WEIGHTS]
    span = full_range(bands)
    middle = bridge(h, aug_m, sep_m, aug_w, sep_w, HALF, precision)
    for k in middle:
        exact_midpoint = tuple((lo+hi)/2 for lo, hi in zip(bands[0][k], bands[1][k], strict=True))
        require(middle[k] == exact_midpoint, 'One fixed weight must give an affine interval at both ends')
    return bands, span, use.subtract(aug_m, refinery(aug_w, precision))


def replay(study):
    sep, aug_w, sep_w = stock_inputs(study)
    net, residual = trade_inputs(study)
    conclusions, private = {}, []
    for key in sorted(net):
        precision, both = key
        bands, span, august_refinery = case_fields(sep, aug_w, sep_w, net[key], residual[key], precision)
        results = dict(august_monthly_minus_weekly=use.classify(august_refinery))
        for field in PRIMARY_FIELDS:
            results[field] = dict(weights_0_and_1=[use.classify(r[field]) for r in bands],
                                  all_fixed_weights=use.classify(span[field]))
        results['unchanged_combined_scope_feasible'] = span['combined_accumulation'][0] <= 0 <= span['combined_accumulation'][1]
        label = f'{precision}x_' + ('both_publishers' if both else 'coarsest')
        conclusions[label] = results
        for weight, intervals in zip((*WEIGHTS, 'envelope'), (*bands, span), strict=True):
            detail = dict(precision=precision, both_publishers=both, weight=weight)
            for field, (low, high) in intervals.items():
                detail.update({field + '_low_t': low, field + '_high_t': high})
            private.append(detail)
    public = dict(id=PLAN['id'], version=PLAN['version'], sha256_lf=fingerprints(FILES),
                  post_hoc=True,
                  september_equal_printed_refinery_levels=(D(sep_w['refinery']) == sep['i'][0]),
                  common_weekly_monthly_inventory_scope_verified=False,
                  observed_august_end_outside_stock=False,
                  conditional_cases=conclusions)
    return public, private


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study', type=Path, required=True)
    parser.add_argument('--write', action='store_true')
    args = parser.parse_args()
    require(digest(DESIGN, True) == PLAN_HASH, 'Post-hoc design changed')
    public, private = replay(args.study)
    target = offsite.area(args.study) / 'transfer_scope_private.csv'
    if args.write:
        write_csv(target, private)
        write_json(OUT, public)
    else:
        require(public == read(OUT), 'Public transfer receipt differs')
        require(rows(target) == [{k: str(v) for k, v in row.items()} for row in private],
                'Private transfer sensitivity table differs')
    print(public['conditional_cases'])


if __name__ == '__main__':
    main()

