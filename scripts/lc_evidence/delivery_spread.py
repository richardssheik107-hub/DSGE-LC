"""#499b. Recalculate the prewritten, retrospective cost-spread sensitivity."""

import argparse
from collections import Counter
from datetime import date, timedelta
from decimal import Decimal
from fractions import Fraction
import json
from pathlib import Path

from . import delivery_route as route
from .record import ROOT, VERIFY, check_hashes, digest, fingerprints, mapped, read, require, rows, write_json


REG = ROOT / 'references/lc_evidence_delivery_spread_20261226.json'
OUT = VERIFY / REG.name
COST = VERIFY / 'lc_evidence_emp_steel_cost_20261225.json'
FILES = [REG, COST, route.OUT, *route.FILES]
PLAN = read(REG)
ROUTES = ('辉石来源', '云母来源')


def compare(first, second, half_width=0):
    difference = second - first
    return (difference > half_width) - (difference < -half_width)


def grade(sign, reference):
    return {-1: 'opposite', 0: 'indeterminate', 1: 'same'}[sign * reference]


def source_pairs(study, version):
    archive = study / route.clock.ARCHIVE / ('归档' + version)
    route.vintage.verify(archive)
    clocks = route.clock.inputs(study, version)
    late = study / '真实校准_20261225'
    source = late / ('钢联成本' + version) / 'quotes.csv'
    quotes = mapped(rows(source, read(COST)['local_sha256']['quotes.csv']), 'source')
    login = {(x['来源'], x['指标']): Decimal(x['数值']) for x in rows(
        archive / 'login_review/登录正文数值.csv') if x['数据表'] == '分工艺即期成本利润'}
    hc_path = late / ('工艺延后' + version) / 'hc_secondary.csv'
    hc = rows(hc_path, read(route.LATE)['local_sha256']['hc_secondary.csv'])
    levels = {x['month']: (int(x['sc_t']), int(x['mica_t'])) for x in hc}
    pairs = {}
    for tier, folder in zip(route.TIERS, ('baseline/08_surveys', '10_surveys'), strict=True):
        table = rows(archive / folder / route.PAIR_FILE)
        dates = route.paired_costs(table, clocks)
        pairs[tier] = {}
        for row in table:
            day = date.fromisoformat(row['统计日'])
            if not dates[day]['body']:
                continue
            costs, profits = [], []
            for key, key_label in [('cost', '成本元每吨'), ('profit', '利润元每吨')]:
                fields = []
                for name in ROUTES:
                    item = quotes[row[name]]
                    level = Decimal(item[key])
                    reviewed = login.get((row[name], key_label), level)
                    require(reviewed == level, 'Verified survey levels must match')
                    revised_half = Fraction(10) ** reviewed.as_tuple().exponent / 2
                    fields.append((Fraction(level), max(revised_half, Fraction(item[key + '_half']))))
                (costs if key == 'cost' else profits).extend(fields)
            require(tuple(x[0] for x in costs) == dates[day]['cost'], 'Paired and article-level costs')
            pairs[tier][day] = dict(date_info=dates[day], costs=costs, profits=profits)
    return pairs, levels


def sensitivity(pairs, levels, base):
    ratio_intervals, common_price, inverse_profit = [], 0, 0
    for item in pairs.values():
        (sc, sc_half), (mica, mica_half) = item['costs']
        (sc_profit, sc_profit_half), (mica_profit, mica_profit_half) = item['profits']
        require(min(sc-sc_half, mica-mica_half) > 0, 'Positive cost intervals')
        ratio_intervals.append(((sc-sc_half)/(mica+mica_half), (sc+sc_half)/(mica-mica_half)))
        cost_gap, profit_gap = sc-mica, sc_profit-mica_profit
        common_price += abs(cost_gap + profit_gap) <= sc_half+mica_half+sc_profit_half+mica_profit_half
        inverse_profit += cost_gap * profit_gap < 0

    outcomes = {}
    for month in route.PROTOCOL['targets']:
        cutoff = date.fromisoformat(month + '-01')
        prior = route.previous_month(cutoff)
        selected = sorted(day for day, item in pairs.items() if day.isoformat()[:7] == prior
                          and item['date_info']['available'] < cutoff)[-2:]
        eligible = len(selected) == 2 and selected[1]-selected[0] == timedelta(days=7)
        require(eligible == (month in base['eligible']), 'Original window must be preserved')
        if not eligible or month not in levels or prior not in levels:
            outcomes[month] = 'missing_cost' if not eligible else 'missing_output'
            continue
        older, newer = (pairs[day]['costs'] for day in selected)
        cost_half = sum(x[1] for x in (*older, *newer))
        spread = compare(older[0][0]-older[1][0], newer[0][0]-newer[1][0], cost_half)
        ratio = route.direction(tuple(x[0] for x in older), tuple(x[0] for x in newer))
        output = route.direction(levels[prior], levels[month])
        outcomes[month] = dict(spread_to_ratio=grade(spread, ratio), spread_to_output=grade(spread, output),
                               ratio_to_output=grade(ratio, output))
    scored = [value for value in outcomes.values() if isinstance(value, dict)]
    require([month for month, value in outcomes.items() if isinstance(value, dict)] == base['scored'],
            'Original target coverage must be preserved')
    parent_counts = Counter(x['ratio_to_output'] for x in scored)
    require(parent_counts == Counter(dict(same=base['counts']['same'], opposite=base['counts']['opposite'],
                                           indeterminate=base['counts']['flat'])), 'Original ratio scoring')
    return dict(dual_body_dates=len(pairs), same_sale_price_compatible=common_price,
                opposite_cost_and_profit_differences=inverse_profit,
                fixed_cost_ratio_compatible=max(row[0] for row in ratio_intervals) <= min(row[1] for row in ratio_intervals),
                spread_to_output=dict(Counter(value['spread_to_output'] for value in scored)), months=outcomes)


def verify(receipt):
    check_hashes(receipt, FILES)
    require(receipt['id'] == PLAN['id'] and receipt['version'] == PLAN['version']
            and receipt['private_protocol_sha256'] == PLAN['private_protocol_sha256']
            and receipt['archives_compared'] == ['A', 'B'] and set(receipt['tiers']) == set(route.TIERS),
            'Design and private protocol')
    parent = route.verify(read(route.OUT))['result']
    for name, result in receipt['tiers'].items():
        scored = [v for v in result['months'].values() if isinstance(v, dict)]
        require(list(result['months']) == route.PROTOCOL['targets']
                and len(scored) == len(parent['tiers'][name]['scored'])
                and 0 <= result['same_sale_price_compatible'] <= result['dual_body_dates']
                and 0 <= result['opposite_cost_and_profit_differences'] <= result['dual_body_dates']
                and result['dual_body_dates'] == parent['dual_body_dates'][name]
                and result['spread_to_output'] == dict(Counter(x['spread_to_output'] for x in scored)),
                'Aggregate scope')
    return receipt


def run(study, plan_path):
    require(digest(plan_path) == PLAN['private_protocol_sha256'], 'Private protocol mismatch')
    parent = route.verify(read(route.OUT))['result']['tiers']
    audit = []
    for version in ('A', 'B'):
        pairs, levels = source_pairs(study, version)
        audit.append({tier: sensitivity(pairs[tier], levels, parent[tier]) for tier in route.TIERS})
    require(audit[0] == audit[1], 'Archive results differ')
    return verify(dict(id=PLAN['id'], version=PLAN['version'], sha256_lf=fingerprints(FILES),
                       private_protocol_sha256=PLAN['private_protocol_sha256'],
                       archives_compared=['A', 'B'], tiers=audit[0]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study', type=Path)
    parser.add_argument('--plan', type=Path, help='The privately recorded assessment protocol.')
    parser.add_argument('--write-public', action='store_true')
    args = parser.parse_args()
    require((args.study is None) == (args.plan is None) and (not args.write_public or args.study),
            'Local replay needs both study folder and private protocol')
    if args.study:
        result = run(args.study, args.plan)
        if args.write_public:
            write_json(OUT, result)
        elif OUT.exists():
            require(result == verify(read(OUT)), 'Local replay differs')
    else:
        result = verify(read(OUT))
    print(json.dumps(result['tiers'], ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
