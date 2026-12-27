"""Audit when adjacent inventory comparisons can share an excluded physical tonnage."""

import argparse
from dataclasses import dataclass
from fractions import Fraction
import json
from math import exp, log
from pathlib import Path

from . import delivery_vintage as vintage, emp_market_data as market, live_plan
from .record import ROOT, mapped, months, read, require, rows


BOOK = ROOT / 'references/lc_evidence_delivery_book_20261226.json'
FILES = [*vintage.FILES, vintage.OUT, *market.FILES, market.OUT, *live_plan.FILES, live_plan.OUT,
         BOOK, Path(__file__).resolve()]
STOCK = '冶炼厂月库存.csv'
PRODUCTION = '碳酸锂产量与排产.csv'
OUTSIDE = '外采矿盐厂月库存.csv'
WEEKLY = '分环节碳酸锂周库存.csv'
TOL = 1.e-11


@dataclass(frozen=True)
class Endpoint:
    """The total and protected cap are externally mapped tonnes on one survey boundary."""

    physical: Fraction
    protected: Fraction
    survey_lower: Fraction
    survey_upper: Fraction


@dataclass(frozen=True)
class Month:
    opening: Endpoint
    closing: Endpoint
    survey_change: Fraction


def as_tonnes(value):
    """Interpret an explicitly supplied decimal, integer or exact ratio in tonnes."""
    require(not isinstance(value, bool), 'Numeric tonnes required')
    return Fraction(str(value))


def endpoint(physical, protected, survey_lower, survey_upper):
    p, r, lo, hi = map(as_tonnes, (physical, protected, survey_lower, survey_upper))
    require(0 <= r <= p and 0 <= lo <= hi, 'Protected tonnes within physical tonnes and ordered survey bounds')
    return Endpoint(p, r, lo, hi)


def calendar_number(month):
    year, period = map(int, month.split('-'))
    require(1 <= period <= 12 and month == f'{year:04}-{period:02}', 'Original natural month')
    return year*12 + period


def range_for(point, levels):
    if levels:
        return max(0, point.physical-point.survey_upper), min(point.protected, point.physical-point.survey_lower)
    return 0, point.protected


def intersect(a, b):
    return max(a[0], b[0]), min(a[1], b[1])


def feasible(rows, *, levels, shared_physical):
    previous = None
    prior = None
    for row in rows:
        if shared_physical and prior is not None and prior.physical != row.opening.physical:
            return False
        incoming = range_for(row.opening, levels)
        if previous is not None:
            incoming = intersect(previous, incoming)
        if incoming[0] > incoming[1]:
            return False
        change = row.closing.physical-row.opening.physical-as_tonnes(row.survey_change)
        previous = intersect((incoming[0]+change, incoming[1]+change), range_for(row.closing, levels))
        if previous[0] > previous[1]:
            return False
        prior = row.closing
    return True


def assess(rows_by_month, shared_openings):
    """Compare fixed tonne mappings, joining only externally authenticated boundaries.

    `shared_openings` names later target months whose opening is comparable to the
    preceding closing by clock, grade, location, survey frame and units. Do not
    derive that set from feasibility or from shared model percentages.
    """
    dates = tuple(rows_by_month)
    times = tuple(map(calendar_number, dates))
    require(dates and all(a < b for a, b in zip(times, times[1:])), 'Chronological unique targets')
    adjacent = {d for d, a, b in zip(dates[1:], times[:-1], times[1:], strict=True) if b == a+1}
    shared = set(shared_openings)
    require(shared <= adjacent, 'Join adjacent certified boundaries only')
    starts = [i for i,d in enumerate(dates) if d not in shared]
    all_rows = [rows_by_month[key] for key in dates]
    for row in all_rows:
        for p in (row.opening, row.closing):
            require(endpoint(p.physical, p.protected, p.survey_lower, p.survey_upper) == p,
                    'Validated physical and survey endpoints')
        change = as_tonnes(row.survey_change)
        require(row.closing.survey_lower-row.opening.survey_upper <= change <=
                row.closing.survey_upper-row.opening.survey_lower, 'Stock levels and survey change must agree')
    spells = [all_rows[a:b] for a,b in zip(starts, starts[1:]+[len(dates)], strict=True)]
    result = dict(months=len(dates), natural_seams=len(adjacent), certified_seams=len(shared), spells=len(spells))
    for name, levels, physical in (
        ('change_only', False, False),
        ('change_and_endpoint_levels', True, False),
        ('also_same_physical_total', True, True),
    ):
        joined = [feasible(rows, levels=levels, shared_physical=physical) for rows in spells]
        result[name] = dict(independent_months=sum(feasible([r], levels=levels, shared_physical=False)
                                                   for r in all_rows),
                            complete_spells=sum(joined), all_spells=int(all(joined)))
    return result


def matched_observations(study, edition):
    """Signed #571 source observations. Absolute tonnes stay with the local caller."""
    market_file = study / '真实校准_20261225' / ('市场'+edition) / 'monthly.csv'
    plan_file = study / '实据校核_20261225' / ('排产'+edition) / 'issues.csv'
    stock = mapped(rows(market_file, read(market.OUT)['local_sha256']['monthly.csv']), 'month')
    plan = mapped(rows(plan_file, read(live_plan.OUT)['local_sha256']['issues.csv']), 'target')
    book = read(BOOK)
    seq = months('2024-07', book['months'][1])
    previous = dict(zip(seq[1:], seq))
    out = {}
    for d in months(*book['months']):
        if d == book['exclude']:
            continue
        p = previous[d]
        old, new = stock[p], stock[d]
        q0, q1 = map(as_tonnes, (plan[d]['prior'], plan[d]['reported']))
        require(plan[d]['forecast'] == plan[p]['release'] and
                plan[d]['plan_source'] == plan[p]['report_source'] and q0 == as_tonnes(plan[p]['reported']),
                'Same prior-output bulletin and tonne amount')
        s0, s1 = map(as_tonnes, (old['mysteel'], new['mysteel']))
        require(min(q0, q1, s0, s1)>0 and old['stock_url'] and new['stock_url'] and
                old['stock_sha256'] and new['stock_sha256'], 'Complete signed observed tonnes')
        change = log(float(s1/s0))
        output_growth = log(float(q1/q0))
        # This is the #572 steel survey transformation, not a conversion of a model tree.
        cover = float(s1/q1)
        closing = exp(output_growth)*cover
        require(abs(closing*(1-exp(-change))-float((s1-s0)/q0)) <= TOL,
                'Normalized change recovers the same observed tonne difference')
        out[d] = (p, s0, s1, q0, q1, old['stock_url'], new['stock_url'])
    return out


def availability(study):
    study = Path(study).resolve()
    require(not study.is_relative_to(ROOT), 'Use the authorized study archive')
    a,b = [matched_observations(study, v) for v in 'AB']
    require(a==b and len(a)==22, 'Original matched A/B steel observation window')
    consecutive = []
    for (d,u),(next_month,v) in zip(a.items(), list(a.items())[1:]):
        if v[0] != d:
            continue
        require((u[2],u[4],u[6]) == (v[1],v[3],v[5]), 'Observed boundary stock, output and source carry')
        consecutive.append(next_month)
    require(len(consecutive)==20, 'Two unchanged natural observation spells')
    copies = [study/'数据归档_20261226'/('归档'+v) for v in 'AB']
    checked = [vintage.verify(p) for p in copies]
    require(checked[0]==checked[1], 'Identical signed extended archive editions')
    panels = {}
    for file, field in ((STOCK,'统计月'),(PRODUCTION,'统计月'),(OUTSIDE,'统计月'),(WEEKLY,'统计日')):
        x,y = [rows(p/'10_surveys'/file) for p in copies]
        require(x==y and len({r[field] for r in x})==len(x), 'Identical dated source series')
        panels[file] = x
    salts = panels[OUTSIDE]
    columns = ('合计万吨', '在厂万吨', '在途万吨')
    comparable = [[as_tonnes(row[k]) for k in columns] for row in salts if all(row[k] for k in columns)]
    weekly = [tuple(as_tonnes(row[k]) for k in ('合计吨', '锂盐厂吨', '贸易商吨', '材料厂及终端吨', '分项加总差吨'))
              for row in panels[WEEKLY]]
    require(all(total-salt-trade-end == gap for total,salt,trade,end,gap in weekly),
            'Reconcile signed split against reported total gap')
    return dict(
        steel_571=dict(targets=len(a), natural_spells=len(a)-len(consecutive),
                       shared_observed_stock_and_output_seams=len(consecutive),
                       producer_roster_certified_seams=0, ownership_batch_certified_seams=0,
                       model_to_survey_physical_tonnes='unidentified'),
        signed_extension={k:len(v) for k,v in panels.items()},
        outside_mine_scope=dict(distinct_reported_sample_sizes=len({r['样本家数'] for r in salts}),
                                comparable_in_stock_and_transit=len(comparable),
                                exact_split=sum(total == onsite+transit for total,onsite,transit in comparable)),
        weekly_stages=dict(exact_split=sum(gap == 0 for _,_,_,_,gap in weekly)),
    )


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study', required=True, type=Path)
    args = parser.parse_args()
    print(json.dumps(availability(args.study), ensure_ascii=False, indent=2, allow_nan=False))
