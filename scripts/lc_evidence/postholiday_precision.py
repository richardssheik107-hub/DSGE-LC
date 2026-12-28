"""Resolution of survey levels, including a shared base printed in whole wan tonnes."""
import argparse
from math import log
from pathlib import Path
import re

import numpy as np

from . import postholiday as ph
from .record import ROOT, digest, months, read, require, write_json

sr = ph.sr
WINDOW = ['2025-04', '2025-05', '2025-06']


def inferred_bases(april, june, may_rate, june_rate):
    """Marginal bounds if the rate refers to the same actuals across releases."""
    return [(april[0]*(1+may_rate[0]), april[1]*(1+may_rate[1])),
            (june[0]/(1+june_rate[1]), june[1]/(1+june_rate[0]))]


def precision(dates, prices, levels):
    coefficients = {}
    for m, v in zip(dates, prices-prices.mean(), strict=True):
        for t, sign in [(m, 1), (ph.prev(m), -1)]:
            coefficients[t] = coefficients.get(t, 0.)+sign*v*100/len(prices)
    total = np.zeros(2)
    for t, coeff in coefficients.items():
        total += sorted(coeff*log(value/sr.days(t)) for value in levels[t])
    return list(map(float, total))


def run(study, cache):
    plans, market = sr.signed.sources(study, 'A')
    require((plans, market) == sr.signed.sources(study, 'B'), 'Signed sources differ')
    base = read(ph.CAT/'summary.json')
    ph.check(base)
    events, surveys, _, _ = ph.ledger()
    dates = np.array([m for m in months('2024-08', '2026-06') if m != '2025-04'])
    masks, _ = ph.subsets(dates, events, np.array(['expanded' in plans[m]['flags'] for m in dates]))
    prices = np.array([100*float(market[t]['dp']) for t in dates])
    amounts = {m: float(p['reported']) for m, p in plans.items() if p['reported']}
    levels = {m: [v-float(plans[m]['actual_half']), v+float(plans[m]['actual_half'])]
              for m, v in amounts.items()}
    for m in dates:
        q = plans[m]
        require(float(q['prior']) == amounts[ph.prev(m)] and
                float(q['prior_half']) == float(plans[ph.prev(m)]['actual_half']), 'Shared base')
    rates = {}
    for m in WINDOW:
        k = 'lc'+m.replace('-', '')
        f = cache/'sources'/(k+'.html')
        r = surveys[k]
        require(r['url'] == plans[m]['report_source'] and r['published'] == plans[m]['release']
                and digest(f) == r['sha256'], 'Unverified release '+k)
        matches = re.findall(r'碳酸锂调研产量为([0-9.]+)万吨，环比(上涨|下降)([0-9.]+)%',
                             sr.extract({k: f}, k))
        require(len(matches) == 1, 'Unique published level and change')
        value, label, rate = matches[0]
        def half(x):
            return .5*10**(-len(x.partition('.')[2]))
        require(abs(float(value)*10000-amounts[m]) < 1.e-8 and
                half(value)*10000 == float(plans[m]['actual_half']), 'Displayed precision')
        signed = (1 if label == '上涨' else -1)*float(rate)
        rates[m] = [(signed+sign*half(rate))/100 for sign in (-1, 1)]
    apr, may, jun = WINDOW
    bands = inferred_bases(levels[apr], levels[jun], rates[may], rates[jun])
    bands = [(max(lower, levels[may][0]), min(upper, levels[may][1])) for lower, upper in bands]
    require(all(x <= y for x, y in bands), 'Compatible with printed level separately')
    gap = max(x for x, _ in bands)-min(y for _, y in bands)
    result = dict(month=may, sources=['lc'+m.replace('-', '') for m in WINDOW],
                  common_base_possible=gap <= 0, minimum_gap_tonnes=round(max(gap, 0.), 2),
                  survey_sha256_lf=digest(sr.SCHEDULE, True),
                  core_sha256_lf=digest(ph.CAT/'summary.json', True), samples={})
    qd = np.array([100*log((amounts[m]/sr.days(m))/(amounts[ph.prev(m)]/sr.days(ph.prev(m))))
                   for m in dates])
    for name in ['non_q1', 'no_repair', 'regular', 'no_aug']:
        mask = masks[name]
        def bounds(overrides):
            return precision(dates[mask], prices[mask], {**levels, **overrides})
        point = ph.cov(prices[mask], qd[mask])
        np.testing.assert_allclose(point, base['samples'][name]['daily']['total'], atol=1.e-8)
        other = mask & (dates != may) & (dates != jun)
        result['samples'][name] = dict(point=point, level_only=bounds({}),
                                      fixed_printed_may=bounds({may: [amounts[may]]*2}),
                                      may_rate_outer=bounds({may: bands[0]}),
                                      june_rate_outer=bounds({may: bands[1]}),
                                      without_either_endpoint=dict(n=int(other.sum()),
                                                                   total=ph.cov(prices[other], qd[other])))
    return result


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ('study', 'cache', 'out'):
        cli.add_argument('--'+k, required=True, type=Path)
    args = cli.parse_args()
    require(ROOT not in args.out.resolve().parents and not args.out.exists(), 'New private output only')
    write_json(args.out, run(args.study, args.cache))
