"""#685. Consecutive signed steel bulletins on the original target roster."""

from pathlib import Path

import numpy as np

from . import live_tree as _factory
from . import (delivery_news_timing as timing, dispatch_round_inputs as rounding,
               inventory_vintages as calendar)
from .record import ROOT, months, read, require


FIELDS = ('prev_q', 'q', 'current_plan', 'next_plan', 'days', 'next_days', 'early', 'safe', 'regular')
FILES = list(dict.fromkeys([*timing.FILES, *rounding.FILES, Path(calendar.__file__).resolve(),
                            Path(__file__).resolve()]))


def _shared(first, second):
    reported = rounding._measure(first['reported'], first['actual_half'])
    prior = rounding._measure(second['prior'], second['prior_half'])
    require(first['report_source'] and first['report_source'] == second['plan_source']
            and first['release'] == second['forecast'] and reported == prior,
            'Consecutive bulletin must repeat the same source, tonnes and display precision')
    return reported[0]


def _assemble(issues, clock, days):
    require(tuple(clock) == tuple(days), 'Same ordered calendar of steel bulletins')
    records = []
    for target in days:
        prior, following = (calendar.shift(target, k) for k in (-1, 1))
        previous, current, upcoming = (issues[m] for m in (prior, target, following))
        require(current['target'] == target and upcoming['target'] == following,
                'Use consecutive natural months')
        endpoint = clock[target]
        forecast, next_forecast = (timing.day(x['forecast']) for x in (current, upcoming))
        require(current['direct'] == '1' and upcoming['direct'] == '1'
                and forecast < next_forecast and forecast.isoformat()[:7] in (prior, target)
                and next_forecast.isoformat()[:7] in (target, following)
                and forecast == endpoint['printed']['target_announcement']
                and next_forecast == endpoint['printed']['realized_steel'],
                'Strictly ordered, same-source published plan and next bulletin')
        prev_q, q = _shared(previous, current), _shared(current, upcoming)
        plan, next_plan = (rounding._measure(x['planned'], x['plan_half'])[0] for x in (current, upcoming))
        verified = endpoint['safe']['target_announcement']
        require(verified is None or forecast <= verified, 'Conservative evidence cannot precede printed release')

        regular = True
        for month, issue in ((target, current), (following, upcoming)):
            expanded = month in calendar.EXPAND
            require(expanded == ('expanded' in issue['flags'].split('|')),
                    'Explicit survey expansion flags')
            regular &= not expanded
        records.append((float(prev_q), float(q), float(plan), float(next_plan),
                        calendar.days(target), calendar.days(following), forecast.isoformat()[:7] == prior,
                        timing.classify(verified, next_forecast) == 'before', regular))
    result = {key: np.asarray(values, dtype=dtype) for key, dtype, values in
              zip(FIELDS, (float,)*4 + (int,)*2 + (bool,)*3, zip(*records, strict=True), strict=True)}
    require(all(np.isfinite(result[key]).all() and (result[key] > 0).all() for key in FIELDS[:4]),
            'Positive finite tonnes as returned to the caller')
    return result


def load(study, edition, days):
    """Read one approved edition and return ordered level, calendar and flag arrays.

    The target bulletin gives previous production and current planned tonnes.
    The next bulletin gives current production and the following month's
    planned tonnes. `early` uses the printed date before production month;
    `safe` uses conservative evidence for the target bulletin strictly before
    the following bulletin's printed day. `regular` excludes either endpoint
    at the two documented production expansions. Missing clock proof is false.
    """
    study, days = Path(study).resolve(), tuple(days)
    book = read(rounding.signed.BOOK)
    roster = tuple(d for d in months(*book['months']) if d != book['exclude'])
    require(edition in ('A', 'B') and not study.is_relative_to(ROOT)
            and days == roster == timing.memory.DATES and len(days) == 22,
            'Signed edition and original authorized 22-target calendar')
    issues, _ = rounding.signed.sources(study, edition)
    clock = timing.series(study, edition)
    return _assemble(issues, clock, days)
