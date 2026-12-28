"""#663. Authorized monthly stock and production clocks, with published sign checks."""

from decimal import Decimal as D
from math import log
from pathlib import Path

from . import dispatch_round_inputs as rounding, inventory_vintages as inventory
from .record import ROOT, digest, mapped, months, read, require, rows


SUMMARY = inventory.CAT / 'summary.json'
PARENTS = [inventory.CAT / 'sources.csv', inventory.BASE, inventory.RECEIPT,
           *rounding.FILES, Path(inventory.__file__).resolve(), Path(inventory.weekly.__file__).resolve()]
FILES = list(dict.fromkeys([*PARENTS, SUMMARY, Path(__file__).resolve()]))
PRODUCTION = ('ratio', 'daily', 'trailing3', 'prior3')
COVERAGE = (*PRODUCTION, 'use')
BOOK = read(rounding.signed.BOOK)
DATES = tuple(month for month in months(*BOOK['months']) if month != BOOK['exclude'])


def _catalogue():
    published = read(SUMMARY)
    require(published['sha256_lf'] == {p.relative_to(ROOT).as_posix(): digest(p, lf=True) for p in PARENTS},
            'Published inventory source fingerprints changed')
    return published


def _strict_use(study):
    base = study / 'Agent/公开数据补采_20261227'
    receipt = read(inventory.BASE)['input_sha256_lf']
    selected = []
    for name in ('05_use/prior.csv', '05_use/data.csv'):
        path = base / name
        require(digest(path, lf=True) == receipt[name], 'Signed monthly consumption table changed')
        selected.extend(row for row in rows(path) if row['quality'] == 'strict')
    return {month: D(row['value']) for month, row in mapped(selected, 'date').items()}


def _denominators(q, use, month):
    return dict(ratio=(q[month], 1), daily=(q[month], inventory.days(month)),
                trailing3=inventory.rolling(q, month, 0), prior3=inventory.rolling(q, month, 1),
                use=(use[month], inventory.days(month)) if month in use else None)


def _log_bounds(before, after, before_half, after_half):
    return log((after - after_half) / (before + before_half)), log((after + after_half) / (before - before_half))


def _assemble(plans, stocks, dates, use):
    signed = rounding._assemble(plans, stocks, dates)
    production = {month: rounding._measure(row['reported'], row['actual_half'])
                  for month, row in plans.items() if row['reported']}
    q = {month: actual for month, (actual, _) in production.items()}
    result = {}
    for month, (old_q, old_q_half, q_now, q_half, old_i, old_i_half, i_now, i_half) in signed.items():
        prev = inventory.shift(month)
        signs = dict(tonnes=inventory.sign(i_now - old_i))
        change = {}
        before, after = (_denominators(q, use, date) for date in (prev, month))
        for key, opening in before.items():
            closing = after[key]
            if opening is None or closing is None:
                signs[key] = change[key] = None
                continue
            old_total, old_days = opening
            total, days = closing
            signs[key] = inventory.coverage(old_i, i_now, old_total, total, old_days, days)
            change[key] = log((i_now * days * old_total) / (old_i * old_days * total))
        # The publication checks the most favorable and least favorable displayed endpoints.
        for k in (-1, 1):
            rounded = inventory.coverage(old_i - k*old_i_half, i_now + k*i_half,
                                         old_q + k*old_q_half, q_now - k*q_half,
                                         inventory.days(prev), inventory.days(month))
            require(rounded == signs['daily'], f'Rounded daily coverage differs for {month}')

        lags = [inventory.shift(month, -k) for k in (1, 2, 3, 4)]
        result[month] = dict(
            dlog_i=log(i_now / old_i), dlog_q=log(q_now / old_q),
            dlog_i_bounds=_log_bounds(old_i, i_now, old_i_half, i_half),
            dlog_q_bounds=_log_bounds(old_q, q_now, old_q_half, q_half),
            q_lags=tuple(float(q[t] / old_q) if t in q else None for t in lags),
            q_lag_halves=tuple(float(production[t][1] / old_q) if t in q else None for t in lags),
            q_lag_days=tuple(inventory.days(t) for t in lags),
            dlog_coverage=change, signs=signs,
        )
    return result


def _check(result, published):
    records = [{key: sign for key, sign in row['signs'].items() if sign is not None}
               for row in result.values()]
    for key in ('tonnes', *COVERAGE):
        sample = [r for r in records if key in r]
        stats = dict(n=len(sample), all=inventory.count([r[key] for r in sample]),
                     when_tonnes_up=inventory.count([r[key] for r in sample if r['tonnes'] == 1]))
        require(stats == published['monthly'][key], f'Published monthly aggregate differs for {key}')
    require(inventory.consensus(records) == published['consensus'], 'Published coverage consensus differs')
    keys = ('daily', 'trailing3', 'prior3', 'use')
    contrast = [month for month, r in result.items() if r['signs']['tonnes'] == 1
                and all(r['signs'][key] == -1 for key in keys)]
    require(contrast == ['2025-11'], 'Original rising-tonnage, falling-coverage example differs')


def load(base: Path) -> dict:
    """Return 22 ordered private records from the parent of the delivery workspace.

    Production is signed steel monthly tonnes, including the natural month
    preceding each target. An excluded scoring month remains a valid level.
    Lag quantities divide by the same printed Q[t-1]; displayed half-steps
    use that scale for convenience and are not intervals for the ratios.
    Coverage changes compare stock divided by same-month output, same-month
    daily output, or calendar-day-weighted three-month daily output ending
    in t or t-1. The prior endpoint applies the same lag rule. The separately
    signed consumption denominator is only a diagnostic, with no gap filling.
    """
    study = Path(base).parent
    published = _catalogue()
    a, b = (rounding.signed.sources(study, edition) for edition in ('A', 'B'))
    require(a == b and len(DATES) == 22, 'Original full calendar and signed editions agree')
    result = _assemble(*a, DATES, _strict_use(study))
    _check(result, published)
    return result
