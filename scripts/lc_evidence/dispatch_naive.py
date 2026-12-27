"""Dated, non-fitted factory-stock benchmarks on the original 22 steel targets."""

import argparse
from calendar import monthrange
from collections import Counter
from dataclasses import dataclass
from datetime import date
import json
from math import exp, isclose, isfinite, sqrt
from pathlib import Path

from .record import ROOT, digest, finish, fingerprints, mapped, private_directory, read, require, rows


DEST = ROOT/'local/dispatch_20261227/naive'
EPS = 1.e-10
CLOCKS = {'announcement_printed': ('announcement', False),
          'announcement_guarded': ('announcement', True),
          'rank10_printed': ('rank10', False),
          'rank10_guarded': ('rank10', True)}
LAGS = ('fixed_lag1', 'latest_known')
METHODS = ('flat', 'plan_constant', 'prior_constant', 'plan_daily', 'prior_daily')
LEDGERS = tuple(f'{key}_{lag}' for key in CLOCKS for lag in LAGS)+('lag1_hindsight',)


@dataclass(frozen=True)
class Cell:
    value: float
    shown: str
    source: str
    safe: date | None = None

    def day(self, guarded):
        return self.safe if guarded else date.fromisoformat(self.shown[:10])


def offset(month, move):
    y, m = map(int, month.split('-'))
    y, m = divmod(12*y+m-1+move, 12)
    return f'{y:04d}-{m+1:02d}'


def days(month):
    return monthrange(*map(int, month.split('-')))[1]


def age(target, prior):
    y, m = map(int, target.split('-'))
    p, q = map(int, prior.split('-'))
    return (y-p)*12+m-q


def safe_from_archive(archive, source, shown, period, *, planned_for=''):
    if source not in archive:
        return None
    r = archive[source]
    if (r['shown'], r['period'], r['plan_month'], r['screened']) != (shown, period, planned_for, '1'):
        return None
    bound = date.fromisoformat(r['safe_day'])
    require(bound >= date.fromisoformat(shown[:10]), 'Independently audited disclosure bound')
    return bound


def later_if_known(*bounds):
    valid = [b for b in bounds if b is not None]
    return max(valid) if valid else None


def signed_inputs(study, edition):
    from . import delivery_clock_shift as timing, delivery_market as market

    book = market.b
    targets = tuple(book.DATES)
    require(len(targets) == 22, 'Original 22 scored target dates')

    def certified(key, folder, name, field):
        file = study/folder/name
        receipt = read(book.level.PIN[key])
        return mapped(rows(file, receipt['local_sha256'][name]), field), digest(file)

    issues, issue_hash = certified('live_plan', '实据校核_20261225/排产'+edition, 'issues.csv', 'target')
    prices, market_hash = certified('emp_market', '真实校准_20261225/市场'+edition, 'monthly.csv', 'month')
    archive = timing.clk.inputs(study, edition)
    flagged = {k: date.fromisoformat(v[:10]) for k, v in timing.production_days(study, issues).items()}
    registries = [
        (read(timing.se.pc.REF)['monthly'], '排产时点_20261220/库存口径/原件'),
        (read(timing.se.REG)['monthly'], '改期与市场_20261225/调查扩展A/原件'),
        (read(timing.sf.REG)['monthly'], '改期与市场_20261225/调查延续A/原件'),
    ]
    def publication(value, shown, url, period, next_month):
        bound = safe_from_archive(archive, url, shown, period, planned_for=next_month)
        return Cell(float(value), shown, url, later_if_known(bound, flagged.get(url)))

    stock = {}
    for month, row in prices.items():
        if not row['mysteel']:
            continue
        url, shown = row['stock_url'], row['published']
        bound = safe_from_archive(archive, url, shown, month)
        matched = [(r, folder) for r, folder in registries if month in r and r[month]['url'] == url
                   and r[month]['sha256'] == row['stock_sha256']]
        if matched:
            original = timing.older_stock_day(study, dict(month=month, source=url, published=shown), prices, matched)
            bound = later_if_known(bound, date.fromisoformat(original))
        stock[month] = Cell(float(row['mysteel']), shown, url, bound)

    first = min(issues)
    prior = offset(first, -1)
    q = {prior: publication(issues[first]['prior'], issues[first]['forecast'],
                            issues[first]['plan_source'], prior, first)}
    plans = {}
    for month in sorted(m for m in issues if m <= targets[-1]):
        r = issues[month]
        before = offset(month, -1)
        supplied = publication(r['prior'], r['forecast'], r['plan_source'], before, month)
        require(q[before] == supplied and r['direct'] == '1',
                'Previous actual and target plan share the same signed publication')
        plans[month] = publication(r['planned'], r['forecast'], r['plan_source'], before, month)
        q[month] = publication(r['reported'], r['release'], r['report_source'], month, offset(month, 1))
    require(all(isfinite(cell.value) and cell.value > 0. for cells in (stock, q, plans) for cell in cells.values()),
            'Positive signed steel stock, actual output and plans')

    panel = market.panel(study, edition)
    rank10 = {}
    for d in targets:
        p = offset(d, -1)
        rank10[d] = date.fromisoformat(prices[d]['day'])
        require(prices[d]['rank'] == '10' and plans[d].day(False) < rank10[d]
                and all(v.day(False) > rank10[d] for v in (stock[d], q[d])),
                'Announcement precedes price check; the target outcomes arrive later')
        observed = panel[d]
        for value, check in ((q[d].value/q[p].value, exp(observed['steel'])),
                             (stock[d].value/stock[p].value, exp(observed['stock'])),
                             (plans[d].value/q[p].value, exp(observed['g']))):
            require(isclose(value, check, rel_tol=0., abs_tol=EPS),
                    'Use the original signed steel production, stock and plan definitions')
    files = [Path(__file__).resolve(), *timing.FILES]
    clock_receipt = study/timing.clk.ARCHIVE/('披露时点'+edition)/timing.clk.TABLE
    return targets, (q, stock, plans, rank10), dict(issues=issue_hash, market=market_hash,
                                                 clocks=digest(clock_receipt)), files


def exit_inputs(q, stock, month):
    p = offset(month, -1)
    if month in q and month in stock and p in stock:
        return q[month], stock[p], stock[month]
    return None


def eligible(pieces, cutoff, guarded, issue):
    # Same issue's prior actual is known with the plan. Other same-day releases are excluded.
    q, opening, closing = pieces
    release, start, end = (v.day(guarded) for v in pieces)
    return (release is not None and start is not None and end is not None and
            (release < cutoff or (release == cutoff and (q.source, q.shown) == (issue.source, issue.shown)))
            and start < cutoff and end < cutoff)


def one_date(month, inputs):
    q, stock, plans, rank10 = inputs
    p = offset(month, -1)
    issue, previous = plans[month], q[p]
    require((issue.source, issue.shown, issue.safe) == (previous.source, previous.shown, previous.safe),
            'Two known values are printed together')
    reference = previous.value
    actual = (stock[month].value-stock[p].value)/reference
    candidates = {s: pieces for s in sorted(q, reverse=True) if s < month
                  and (pieces := exit_inputs(q, stock, s)) is not None}
    result = {}

    def choice(label, donor, cutoff, guarded, status):
        row = dict(ledger=label, month=month, cutoff=str(cutoff) if cutoff else None,
                   confirmed_clock=guarded, status=status, actual=actual, donor=donor, lag=None,
                   plan=issue.value, prior_output=reference, net_exit=None, day_scale=None,
                   donor_output_shown=None, donor_output_safe_day=None, donor_open_stock_shown=None,
                   donor_open_stock_safe_day=None, donor_end_stock_shown=None, donor_end_stock_safe_day=None,
                   **dict.fromkeys(METHODS))
        if donor is not None:
            production, opening, closing = candidates[donor]
            residual = production.value+opening.value-closing.value
            factor = days(month)/days(donor)
            row.update(lag=age(month, donor), net_exit=residual, day_scale=factor,
                       donor_output_shown=production.shown, donor_output_safe_day=iso(production.safe),
                       donor_open_stock_shown=opening.shown, donor_open_stock_safe_day=iso(opening.safe),
                       donor_end_stock_shown=closing.shown, donor_end_stock_safe_day=iso(closing.safe),
                       flat=0., plan_constant=(issue.value-residual)/reference,
                       prior_constant=(reference-residual)/reference,
                       plan_daily=(issue.value-factor*residual)/reference,
                       prior_daily=(reference-factor*residual)/reference)
        result[label] = row

    for label, (clock, guarded) in CLOCKS.items():
        cutoff = issue.day(False) if clock == 'announcement' else rank10[month]
        plan_day = issue.day(guarded)
        plan_available = (plan_day is not None and
                          (plan_day <= cutoff if clock == 'announcement' else plan_day < cutoff))
        available = [s for s, flow in candidates.items() if eligible(flow, cutoff, guarded, issue)]
        for lag, candidate in [('fixed_lag1', p if p in available else None),
                               ('latest_known', next(iter(available), None))]:
            donor = candidate if plan_available else None
            status = ('accepted' if donor else 'plan_clock_unavailable' if not plan_available
                      else 'historical_exit_unavailable')
            choice(f'{label}_{lag}', donor, cutoff, guarded, status)
    choice('lag1_hindsight', p if p in candidates else None, None, None,
           'retrospective' if p in candidates else 'historical_exit_unavailable')
    return result


def iso(value):
    return value.isoformat() if value is not None else None


def direction(x):
    return (x > EPS)-(x < -EPS)


def loss(rows_):
    if not rows_:
        return None
    n = len(rows_)
    out = {}
    for name in METHODS:
        errors = [row[name]-row['actual'] for row in rows_]
        wins = sum(abs(e)+EPS < abs(row['actual']) for e, row in zip(errors, rows_, strict=True))
        loses = sum(abs(e) > abs(row['actual'])+EPS for e, row in zip(errors, rows_, strict=True))
        out[name] = dict(rmse=sqrt(sum(e*e for e in errors)/n), mae=sum(map(abs, errors))/n,
                         direction_matches=sum(direction(row[name]) == direction(row['actual']) for row in rows_),
                         beats_flat=wins, loses_flat=loses, ties_flat=n-wins-loses)
    return out


def replay(targets, inputs):
    require(len(targets) == len(set(targets)) and all(d in inputs[2] for d in targets), 'Registered unique targets')
    by_date = {d: one_date(d, inputs) for d in targets}
    summaries = {}
    for name in LEDGERS:
        entries = [by_date[d][name] for d in targets]
        accepted = [row for row in entries if row['donor'] is not None]
        summaries[name] = dict(targets=len(entries), available=len(accepted),
                               status=dict(Counter(row['status'] for row in entries)),
                               lags={str(k): v for k, v in sorted(Counter(row['lag'] for row in accepted).items())},
                               performance=loss(accepted))
    co = ('announcement_printed_latest_known', 'rank10_printed_latest_known', 'lag1_hindsight')
    common = [d for d in targets if all(by_date[d][key]['donor'] is not None for key in co)]
    paired = dict(months=len(common), performance={key: loss([by_date[d][key] for d in common]) for key in co})
    return dict(ledgers=summaries, common_printed_and_hindsight=paired), [
        by_date[d][name] for d in targets for name in LEDGERS]


def run(study, dest=DEST):
    require(not study.resolve().is_relative_to(ROOT) and dest.resolve().is_relative_to(ROOT/'local'),
            'Authorized survey sources and ignored local outputs')
    compared = [signed_inputs(study, edition) for edition in 'AB']
    a, b = compared
    require(a == b, 'Both signed survey editions, clocks and inputs agree')
    targets, inputs, stamps, files = a
    public, dated = replay(targets, inputs)
    receipt = dict(editions=['A', 'B'], targets=len(targets), **public, public_counts_only=False,
                   sha256_lf=fingerprints(files), inputs=stamps,
                   definition='Net factory exit is reconstructed as production plus opening less closing stock.')
    finish(private_directory(dest), receipt, {'monthly.csv': dated})
    return public


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study', required=True, type=Path)
    parser.add_argument('--dest', type=Path, default=DEST)
    args = parser.parse_args()
    stats = run(args.study, args.dest)
    print(json.dumps({k: {f: v[f] for f in ('targets', 'available', 'lags')}
                      for k, v in stats['ledgers'].items()}, ensure_ascii=False))


if __name__ == '__main__':
    main()
