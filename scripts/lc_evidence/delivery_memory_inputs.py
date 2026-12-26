"""#557. Signed two-moment fit inputs and a separate market-clock check."""

from datetime import date
from math import isfinite, log
from pathlib import Path

from . import live_curve as curve_receipt, live_plan as plan
from .record import ROOT, check_hashes, mapped, months, read, require, rows


REG = ROOT / 'references/lc_evidence_delivery_memory_inputs_20261226.json'
BOOK_REG = ROOT / 'references/lc_evidence_delivery_book_20261226.json'
QUOTE_REG = ROOT / 'references/lc_evidence_live_prequote_20261225.json'
FILES = list(dict.fromkeys([
    *plan.FILES, plan.OUT, *curve_receipt.FILES, curve_receipt.OUT, BOOK_REG, QUOTE_REG, REG,
    Path(__file__).resolve(),
]))
curve = curve_receipt.src
BOOK, QUOTE = read(BOOK_REG), read(QUOTE_REG)
DATES = tuple(d for d in months(*BOOK['months']) if d != BOOK['exclude'])
RANK = 10
TOL = 1.e-11
ISSUE_FIELDS = ('target', 'forecast', 'release', 'plan_source', 'report_source', 'direct',
                'planned', 'prior')
QUOTE_FIELDS = ('month', 'day', 'code1', 'close1', 'spot', 'vol1', 'interest1')


def private(path, study):
    resolved = path.resolve()
    require(resolved.is_relative_to(study) and not resolved.is_relative_to(ROOT),
            'Use the authorized private study archive')
    return resolved


def signed(study, edition, module, directory, table):
    folder = study / '实据校核_20261225' / (directory + edition)
    ref = read(module.OUT)
    check_hashes(ref, module.FILES)
    require(read(private(folder / 'audit.json', study)) == ref, 'Exact signed archive copy')
    return rows(private(folder / table, study), ref['local_sha256'][table])


def source_tables(study, edition):
    require(edition in ('A', 'B') and read(REG)['id'] == 557 and
            len(DATES) == QUOTE['sizes']['early'] == 22 and QUOTE['rank'] == RANK and
            DATES == tuple(d for d in months(*QUOTE['dates']) if d != QUOTE['same_day']),
            'Original editions, twenty-two targets and tenth-session rule')
    study = Path(study).resolve()
    require(not study.is_relative_to(ROOT), 'The signed inputs are private')
    issues = signed(study, edition, plan, '排产', 'issues.csv')
    strip = signed(study, edition, curve_receipt, '曲线', 'strip.csv')
    return (mapped([{k: r[k] for k in ISSUE_FIELDS} for r in issues], 'target'),
            mapped([{k: r[k] for k in QUOTE_FIELDS} for r in strip if int(r['rank']) == RANK], 'month'))


def days(stamp):
    return date.fromisoformat(stamp[:10])


def positive(value):
    value = float(value)
    require(isfinite(value) and value > 0., 'Positive finite signed input required')
    return value


def moments(target, issues, quotes):
    prior = curve.src.shift(target, -1)
    issue, prior_issue, quote = issues[target], issues[prior], quotes[prior]
    d0, announcement = days(quote['day']), days(issue['forecast'])
    require(d0.isoformat()[:7] == prior and d0 < announcement,
            'Previous tenth trading session strictly precedes the target bulletin')
    require(issue['direct'] == '1' and issue['forecast'] == prior_issue['release'] and
            issue['plan_source'] and issue['plan_source'] == prior_issue['report_source'],
            'The target plan and previous realized denominator share a signed release')
    require(quote['code1'] == curve.name(target, 0),
            'Previous session uses the target-month LC expiry')
    positive(quote['vol1'])
    positive(quote['interest1'])
    g = log(positive(issue['planned']) / positive(issue['prior']))
    prev = log(positive(quote['close1']) / positive(quote['spot']))
    return [g, prev]


def inputs(study, edition):
    """Return private {target: [announced plan growth, prior-session log premium]}."""
    issues, quotes = source_tables(study, edition)
    return {d: moments(d, issues, quotes) for d in DATES}


def check(study, edition):
    """Independently compare the moments and clock with #535; return counts only."""
    from . import delivery_history_market as history, delivery_book as book

    study = Path(study).resolve()
    issues, quotes = source_tables(study, edition)
    moments_by_target = {d: moments(d, issues, quotes) for d in DATES}
    panel = history.observation_data(history.seq.market.panel(study, edition))
    calendar = book.vintages(study, edition)
    require(tuple(panel) == tuple(calendar) == DATES, 'Same signed #535 target calendar')
    plan_before_month = 0
    delayed = 0
    for d, expected in moments_by_target.items():
        issue, opening = issues[d], calendar[d]
        prev_month = curve.src.shift(d, -1)
        observed = [panel[d]['g'], panel[d]['prev']]
        require(all(isfinite(b) and abs(a-b) <= TOL for a, b in zip(expected, observed, strict=True)),
                'Independently rebuilt #535 plan and prior premium')
        announcement, prior_quote, target_quote = map(days, (
            issue['forecast'], quotes[prev_month]['day'], quotes[d]['day'],
        ))
        require(prior_quote < announcement < target_quote and target_quote.isoformat()[:7] == d
                and target_quote < days(issue['release']) and opening['deadline'] == issue['forecast'],
                'Original quote, bulletin, realized outcome and tree timing')
        require(opening['root'] == curve.src.shift(prev_month, -opening['layer'])
                and opening['layer'] in (0, 1), 'Only the original delayed opening may shift the tree')
        delayed += opening['layer']
        plan_before_month += announcement < date.fromisoformat(d + '-01')
    require(delayed == 1, 'The registered delayed opening is preserved')
    n = len(moments_by_target)
    return dict(targets=n, moment_matches=n, quote_before_bulletin=n, bulletin_before_target_quote=n,
                bulletin_before_target_month=plan_before_month, bulletin_after_prior_quote=n,
                delayed_openings=delayed)
