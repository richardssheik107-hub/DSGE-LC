"""#561. Announcement-time inputs and separate ex-post outcomes on the #483 tail."""

from datetime import date
from math import isfinite, log
from pathlib import Path

from . import delivery_tail as tail
from .record import ROOT, months, read, require


REG = ROOT / 'references/lc_evidence_delivery_late_inputs_20261226.json'
PLAN = read(REG)
DATES = tuple(months(*PLAN['window']))
FILES = list(dict.fromkeys([*tail.FILES, tail.OUT, REG, Path(__file__).resolve()]))
OUTPUT = '调研产量吨'
INVENTORY = '数量吨'
ANNOUNCED = '下月计划吨'


def location(study, edition):
    study = Path(study).resolve()
    require(edition in ('A', 'B') and not study.is_relative_to(ROOT) and
            PLAN['id'] == 561 and tuple(tail.DATES) == DATES and len(DATES) == 5,
            'Original five-target private comparison and independent edition')
    return study


def day(stamp):
    return date.fromisoformat(stamp[:10])


def stamp(row, month, clock):
    signed = clock[row['来源']]
    date_shown, safe = day(row['发布时点']), day(signed['safe_day'])
    require(row['统计月'] == signed['period'] == month and signed['shown'] == row['发布时点']
            and signed['screened'] == '1' and date_shown <= safe,
            'Original screened publication clock and period')
    return date_shown, safe


def level(value):
    value = float(value)
    require(isfinite(value) and value > 0., 'Positive finite signed quantity')
    return value


def window(target):
    months_by_target = months('2026-05', DATES[-1])
    k = months_by_target.index(target)
    require(target in DATES, 'Only registered extension targets')
    return tuple(months_by_target[k-2:k])


def input_row(target, vintage, actual, stock, clock):
    month, first = window(target)
    opening, previous_issue, current_issue = stock[month], actual[month], actual[first]
    inventory_time = stamp(opening, month, clock)
    first_issue_time = stamp(previous_issue, month, clock)
    current_issue_time = stamp(current_issue, first, clock)
    require((vintage['date'], vintage['month'], vintage['root'], vintage['layer']) ==
            (target, month, first, 0) and previous_issue['下月'] == first and current_issue['下月'] == target,
            'Adjacent original opening, first plan and target revision')
    require((vintage['published'], vintage['volume_release'], vintage['deadline'],
             vintage['source'], vintage['plan_source']) ==
            (opening['发布时点'], previous_issue['发布时点'], current_issue['发布时点'],
             opening['来源'], previous_issue['来源']) and
            vintage['safe'] == [x[1].isoformat() for x in (inventory_time, first_issue_time, current_issue_time)],
            'Match #483 archived issues and safe-day metadata')
    require(max(inventory_time[1], first_issue_time[1]) < current_issue_time[0],
            'Measured balance and first issue predate the target bulletin')
    old_output = level(previous_issue[OUTPUT])
    cover = level(opening[INVENTORY]) / old_output
    require(cover == vintage['opening'], 'Same signed physical opening')
    return dict(month=month, first=first, cover=cover,
                ratio=level(previous_issue[ANNOUNCED]) / old_output,
                revision=level(current_issue[ANNOUNCED]) / level(current_issue[OUTPUT]))


def fit_sources(study, edition):
    study = location(study, edition)
    vintage = tail.vintages(study, edition)
    require(tuple(vintage) == DATES, 'All five signed target openings')
    return vintage, *tail.sources(study, edition)


def inputs(study, edition):
    """Return the five announcement inputs. No current realized quantity enters them."""
    vintage, actual, stock, clock = fit_sources(study, edition)
    return {d: input_row(d, vintage[d], actual, stock, clock) for d in DATES}


def outcome_row(target, actual, stock, clock):
    _, prior = window(target)
    current_output, prior_output = actual[target], actual[prior]
    current_stock, prior_stock = stock[target], stock[prior]
    for current, previous in ((current_output, prior_output), (current_stock, prior_stock)):
        require(stamp(previous, prior, clock)[1] < stamp(current, target, clock)[0],
                'Original adjacent realized observations in publication order')
    return [log(level(current_output[OUTPUT]) / level(prior_output[OUTPUT])),
            log(level(current_stock[INVENTORY]) / level(prior_stock[INVENTORY]))]


def outcomes(study, edition):
    """Return ex-post realized output and physical stock log changes in that order."""
    actual, stock, clock = tail.sources(location(study, edition), edition)
    return {d: outcome_row(d, actual, stock, clock) for d in DATES}


def clock_row(target, record, actual, stock, clock):
    """Compare information availability without using any realized target values."""
    m, first = record['month'], record['first']
    events = dict(opening_inventory=stamp(stock[m], m, clock),
                  first_plan=stamp(actual[m], m, clock),
                  target_plan=stamp(actual[first], first, clock),
                  prior_outcome_inventory=stamp(stock[first], first, clock),
                  target_output=stamp(actual[target], target, clock),
                  target_inventory=stamp(stock[target], target, clock))
    ready = max(events[k][1] for k in ('opening_inventory', 'first_plan', 'target_plan'))
    require(ready < min(events[k][0] for k in ('target_output', 'target_inventory')),
            'Both target outcomes must be later than the complete announcement information')
    return dict(events={k: dict(printed=x[0].isoformat(), safe=x[1].isoformat()) for k, x in events.items()},
                inputs_safe=ready.isoformat(), before_target_month=ready < day(target + '-01'),
                opening_available_at_first_plan=events['opening_inventory'][1] < events['first_plan'][0],
                prior_outcome_inventory_available_at_input=events['prior_outcome_inventory'][1] < ready)


def check(study, edition):
    """Return private per-target source dates and conservative availability flags."""
    vintage, actual, stock, clock = fit_sources(study, edition)
    return {d: clock_row(d, input_row(d, vintage[d], actual, stock, clock), actual, stock, clock)
            for d in DATES}
