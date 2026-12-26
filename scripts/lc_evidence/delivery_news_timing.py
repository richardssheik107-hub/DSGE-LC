"""#567. Read-only A/B clock audit for the #550 and #558 information sets."""

from collections import Counter
from datetime import date, datetime
from math import log
from pathlib import Path
import re
from urllib.parse import urlsplit

from . import (
    delivery_clock_shift as history,
    delivery_memory_inputs as memory,
    delivery_previous_survey as survey,
    forecast_extension as extension,
    live_prequote as quote,
)
from .record import ROOT, digest, fingerprints, read, require, rows


REG = ROOT / 'references/lc_evidence_delivery_news_timing_20261226.json'
FILES = list(dict.fromkeys([
    *history.FILES, *history.clk.FILES, history.clk.OUT, *survey.FILES, *memory.FILES,
    *extension.FILES, *quote.FILES, REG, Path(__file__).resolve(),
]))
FIELDS = (
    'opening_stock', 'opening_plan', 'target_announcement', 'previous_stock',
    'realized_steel', 'target_stock',
)
OPENING = ('opening_stock', 'opening_plan')
FIT = (*OPENING, 'target_announcement')
ORDER = ('before', 'same_day', 'after', 'label_only')


def day(value):
    return date.fromisoformat(value[:10])


def archive_index(study):
    warm = study / '生产决策_20261220/Mysteel'
    extra = study / '改期与市场_20261225/排产延续A'
    original = read(memory.plan.PRIOR)['private_sha256']['sources.csv']
    result = {r['source_url']: (warm / r['local'], r['sha256'])
              for r in rows(warm / 'sources.csv', original)}
    for r in read(extension.REG)['articles'].values():
        folder = extra if r['archive'] == 'extension' else warm / '原件'
        result[r['source_url']] = (folder / r['file'], r['sha256'])
    return result


def archived_day(source, shown, raw):
    page = history.clk.html.fromstring(raw)
    nodes = page.xpath('//span[contains(@class,"publish-time")]/text()')
    visible = [' '.join(value.split()) for value in nodes]
    if visible != [shown]:
        stamps = re.findall(r'20\d\d-\d\d-\d\d\s+\d\d:\d\d', page.text_content())
        require([' '.join(value.split()) for value in stamps].count(shown) == 1,
                'Signed source must retain its original visible stamp')
    meta = page.xpath('//meta[@name="publish"]/@content')
    matches = [re.fullmatch(r'published at (.{19}) from .+', ' '.join(value.split())) for value in meta]
    require(all(matches), 'Original production metadata timestamp syntax')
    metadata = [datetime.strptime(match[1], '%Y-%m-%d %H:%M:%S').date() for match in matches]
    json_times = re.findall(r'"date(?:Published|Modified)"\s*:\s*"([^"]+)"', raw)
    metadata.extend(day(history.clk.ts(x)) for x in json_times)
    if not metadata:
        return None
    path = urlsplit(source).path.split('/')[-2]
    route_day = datetime.strptime('20'+path[:6], '%Y%m%d').date() if path[:6].isdigit() else day(shown)
    return max(day(shown), route_day, *metadata)


def production_day(study, source, shown, signed, archive):
    latest = signed.get(source)
    if latest and latest['shown'] == shown and latest['screened'] == '1':
        result = day(latest['safe_day'])
        require(result >= day(shown), 'Conservative day cannot precede the signed label')
        return result
    if source not in archive:
        return None
    file, proof = archive[source]
    file = file.resolve()
    require(file.is_relative_to(study) and not file.is_relative_to(ROOT)
            and digest(file) == proof, 'Original private production article under signed custody')
    return archived_day(source, shown, file.read_text(encoding='utf8'))


def stock_day(study, month, market, signed, registries):
    row = market[month]
    source, shown = row['stock_url'], row['published']
    if not any(month in registry for registry, _ in registries):
        return production_day(study, source, shown, signed, {})
    return day(history.older_stock_day(
        study, dict(month=month, source=source, published=shown), market, registries,
    ))


def classify(available, cutoff):
    if available is None:
        return 'label_only'
    if available < cutoff:
        return 'before'
    return 'same_day' if available == cutoff else 'after'


def complete_status(values, cutoff):
    known = [value for value in values if value is not None]
    if any(value >= cutoff for value in known):
        return 'at_or_after'
    return 'before' if len(known) == len(values) else 'label_only'


def clock_row(d, item, shifts, market, issues, panel, fitted, production, inventory):
    prior = history.m.PRIOR[d]
    d0, eve, score = map(day, (shifts['d0'], shifts['b'], shifts['d']))
    issue = issues[d]
    bulletin = day(issue['forecast'])
    require(shifts['same_ok'] and d0 <= eve < bulletin < score
            and d0 == day(market[prior]['day']) and score == day(market[d]['day'])
            and item['deadline'] == issue['forecast'], 'Original trading-day and announcement order')
    expected = log(shifts['same_b']['price'] / float(market[prior]['spot']))
    require(abs(expected-panel[d]['prev']-panel[d]['signal']) <= memory.TOL and
            all(abs(a-panel[d][k]) <= memory.TOL for a, k in zip(fitted[d], ('g', 'prev'), strict=True)),
            'Rebuild both direct price formulas and the signed fitting moments')
    issued = {
        'opening_stock': day(item['published']),
        'opening_plan': day(item['volume_release']),
        'target_announcement': bulletin,
        'previous_stock': day(market[prior]['published']),
        'realized_steel': day(issue['release']),
        'target_stock': day(market[d]['published']),
    }
    safe = {
        'opening_stock': inventory[item['month']],
        'opening_plan': production[item['plan_source'], item['volume_release']],
        'target_announcement': production[issue['plan_source'], issue['forecast']],
        'previous_stock': inventory[prior],
        'realized_steel': production[issue['report_source'], issue['release']],
        'target_stock': inventory[d],
    }
    require(all(v is None or v >= issued[k] for k, v in safe.items()), 'Clock monotonicity')
    return dict(printed=issued, safe=safe, d0=d0, eve=eve, score=score,
                root_tenth=day(market[item['root']]['day']))


def series(study, edition):
    calendar = history.b.vintages(study, edition)
    (market, issues, _, _, signed), _ = survey.read_survey(study, edition)
    updates = quote.shifts(study, edition)
    fitted = memory.inputs(study, edition)
    panel = history.m.panel(study, edition)
    require(tuple(calendar) == memory.DATES == tuple(updates) == tuple(fitted), 'Exact 22 target months')
    files = archive_index(study)
    registries = [
        (read(history.se.pc.REF)['monthly'], '排产时点_20261220/库存口径/原件'),
        (read(history.se.REG)['monthly'], '改期与市场_20261225/调查扩展A/原件'),
        (read(history.sf.REG)['monthly'], '改期与市场_20261225/调查延续A/原件'),
    ]
    articles = {(q['plan_source'], q['volume_release']) for q in calendar.values()}
    for d in memory.DATES:
        issue = issues[d]
        articles.update(((issue['plan_source'], issue['forecast']), (issue['report_source'], issue['release'])))
    production = {(url, shown): production_day(study, url, shown, signed, files) for url, shown in articles}
    stock_months = set(memory.DATES) | {history.m.PRIOR[d] for d in memory.DATES} | {
        q['month'] for q in calendar.values()
    }
    inventory = {m: stock_day(study, m, market, signed, registries) for m in stock_months}
    return {d: clock_row(d, q, updates[d], market, issues, panel, fitted, production, inventory)
            for d, q in calendar.items()}


def snapshot(study):
    study = Path(study).resolve()
    require(not study.is_relative_to(ROOT) and read(REG)['id'] == 567 and len(memory.DATES) == 22,
            'Authorized private study and original twenty-two target audit')
    stamp = fingerprints(FILES)
    a, b = (series(study, edition) for edition in 'AB')
    require(a == b and stamp == fingerprints(FILES), 'Independent source clock copies agree')
    return a


def fit_status(item):
    require(item['d0'] <= item['eve'] < item['printed']['target_announcement'] < item['score'],
            'Original strict quote and announcement calendar')
    return complete_status([item['safe'][k] for k in FIT], item['score'])


def private_flags(study):
    """Return the per-target complete pre-D mask for authorized private analysis."""
    return {d: fit_status(item) == 'before' for d, item in snapshot(study).items()}


def tally(values, labels):
    counts = Counter(values)
    require(set(counts) <= set(labels), 'Known timing categories')
    return {k: counts[k] for k in labels}


def aggregate(data):
    items = list(data.values())
    n = len(items)
    joint = ('before', 'at_or_after', 'label_only')
    return {
        'months': n,
        'market_clock': {
            'prior_quote_before_target_announcement': sum(
                r['d0'] < r['printed']['target_announcement'] for r in items),
            'eve_quote_before_target_announcement': sum(
                r['eve'] < r['printed']['target_announcement'] for r in items),
            'target_quote_on_score_day': n,
        },
        'printed_vs_target_tenth': {
            k: tally((classify(r['printed'][k], r['score']) for r in items), ORDER)
            for k in FIELDS
        },
        'conservative_vs_target_tenth': {
            k: tally((classify(r['safe'][k], r['score']) for r in items), ORDER)
            for k in FIELDS
        },
        'opening_inputs': {
            label: tally(
                (complete_status([r['safe'][k] for k in OPENING], cutoff(r)) for r in items),
                joint,
            )
            for label, cutoff in (
                ('vs_target_tenth', lambda r: r['score']),
                ('vs_root_tenth', lambda r: r['root_tenth']),
                ('vs_target_announcement_label', lambda r: r['printed']['target_announcement']),
            )
        },
        'complete_fit_before_target_tenth': tally(map(fit_status, items), joint),
        'primary_output_without_matched_release_clock': n,
    }


def run(study):
    """Return only aggregate integer counts from the read-only A/B check."""
    return aggregate(snapshot(study))
