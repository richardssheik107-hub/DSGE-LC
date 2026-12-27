"""Verify the archived Mysteel monthly use series, keeping timing grades separate."""

import argparse
from collections import Counter
from datetime import date, datetime, timedelta
from decimal import Decimal
import json
import math
from pathlib import Path
import re
from urllib.parse import urlsplit

from . import emp_steel_demand as demand, supplement_20261227 as supplement
from .record import ROOT, VERIFY, digest, read, require


MONTHLY = '中国碳酸锂月度耗用量'
TOTAL = '中国碳酸锂总耗用量'
BODY = '公开网页正文'
LOGIN = '原归档已核正文，本次仅公开摘要交叉比对'
TABLE = '10_surveys/碳酸锂月耗用.csv'
LOGIN_TABLE = 'login_review/登录正文数值.csv'
VINTAGE = VERIFY / 'lc_evidence_delivery_vintage_20261226.json'
DESIGN = ROOT / 'references/lc_evidence_delivery_use_20261226.json'
BOOK = ROOT / 'references/lc_evidence_delivery_book_20261226.json'
PRIVATE = ROOT / 'local/dispatch_20261227/use_bridge'
COLLECTION = date(2026, 12, 27)
TARGET = tuple(supplement.months(2024, 33)[7:])
EARLY = tuple(supplement.months(2024, 7))
SHA = re.compile(r'[0-9a-f]{64}')
PRINTED = re.compile(r'[0-9]+(?:\.[0-9]+)?')
ARTICLE = re.compile(r'/a/(\d{6})\d{2}/[0-9A-Fa-f]+\.html')


def _index(rows, key):
    result = {row[key]: row for row in rows}
    require(len(result) == len(rows), 'Duplicate use month')
    return result


def _number(text):
    require(isinstance(text, str) and PRINTED.fullmatch(text), 'Use quantity lacks printed tonne format')
    amount = Decimal(text)
    require(amount > 0 and math.isfinite(float(amount)), 'Invalid use quantity')
    return amount


def _clock(month, timestamp, url, times):
    period = date.fromisoformat(month+'-01')
    first_next = (period.replace(day=28)+timedelta(days=4)).replace(day=1)
    posted = datetime.strptime(timestamp, '%Y-%m-%d %H:%M')
    require(posted.isoformat(sep=' ', timespec='minutes') == timestamp, 'Invalid displayed use timestamp')
    path = urlsplit(url)
    name = ARTICLE.fullmatch(path.path)
    require(path.scheme == 'https' and path.netloc == 'xny.mysteel.com' and name
            and not path.query and not path.fragment, 'Invalid original use URL')
    url_date = datetime.strptime(name[1], '%y%m%d').date()
    displayed = posted.date()
    require(period <= displayed <= COLLECTION and period <= url_date <= COLLECTION,
            'Invalid source chronology')
    structured = [datetime.fromisoformat(t) for t in times.split('|')] if times else []
    require(all(t.utcoffset() == timedelta(hours=8) and period <= t.date() <= COLLECTION for t in structured)
            and (not structured or any(t.isoformat(sep=' ', timespec='minutes')[:16] == timestamp
                                       for t in structured)), 'Invalid structured timestamp evidence')
    later = max((t.date() for t in structured if t.date() > displayed), default=None)
    conflict, in_period = displayed != url_date, displayed < first_next
    quality = 'pre_month_end' if in_period else 'date_mismatch' if conflict else 'strict'
    return dict(published=timestamp, url_day=url_date.isoformat(), quality=quality, strict=quality=='strict',
                date_conflict=conflict, in_period=in_period,
                later_structured_day=later.isoformat() if later else None,
                possible_revision=conflict or later is not None,
                after_following_month=displayed.isoformat()[:7] > first_next.isoformat()[:7])


def _original(study):
    """Read only the two signed legacy consumption tables and login evidence."""
    signed = read(VINTAGE)
    require(signed['version'] == read(DESIGN)['archive_version'] and signed['changed_amounts'] == 0,
            'Wrong #498 signed vintage')
    editions = []
    for version in ('A', 'B'):
        directory = study / '数据归档_20261226' / ('归档'+version)
        require(read(directory / 'audit.json') == signed, 'Wrong #498 edition receipt')
        for file in (TABLE, LOGIN_TABLE):
            require(digest(directory / file) == signed['files'][file], 'Changed #498 use evidence')
        old = _index(supplement.read(directory / TABLE), '统计月')
        login = _index([r for r in supplement.read(directory / LOGIN_TABLE) if r['数据表']=='碳酸锂月耗用'], '统计期')
        editions.append((old, login))
    require(editions[0] == editions[1], 'Older #498 A and B use evidence differ')
    return editions[0]


def _summary_display(study, urls):
    """Recover the #498 display only from signed legacy page bytes."""
    directory = study / '钢联补充_20261225'
    manifest = directory / '文件清单.sha256'
    if not manifest.is_file():
        return {}
    require(digest(manifest) == read(demand.REG)['manifest_sha256'], 'Wrong #498 original page manifest')
    inventory = {}
    for line in manifest.read_text('utf-8-sig').splitlines():
        sha, key = line.split('  ', 1)
        require(key not in inventory, 'Duplicate #498 manifest key')
        inventory[key] = sha
    key = '研究表/抓取索引.csv'
    require(digest(directory / key) == inventory[key], 'Wrong #498 original page index')
    paths = _index([r for r in supplement.read(directory / key) if r['来源'] in urls], '来源')
    require(paths.keys() == urls, 'Missing #498 original page index entry')
    result = {}
    for url, original in paths.items():
        relative = original['本地相对路径']
        page = (directory / relative).resolve()
        require(page.is_relative_to(directory.resolve()) and page.suffix == '.html'
                and inventory[relative] == original['SHA256'], 'Wrong #498 original page path')
        if not page.is_file():
            continue
        parsed = demand.parse(page)
        require(parsed['sha'] == inventory[relative], 'Changed #498 original page bytes')
        token = re.findall(r'中国碳酸锂月度耗用量为([\d,.]+)吨', parsed['full'] or parsed['summary'])
        require(len(token) <= 1, 'Ambiguous #498 displayed amount')
        if token:
            result[url] = (_number(token[0].replace(',', '')), parsed['issued'])
    return result


def _entry(row, body, lookup, old, login, display=None):
    month, value = row['date'], _number(row['value'])
    require(row['source'] == body['source'] == 'Mysteel' and row['unit'] == body['unit'] == '吨',
            'Use must be the original survey in physical tonnes')
    require(row['metric'] == body['metric'] == (TOTAL if month < '2024-03' else MONTHLY)
            and body['date'] == month and row['url'] == body['url'] and not body['note'],
            'Wrong consumption survey observation')
    stamp = _clock(month, row['published'], row['url'], body['structured_dates'])
    require(row['published'] == body['published'] == body['page_time'] and
            row['url_day'] == body['url_day'] == stamp['url_day'] and
            row['quality'] == stamp['quality'] and row['structured_dates'] == body['structured_dates'] and
            row['sha256'] == body['sha256'] and SHA.fullmatch(body['sha256'])
            and SHA.fullmatch(body['index_sha256']), 'Use date, evidence grade or hash mismatch')
    if lookup is not None:
        require(_number(lookup['value']) == value and lookup['url'] == row['url']
                and lookup['published'] == lookup['page_time'] == row['published']
                and lookup['url_day'] == stamp['url_day'] and not lookup['note']
                and SHA.fullmatch(lookup['sha256']) and SHA.fullmatch(lookup['index_sha256']),
                'Use lookup conflicts with body index')
    require(row['origin'] == ('existing' if old else 'new'), 'Unexpected legacy coverage')
    if old:
        require(old['频率'] == '月' and _number(old['数量吨']) == value and
                old['发布时点'] == row['published'] and old['来源'] == row['url'], 'Use conflicts with signed #498 vintage')
    public_body = body['quality'] == 'public_body'
    if public_body:
        require(row['evidence'] == BODY and body['selector'] == '#article-content p'
                and body['page_month'] == month and _number(body['value']) == value
                and (not body['summary_value'] or _number(body['summary_value']) == value),
                'Wrong published body text or amount')
        printed = _number(body['value'])
        half_source = 'public_body'
    else:
        require(body['quality'] == 'summary_only' and row['evidence'] == LOGIN and not body['value']
                and not body['selector'] and not body['page_month'] and _number(body['summary_value']) == value
                and old and old['证据'] == '已核对登录正文', 'A summary cannot replace a missing original use body')
        printed = None
        half_source = 'signed_body_display_unconfirmed'
        if login:
            require(login['数据表'] == '碳酸锂月耗用' and login['统计期'] == month and login['单位'] == '吨'
                    and login['来源'] == row['url'] and login['发布时点'] == row['published']
                    and _number(login['数值']) == value, 'Original login-body use conflict')
            if display:
                printed, issued = display
                summary_amount = _number(body['summary_value'])
                require(printed == summary_amount and issued == row['published']
                        and printed.as_tuple().exponent == summary_amount.as_tuple().exponent,
                        'Signed legacy display and current summary differ')
                half_source = 'matching_legacy_and_current_summary_display'
    half = float(Decimal('0.5').scaleb(printed.as_tuple().exponent)) if printed is not None else None
    return dict(value=float(value), half=half, half_source=half_source, url=row['url'],
                original_metric=row['metric'], same_monthly_metric=row['metric'] == MONTHLY,
                evidence='public_body' if public_body else 'signed_body_summary_crosscheck',
                legacy_archive=bool(old), **stamp)


def use(archive):
    """Return YYYY-MM -> private use metadata, with `value` and `half` in tonnes."""
    archive = Path(archive).resolve()
    signed = supplement.verify()['input_sha256_lf']
    for key in supplement.INPUTS['use']:
        require(supplement.sha(archive / key) == signed[key], 'Supplement monthly-use table fingerprint differs')
    folder = archive / '05_use'
    prior, main = (supplement.read(folder / f'{name}.csv') for name in ('prior', 'data'))
    require(tuple(r['date'] for r in prior) == EARLY and tuple(r['date'] for r in main) == TARGET,
            'Wrong main or prehistory use roster')
    required = {r['period']:r for r in supplement.read(supplement.INDEX) if r['series']=='use'}
    for r in prior+main:
        require(required[r['date']] == dict(series='use',period=r['date'],field=r['metric'],source=r['source'],
                    published=r['published'],status=r['quality'],url=r['url']), 'Supplement public metadata differs')
    bodies = _index(supplement.read(folder / 'public_bodies.csv'), 'date')
    lookup = _index(supplement.read(folder / 'source_check.csv'), 'date')
    require(bodies.keys() == set(EARLY+TARGET) and lookup.keys() == set(TARGET), 'Missing use evidence roster')
    study = archive.parents[1]
    old, login = _original(study)
    require(old.keys() == {r['date'] for r in main if r['origin']=='existing'}, 'Mismatch of old use overlap')
    display = _summary_display(study, {b['url'] for b in bodies.values() if b['quality']=='summary_only'})
    result = {r['date']:_entry(r, bodies[r['date']], lookup.get(r['date']), old.get(r['date']), login.get(r['date']),
                             display.get(r['url']))
              for r in prior+main}
    require(supplement.read(folder / 'strict.csv') == [r for r in main if result[r['date']]['strict']],
            'Incorrect archived strict use subset')
    return result


def summary(tape):
    """Counts for the separate measurement, historical overlap and model cohorts."""
    windows = read(DESIGN)['windows']
    strict = set(windows['historical_strict']+windows['extension_strict'])
    uncertain = set(windows['extension_date_uncertain'])
    overlap = strict | uncertain
    require(all(tape[m]['legacy_archive'] and tape[m]['strict'] == (m in strict) for m in overlap),
            'Old #498 use classifications differ')
    cfg = read(BOOK)
    def cohort(months):
        present = [tape[m] for m in months if m in tape]
        return dict(months=len(months), covered=len(present), strict=sum(x['strict'] for x in present),
                    date_conflict=sum(x['date_conflict'] for x in present), in_period=sum(x['in_period'] for x in present),
                    later_structured_day=sum(x['later_structured_day'] is not None for x in present),
                    after_following_month=sum(x['after_following_month'] for x in present),
                    half_unknown=sum(x['half'] is None for x in present),
                    evidence=dict(Counter(x['evidence'] for x in present)))
    first, last = cfg['months']
    years = supplement.months(int(first[:4]), 12*(int(last[:4])-int(first[:4])+1))
    model = [m for m in years if first <= m <= last and m != cfg['exclude']]
    target, historic = cohort(TARGET), cohort(EARLY)
    return dict(target=target, prehistory=historic, model_window=cohort(model), extension=cohort(windows['extension']),
                old498=cohort(sorted(overlap)), supplement_gain=dict(any=target['covered']-len(overlap),
                strict=target['strict']-len(strict)), prior_archive_gain=dict(
                any=sum(not tape[m]['legacy_archive'] for m in TARGET),
                strict=sum(tape[m]['strict'] and not tape[m]['legacy_archive'] for m in TARGET)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', type=Path, required=True)
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    tape = use(args.archive)
    stats = summary(tape)
    if args.out:
        out = args.out.resolve()
        require(PRIVATE.resolve() == PRIVATE and out.parent == PRIVATE and out.suffix == '.json',
                'Use the designated private output directory')
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open('x', encoding='utf8', newline='\n') as f:
            json.dump(dict(summary=stats, use=tape), f, ensure_ascii=False, allow_nan=False, indent=2)
            f.write('\n')
    print(json.dumps(stats, ensure_ascii=False, allow_nan=False))


if __name__ == '__main__':
    main()
