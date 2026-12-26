"""#503. Deliberately secondary customs sensitivity, with an offline replay."""
import argparse
from collections import Counter
from datetime import datetime, timezone
from decimal import Decimal as D
from pathlib import Path
import re

from . import delivery_use as use
from .record import ROOT, VERIFY, digest, fingerprints, mapped, read, require, rows, write_csv, write_json

NAME = 'lc_evidence_delivery_trade_20261226.json'
DESIGN = ROOT / 'references' / NAME
OUT = VERIFY / NAME
PLAN = read(DESIGN)
PLAN_HASH = '120c5a258525a96bc557e293b82d2b9fb2938a1a39114d4bca6f016c2e279b13'
TEST = ROOT / 'tests/test_lc_delivery_trade.py'
FILES = [DESIGN, Path(__file__), TEST, use.DESIGN, use.OUT, Path(use.__file__)]
GOODS = 'Lithium carbonate'
FLOWS = {'M': '进口', 'X': '出口'}
HALF = D('.5')
KEYS = {month: group for group, dates in PLAN['groups'].items() for month in dates}
PRIVATE_TABLE = 'monthly_trade_private.csv'


def amount(printed, unit):
    value = D(printed.replace(',', ''))
    multiple = {'吨': D(1), '万吨': D(10000)}[unit]
    require(value >= 0, 'Negative monthly trade')
    return value * multiple, HALF.scaleb(value.as_tuple().exponent) * multiple


def extract(text, pattern):
    found = set(re.findall(pattern, text))
    require(len(found) == 1, 'Missing or ambiguous monthly trade field')
    return found.pop()


def smm_amount(text, month, flow):
    target = int(month[-2:])
    hit = extract(text, rf'(?<![\d\-–—－至]){target}月中国{FLOWS[flow]}碳酸锂(?:量为|为)?([\d,]+)吨')
    return amount(hit, '吨')


def mysteel_amount(text, flow, unit):
    require('据海关总署数据' in text or '据中国海关数据统计' in text, 'Trade source not attributed')
    printed, reported = extract(
        text, rf'2026年9月中国碳酸锂{FLOWS[flow]}(?:数量|量)为([\d,.]+)(万?吨)')
    require(unit == reported, 'Trade unit differs from the registered source')
    return amount(printed, reported)


def article_text(content):
    from lxml import html
    page = html.fromstring(content)
    for elem in page.xpath('//script|//style|//noscript'):
        elem.drop_tree()
    return ''.join(''.join(page.itertext()).split())


def article(spec, content):
    text = article_text(content)
    date = spec['date']
    stamp = extract(text, rf'{date}(\d\d:\d\d(?::\d\d)?)')
    if 'flow' in spec:
        fields = {'2026-09': {spec['flow']: mysteel_amount(text, spec['flow'], spec['unit'])}}
    else:
        if spec['key'] not in ('smm_sep', 'smm_sep_roundup'):
            require('据海关数据' in text or '据中国海关数据' in text, 'Trade source not attributed')
        require(all(month < date[:7] for month in spec['months']), 'Article is not retrospective')
        fields = {month: {flow: smm_amount(text, month, flow) for flow in FLOWS}
                  for month in spec['months']}
    return f'{date} {stamp}', fields


def pm(value, half, factor):
    return value - factor * half, value + factor * half


def compatible(a, b):
    return abs(a[0] - b[0]) <= a[1] + b[1]


def trade_band(core, cross, factor, combined=False):
    other = cross or (core[0], core[1])
    # The least precise available statement controls the SMM-centered test.
    half = max(core[1], other[1])
    central = pm(core[0], half, factor)
    if combined:
        corroborating = pm(*other, factor)
        return min(central[0], corroborating[0]), max(central[1], corroborating[1])
    return central


def normalize(results):
    main, comparator = {}, {}
    for spec in PLAN['sources']:
        stamp, pairs = results[spec['key']]
        for month, flows in pairs.items():
            if spec.get('confirmation_only'):
                require(main[month]['flows'] == flows, 'September SMM roundup differs')
                continue
            require(month not in main, 'Duplicate monthly observation')
            main[month] = dict(month=month, source=spec['key'], published=stamp, flows=flows)
    for spec in PLAN['external_crosscheck']:
        if spec['key'] not in results:
            continue
        _, pairs = results[spec['key']]
        flow = spec['flow']
        item = pairs['2026-09'][flow]
        require(compatible(main['2026-09']['flows'][flow], item),
                'September cross-publisher comparison failed at displayed precision')
        comparator[flow] = item
    require(set(main) == set(KEYS), 'Unmatched trade months')
    return main, comparator


def data_table(main, receipt):
    return [dict(month=t, group=KEYS[t], reporter='China', partner='World',
                 commodity=GOODS, target_hs='283691', verified_hs=False, period='month',
                 import_t=row['flows']['M'][0], export_t=row['flows']['X'][0],
                 net_import_t=row['flows']['M'][0] - row['flows']['X'][0],
                 import_printed_half_t=row['flows']['M'][1], export_printed_half_t=row['flows']['X'][1],
                 published=row['published'], source=receipt['snapshots'][row['source']]['url'],
                 source_sha256=receipt['snapshots'][row['source']]['sha256'],
                 reexports='not_separately_reported', customs_revision='unavailable')
            for t, row in sorted(main.items())]


def archive(study):
    import hashlib
    import requests

    target = location(study)
    require(not target.exists(), 'The private archive already exists')
    specs = PLAN['sources'] + PLAN['external_crosscheck']
    downloaded, parsed, absent = {}, {}, {}
    for spec in specs:
        key = spec['key']
        try:
            with requests.get(spec['url'], timeout=15) as response:
                response.raise_for_status()
                require(response.url.startswith(('https://news.smm.cn/', 'https://xny.mysteel.com/')),
                        'Redirect out of the public publisher site')
                content = response.content
                stamp, values = article(spec, content)
                parsed[key] = stamp, values
                downloaded[key] = content, dict(
                    url=spec['url'], final_url=response.url, request_method='GET', query_params={},
                    publication_stamp=stamp, retrieved_utc=datetime.now(timezone.utc).isoformat(),
                    content_type=response.headers['Content-Type'],
                    http_status=response.status_code, printed_unit=spec.get('unit', '吨'),
                    sha256=hashlib.sha256(content).hexdigest(), file='raw/' + key + '.html')
        except (requests.RequestException, ValueError) as error:
            require('flow' in spec, 'Public SMM source inaccessible or ambiguous: ' + key)
            absent[key] = dict(url=spec['url'], status=type(error).__name__)
    main, _ = normalize(parsed)
    target.mkdir()
    (target / 'raw').mkdir()
    receipt = dict(version=PLAN['version'], snapshots={}, inaccessible=absent,
                   direct_archive_check=PLAN['strict_direct'])
    for key, (content, info) in downloaded.items():
        path = target / info['file']
        with path.open('xb') as handle:
            handle.write(content)
        require(digest(path) == info['sha256'], 'Raw source bytes differ')
        receipt['snapshots'][key] = info
    write_csv(target / PRIVATE_TABLE, data_table(main, receipt))
    receipt['observation_sha256'] = digest(target / PRIVATE_TABLE)
    write_json(target / 'source_receipt.json', receipt)


def location(study):
    parent = (study / '交付与存量_20261226').resolve(strict=True)
    target = parent / '贸易核对503'
    require(target.resolve().parent == parent, 'Private folder must remain within study')
    return target


def read_archive(study):
    target = location(study)
    receipt = read(target / 'source_receipt.json')
    require(receipt['version'] == PLAN['version'] and receipt['direct_archive_check'] == PLAN['strict_direct'],
            'Different private receipt version')
    specs = mapped(PLAN['sources'] + PLAN['external_crosscheck'], 'key')
    require(set(specs) == set(receipt['snapshots']) | set(receipt['inaccessible']),
            'Private receipt coverage differs')
    parsed = {}
    for key, info in receipt['snapshots'].items():
        spec = specs[key]
        require(info['url'] == spec['url'] and info['file'] == 'raw/' + key + '.html'
                and info['printed_unit'] == spec.get('unit', '吨')
                and info['request_method'] == 'GET' and info['query_params'] == {}
                and info['http_status'] == 200, 'Private source receipt differs')
        path = target / info['file']
        require(digest(path) == info['sha256'], 'Private raw source changed: ' + key)
        parsed[key] = article(spec, path.read_bytes())
        require(parsed[key][0] == info['publication_stamp'], 'Article stamp differs')
    main, cross = normalize(parsed)
    require(rows(target / PRIVATE_TABLE, receipt['observation_sha256']) ==
            [{k: str(v) for k, v in r.items()} for r in data_table(main, receipt)], 'Monthly replay differs from intake')
    return main, cross


def compare(main, cross, tapes, factor, combined=False, verify=False):
    result = []
    for t, released in sorted(main.items()):
        bands = {}
        for flow in FLOWS:
            standard = released['flows'][flow]
            corroboration = None
            if t == '2026-09':
                fallback = D(50) if flow == 'M' else HALF
                corroboration = cross.get(flow, (standard[0], fallback))
            bands[flow] = trade_band(standard, corroboration, factor, combined)
        bridge = tapes[t]['bridge']
        net_import = use.subtract(bands['M'], bands['X'])
        leftover = use.subtract(bridge, net_import)
        improvement = (use.prefer_check if verify else use.prefer)(bridge, net_import)
        if verify:
            leftover = use.extreme(a - b + c for a in bridge for b in bands['M'] for c in bands['X'])
        result.append(dict(month=t, group=KEYS[t], precision=factor, both_publishers=combined,
                           bridge_low_t=bridge[0], bridge_high_t=bridge[1],
                           trade_low_t=net_import[0], trade_high_t=net_import[1],
                           remainder_low_t=leftover[0], remainder_high_t=leftover[1],
                           remainder=use.classify(leftover), absolute_gap=use.classify(improvement)))
    return result


def replay(study):
    main_, cross = read_archive(study)
    copies = []
    for version in ('A', 'B'):
        verify = version == 'B'
        sources = use.sources(study, version)
        rows_ = []
        for factor in use.FACTORS:
            balances = use.calculate(sources, factor, verify=verify)
            for combined in (False, True):
                rows_.extend(compare(main_, cross, balances, factor, combined, verify))
        copies.append(rows_)
    require(copies[0] == copies[1], 'Independent private trade replay differs')
    detail = copies[0]
    counts = {}
    for factor in use.FACTORS:
        for combined in (False, True):
            case = [r for r in detail if r['precision'] == factor and r['both_publishers'] == combined]
            counts[f'{factor}x_' + ('both_publishers' if combined else 'coarsest')] = {
                group: {field: dict(Counter(r[field] for r in case if r['group'] == group))
                        for field in ('remainder', 'absolute_gap')}
                for group in PLAN['groups']}
    public = dict(id=PLAN['id'], version=PLAN['version'], sha256_lf=fingerprints(FILES),
                  strict_direct_trade_months=0, secondary_trade_months=len(main_),
                  corroborated_september_directions=sorted(cross),
                  published_versions_agree=True, replay_copies=2, exact_private_rows_equal=True,
                  classifications=counts)
    return public, detail


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study', type=Path, required=True)
    parser.add_argument('--archive', action='store_true', help='Snapshot the registered public articles once')
    parser.add_argument('--write', action='store_true', help='Write a local sensitivity table and public counts once')
    args = parser.parse_args()
    require(digest(DESIGN, True) == PLAN_HASH, 'Registered design changed')
    if args.archive:
        archive(args.study)
    result, private = replay(args.study)
    target = location(args.study) / 'bridge_sensitivity_private.csv'
    if args.write:
        write_csv(target, private)
        write_json(OUT, result)
    else:
        require(result == read(OUT), 'Public summary differs')
        require(rows(target) == [{k: str(v) for k, v in r.items()} for r in private],
                'Private sensitivity table differs')
    for case, summary in result['classifications'].items():
        print(case, summary)


if __name__ == '__main__':
    main()

