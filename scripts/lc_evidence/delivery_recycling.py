"""#511. Compare production scopes and audit accepted Mysteel survey text offline."""

import argparse
from collections import Counter
from fractions import Fraction as F
import json
from pathlib import Path
import re

from lxml import html

from .record import ROOT, VERIFY, check_hashes, digest, fingerprints, mapped, months, read, require, rows, write_json


REG = ROOT / 'references/lc_evidence_delivery_recycling_20261226.json'
OUT = VERIFY / REG.name
WARM = ROOT / 'references/lc_evidence_cross_outlook_20261220.json'
EXTENSION = ROOT / 'references/lc_evidence_forecast_extension_20261225.json'
PLAN_RECEIPT = VERIFY / 'lc_evidence_live_plan_20261225.json'
ROUTES_RECEIPT = VERIFY / 'lc_evidence_emp_routes_20261225.json'
LATE_RECEIPT = VERIFY / 'lc_evidence_emp_late_20261225.json'
STEEL_RECEIPT = VERIFY / 'lc_evidence_emp_steel_20261225.json'
FILES = [REG, WARM, EXTENSION, PLAN_RECEIPT, ROUTES_RECEIPT, LATE_RECEIPT, STEEL_RECEIPT, Path(__file__).resolve()]
PLAN = read(REG)
ROUTES = ('sc', 'mica', 'salt', 'recycle')
SIGNS = ('positive', 'negative', 'indeterminate')
MASS = r'(?:约|为|达到|报|录得|计)?\s*\d[\d,.]*\s*(?:万吨|吨)'
ROUTE_NAMES = {'sc': '锂辉石|辉石料', 'mica': '锂云母|云母料', 'salt': '盐湖|卤水', 'recycle': '回收|再生'}
ROUTE_MODIFIERS = r'(?:料|端|工艺|路线|法|制取|生产|冶炼|制|实际|成品|碳酸锂){0,6}'
LABELS = {k: re.compile(r'(?:' + name + r')' + ROUTE_MODIFIERS + r'(?:产量|实产)' + MASS)
          for k, name in ROUTE_NAMES.items()}


def direction(low, high):
    return 'positive' if low > 0 else 'negative' if high < 0 else 'indeterminate'


def rate(level, prior):
    q, e = level
    p, f = prior
    require(min(q-e, p-f) > 0, 'Positive growth operands')
    return q/p, (q-e)/(p+f), (q+e)/(p-f)


def disjoint(a, b):
    return max(a[1], b[1]) > min(a[2], b[2])


def compare(steel, tonghui, calendar):
    require(set(calendar) <= (steel.keys() & tonghui.keys()), 'Complete comparison calendar')
    sums = [{t: (sum(tonghui[t][:n]), F(n, 2)) for t in calendar} for n in (3, 4)]
    level = [Counter() for _ in sums]
    growth_diff = [0, 0]
    closer = 0
    for t in calendar:
        value, half = steel[t]
        for i, ref in enumerate(sums):
            q, e = ref[t]
            level[i][direction(value-q-half-e, value-q+half+e)] += 1
    for prior, t in zip(calendar, calendar[1:]):
        require(len(months(prior, t)) == 2, 'Do not chain across gaps')
        obs = rate(steel[t], steel[prior])
        refs = [rate(q[t], q[prior]) for q in sums]
        for i, r in enumerate(refs):
            growth_diff[i] += disjoint(obs, r)
        # Compare absolute differences of logarithms by their positive multiplicative factors.
        ratios = [max(obs[0]/r[0], r[0]/obs[0]) for r in refs]
        closer += ratios[1] < ratios[0]
    return dict(levels=len(calendar), changes=len(calendar)-1,
                steel_less_primary={k: level[0][k] for k in SIGNS},
                steel_less_four_routes={k: level[1][k] for k in SIGNS},
                primary_growth_gap_outside_rounding=growth_diff[0],
                four_route_growth_gap_outside_rounding=growth_diff[1],
                four_routes_reduce_point_growth_gap=closer)


def body_evidence(contents):
    doc = html.fromstring(contents.decode('utf-8', errors='replace'))
    areas = doc.xpath('//*[@id="article-content" or @id="text" or @class="article-content"]')
    if not areas:
        return dict(body=False, images=False, inline_image=False, recovery_note=False, recovery_level=False,
                    primary_levels=False, all_routes=False)
    area = areas[0]
    sections = [''.join(node.itertext()).strip() for node in area.xpath('.//p|.//tr')
                if 'display:none' not in node.get('style', '').replace(' ', '')]
    units = ''.join(sections)
    available = {k for k, pattern in LABELS.items() if pattern.search(units)}
    images = area.xpath('.//img')
    return dict(body=bool(units), images=bool(images),
                inline_image=any((node.get('data-src') or node.get('src') or '').startswith('data:') for node in images),
                recovery_note=bool(re.search('回收|再生', units)), recovery_level='recycle' in available,
                primary_levels={'sc', 'mica', 'salt'} <= available, all_routes=set(ROUTES) <= available)


def warm_archive(study):
    folder = study / '生产决策_20261220/Mysteel'
    hashes = read(WARM)['private_sha256']
    monthly = mapped(rows(folder / 'monthly.csv', hashes['monthly.csv']), 'month')
    archive = mapped(rows(folder / 'archive.csv', hashes['archive.csv']), 'code')
    sources = {r['source_url']: (folder / r['local'], r['sha256'])
               for r in rows(folder / 'sources.csv', hashes['sources.csv'])}
    return monthly, archive, sources


def article_audit(study, ledger, warm, warm_sources):
    steel = study / '钢联补充_20261225'
    manifest_path = steel / '文件清单.sha256'
    require(digest(manifest_path) == read(STEEL_RECEIPT)['plan']['bundle_sha256'], 'Signed initial Mysteel bundle')
    manifest = {name: h for h, name in (line.split('  ', 1) for line in manifest_path.read_text(encoding='utf8').splitlines())}
    index = rows(steel / '研究表/抓取索引.csv', manifest['研究表/抓取索引.csv'])
    manual = mapped(rows(steel / '研究表/登录核对.csv', manifest['研究表/登录核对.csv']), '来源')
    catalog = {r['来源']: (steel / r['本地相对路径'], r['SHA256']) for r in index}
    extension = study / '改期与市场_20261225/排产延续A'
    followup = {r['source_url']: (extension / r['file'], r['sha256']) for r in read(EXTENSION)['articles'].values()
                if r['archive'] == 'extension'}
    counted = Counter()
    for t in months(*PLAN['windows']['article_audit']):
        row = ledger[t]
        url = row['report_source']
        source, signature = (warm_sources | catalog | followup)[url]
        require(digest(source) == signature, 'Accepted Mysteel release hash')
        evidence = body_evidence(source.read_bytes())
        counted.update({k: int(v) for k, v in evidence.items()})
        if not evidence['body']:
            require(url in manual and len(manual[url]['核对值'].split(' / ')) == 2, 'Signed login numeric fields')
            require(re.search('产量.*排产', manual[url]['数字顺序']) is not None, 'Login fields are total and plan')
            counted['logged_total_and_plan'] += 1
        counted['published_in_production_month'] += row['release'][:7] == t
        counted['recovery_sample_flag'] += 'recycling_change' in row['flags']
    counted['warm_expansion_flags'] = sum(row['sample_changed'] == 'True' for row in warm.values())
    return dict(counted)


def signed_inputs(study, version, warm, by_code):
    day = study / '真实校准_20261225'
    issues = mapped(rows(study / '实据校核_20261225' / ('排产'+version) / 'issues.csv',
                         read(PLAN_RECEIPT)['local_sha256']['issues.csv']), 'target')
    th = mapped(rows(day / ('工艺'+version) / 'routes.csv', read(ROUTES_RECEIPT)['local_sha256']['routes.csv']), 'month')
    late = mapped(rows(day / ('工艺延后'+version) / 'th_targets.csv',
                       read(LATE_RECEIPT)['local_sha256']['th_targets.csv']), 'month')
    early = by_code['202404']
    require(early['month'] == '2024-04' and '2024-04' not in warm, 'Earlier accepted aggregate')
    steel = {t: (F(r['actual_t']), F(r['actual_half_t'])) for t, r in warm.items()}
    steel['2024-04'] = (F(early['actual_t']), F(early['actual_half_t']))
    steel.update({t: (F(r['reported']), F(r['actual_half'])) for t, r in issues.items()})
    route = {t: tuple(int(r[k+'_t']) for k in ROUTES) for t, r in th.items()}
    for t, row in late.items():
        if row['status'] == 'paired':
            require(t not in route, 'Append only a distinct closed Tonghui month')
            route[t] = tuple(int(row[k]) for k in ROUTES)
    return steel, route, issues


def coverage(table):
    calendar = sorted(table)
    require(calendar == months(calendar[0], calendar[-1]), 'Use original continuous observations')
    return dict(first=calendar[0], last=calendar[-1], levels=len(calendar), changes=len(calendar)-1)


def run(study):
    warm, by_code, sources = warm_archive(study)
    a, b = (signed_inputs(study, version, warm, by_code) for version in ('A', 'B'))
    require(a == b, 'Signed A/B quantity and issue copies must agree')
    steel, routes, ledger = a
    windows = {key: compare(steel, routes, months(*PLAN['windows'][key])) for key in ('main', 'extended')}
    # Two nested windows would disclose signs for a four-month difference.
    extended = windows['extended']
    windows['extended'] = {k: extended[k] for k in ('levels', 'changes')}
    audit = article_audit(study, ledger, warm, sources)
    return dict(id=PLAN['id'], version=PLAN['version'], sha256_lf=fingerprints(FILES), archives_compared=['A', 'B'],
                windows=PLAN['windows'], aggregate=windows, article_audit=audit,
                continuity=dict(tonghui_routes=coverage(routes), mysteel_headline=coverage(steel)))


def verify(record):
    check_hashes(record, FILES)
    require(record['id'] == PLAN['id'] and record['version'] == PLAN['version']
            and record['archives_compared'] == ['A', 'B'] and record['windows'] == PLAN['windows']
            and set(record['aggregate']) == {'main', 'extended'}, 'Registered retrospective scope')
    for key, evidence in record['aggregate'].items():
        n = len(months(*PLAN['windows'][key]))
        require(evidence['levels'] == n and evidence['changes'] == n-1, 'Window coverage')
        if key == 'extended':
            require(set(evidence) == {'levels', 'changes'}, 'Only disclose coverage of the wider window')
            continue
        require(all(
            set(evidence[field]) == set(SIGNS) and sum(evidence[field].values()) == n
            for field in ('steel_less_primary', 'steel_less_four_routes')), 'Complete level comparison')
        require(all(0 <= evidence[field] <= n-1 for field in ('primary_growth_gap_outside_rounding',
                    'four_route_growth_gap_outside_rounding', 'four_routes_reduce_point_growth_gap')), 'Growth counts')
    audit = record['article_audit']
    require(audit['body']+audit['logged_total_and_plan'] == len(months(*PLAN['windows']['article_audit']))
            and 0 <= audit['all_routes'] <= min(audit['recovery_level'], audit['primary_levels']) <= audit['body']
            and 0 <= audit['inline_image'] <= audit['images'], 'Original and login scope')
    require(set(record['continuity']) == {'tonghui_routes', 'mysteel_headline'}, 'Separate report series')
    for series in record['continuity'].values():
        require(series['levels'] == len(months(series['first'], series['last']))
                and series['changes'] == series['levels']-1, 'Continuous native calendar')
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study', type=Path)
    parser.add_argument('--write-public', action='store_true')
    args = parser.parse_args()
    if args.study:
        receipt = verify(run(args.study))
        if args.write_public:
            write_json(OUT, receipt)
        elif OUT.exists():
            require(receipt == verify(read(OUT)), 'Local replay differs from signed aggregate')
    else:
        require(not args.write_public, 'Writing requires the authorized study')
        receipt = verify(read(OUT))
    print(json.dumps({key: receipt[key] for key in ('aggregate', 'article_audit', 'continuity')}, ensure_ascii=False))


if __name__ == '__main__':
    main()
