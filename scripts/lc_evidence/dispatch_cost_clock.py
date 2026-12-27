"""Offline same-day price identities and seven-day cost changes in the two body vintages."""

import argparse
import json
from dataclasses import dataclass
from datetime import date, timedelta
from decimal import Decimal
from fractions import Fraction
from pathlib import Path

from . import emp_steel_cost_source as legacy
from .record import ROOT, VERIFY, digest, fingerprints, mapped, read, require, rows, write_json

OUTPUT = ROOT / 'local/dispatch_20261227/cost_clock/audit.json'
CERT = VERIFY / 'lc_evidence_emp_steel_cost_20261225.json'
FILES = list(dict.fromkeys([*legacy.FILES, CERT, Path(__file__).resolve()]))
VINTAGES = ('20261226', '20261227')
SURVEY = '10_surveys/'
NAME, FIELDS = legacy.NAME, tuple(legacy.COLS)
ROUTES = ('锂辉石', '锂云母')
BODY = {'网页正文', '已核对登录正文', '登录页正文核对'}


@dataclass(frozen=True)
class Interval:
    middle: Fraction
    half: Fraction

    def __add__(self, other):
        return Interval(self.middle + other.middle, self.half + other.half)

    def __sub__(self, other):
        return Interval(self.middle - other.middle, self.half + other.half)

    def __neg__(self):
        return Interval(-self.middle, self.half)

    @property
    def sign(self):
        return int(self.middle > self.half) - int(self.middle < -self.half)

    def bounds(self):
        return [str(self.middle - self.half), str(self.middle + self.half)]


def _amount(text):
    value = Decimal(text.strip().replace(',', ''))
    require(value.is_finite(), 'Finite published cost or profit')
    return Interval(Fraction(value), Fraction(legacy.unit(value)))


def _clock(statistic, published):
    day = date.fromisoformat(statistic)
    require(date.fromisoformat(published[:10]) > day, 'Printed publication follows the statistic date')
    return day


def _long(tables, articles, selected):
    table = {}
    for row in tables:
        if row['数据表'] != NAME:
            continue
        source, field = row['来源'], row['指标']
        entry = articles[source]
        require(field in FIELDS and (source, field) not in table and row['单位'] == '元/吨'
                and row['统计期'] == entry['统计日'] and row['工艺'] == entry['工艺']
                and row['发布时点'] == entry['发布时点'] and row['证据'] == entry['证据']
                and Decimal(row['数值']) == Decimal(entry[field])
                and (not selected or row['证据'] in BODY), 'Original article and long-table field identity')
        table[source, field] = row
    expected = {(source, field) for source, row in articles.items() for field in FIELDS
                if not selected or row['证据'] in BODY}
    require(set(table) == expected, 'Both source fields or neither in the body sample')
    return table


def _previous_reviews(result):
    login = result['tables']('login_review/登录正文数值.csv')
    verified = {}
    for row in login:
        if row['数据表'] != NAME:
            continue
        source, field = row['来源'], row['指标']
        original = result['selected'][source, field]
        require((source, field) not in verified and row['核验状态'] == '相符'
                and all(row[k] == original[k] for k in ('工艺', '统计期', '单位', '发布时点'))
                and Decimal(row['数值']) == Decimal(original['数值']), 'Previously signed body transcription')
        verified[source, field] = _amount(row['数值'])
    expected = {k for k, row in result['selected'].items() if row['证据'] != '网页正文'}
    require(set(verified) == expected, 'Original body and login evidence partition')
    return verified


def _new_reviews(old, new):
    added = set(new['selected']) - set(old['selected'])
    changes = _long(new['tables'](SURVEY+'本轮变更.csv'),
                    {source: new['articles'][source] for source, _ in added}, True)
    require(set(changes) == added and all(row['入选'] == '1' for row in changes.values()),
            'Every new cost field is traced to this round')
    reviews = mapped(new['tables'](SURVEY+'逐篇复核.csv'), '来源')
    verified = {}
    accepted = {source for source, _ in added}
    require(accepted == {s for s, r in reviews.items() if s in new['articles'] and r['访问结果'] == '已读正文'},
            'Complete new body review by original source')
    for source in accepted:
        record, article = reviews[source], new['articles'][source]
        require(record['页面登录'] == '是' and record['标示发布时点'] == article['发布时点']
                and record['正文统计日'] == article['统计日'] and record['正文工艺'] == article['工艺']
                and record['正文区间终日'] in ('', record['正文统计日']) and record['单位'] == '元/吨',
                'Same printed date, route, unit and spot survey period')
        observed = list(map(_amount, record['正文数值'].split('/')))
        require(len(observed) == len(FIELDS), 'Two reviewed body amounts and displayed precision')
        for field, estimate in zip(FIELDS, observed, strict=True):
            require(estimate.middle == Fraction(Decimal(article[field])), 'Confirmed body amount')
            verified[source, field] = estimate
    require(set(verified) == added, 'No unmatched body fields')
    return verified


def _archive(folder, vintage):
    receipt = read(folder/'audit.json')
    require(receipt['version'] == vintage + '.1', 'Original archive edition')
    used = {}

    def tables(name):
        path = folder/name
        require(path.resolve().is_relative_to(folder), 'Inside the authentic archive')
        used[name] = receipt['files'][name]
        return rows(path, used[name])

    articles = mapped(tables(SURVEY + NAME + '.csv'), '来源')
    routes = {}
    for row in articles.values():
        day = _clock(row['统计日'], row['发布时点'])
        key = day, row['工艺']
        require(key not in routes and row['工艺'] in ROUTES and row['频率'] == '周'
                and _amount(row[FIELDS[0]]).middle > 0, 'Distinct weekly observation by day and route')
        routes[key] = row
    extended = _long(tables(SURVEY+'数值长表.csv'), articles, False)
    selected = _long(tables(SURVEY+'正文筛选表.csv'), articles, True)
    pairs = mapped(tables(SURVEY+'双工艺同日对照.csv'), '统计日')
    expected = {day.isoformat() for day, route in routes if route == ROUTES[0] and (day, ROUTES[1]) in routes}
    require(set(pairs) == expected, 'Same statistical day, not just the same publication')
    for day, pair in pairs.items():
        require(pair['单位'] == '元/吨', 'Matched cost and profit per tonne')
        for route, name in zip(ROUTES, ('辉石', '云母'), strict=True):
            record = routes[date.fromisoformat(day), route]
            require(pair[name+'来源'] == record['来源']
                    and all(Decimal(pair[name+k]) == Decimal(record[field])
                            for k, field in zip(('成本', '利润'), FIELDS, strict=True)), 'Independent reconstruction of pair fields')
        require(Decimal(pair['云母减辉石成本']) == Decimal(pair['云母成本']) - Decimal(pair['辉石成本']),
                'Printed cost-spread identity')
    return dict(articles=articles, extended=extended, selected=selected, pairs=pairs, tables=tables, used=used)


def _body_pairs(archive, precision):
    output = {}
    for day, row in archive['pairs'].items():
        sources = row['辉石来源'], row['云母来源']
        if any((s, k) not in archive['selected'] for s in sources for k in FIELDS):
            continue
        output[date.fromisoformat(day)] = tuple(tuple(precision[s, k] for k in FIELDS) for s in sources)
    return output


def _precision(old, new, legacy_quotes, previous, confirmed):
    require(set(old['articles']) == set(new['articles']) == set(legacy_quotes)
            and set(old['selected']) <= set(new['selected']) and set(old['pairs']) == set(new['pairs']),
            'The new vintage changes evidence coverage, not the registered population')
    numeric = ('统计日', '工艺', *FIELDS, '频率', '发布时点')
    result = {}
    for source, row in old['articles'].items():
        newer, original = new['articles'][source], legacy_quotes[source]
        require(all(row[k] == newer[k] for k in numeric) and original['day'] == row['统计日']
                and original['published'] == row['发布时点'] and original['route'] == legacy.R[row['工艺']]
                and (original['body'] == '1') == (row['证据'] == '网页正文'), 'Same archived amounts and source identity')
        for field, key in zip(FIELDS, ('cost', 'profit'), strict=True):
            shown = _amount(row[field])
            require(shown.middle == Fraction(Decimal(original[key])), 'Exact previously certified amount')
            half = Fraction(Decimal(original[key+'_half']))
            require(half > 0, 'Original positive display half width')
            for upgrade in (previous, confirmed):
                if (source, field) in upgrade:
                    require(upgrade[source, field].middle == shown.middle, 'Matched reviewed amount')
                    half = max(half, upgrade[source, field].half)
            result[source, field] = Interval(shown.middle, max(half, shown.half))
    return result


def _same_day(pair):
    (c_sc, profit_sc), (c_mica, profit_mica) = pair
    cost_gap, profit_gap = c_sc - c_mica, profit_sc - profit_mica
    revenue_gap = cost_gap + profit_gap
    return dict(cost_gap=cost_gap, profit_gap=profit_gap, revenue_gap=revenue_gap)


def _change(before, after):
    delta = []
    for (c0, profit0), (c1, profit1) in zip(before, after, strict=True):
        cost, profit = c1 - c0, profit1 - profit0
        delta.append(dict(cost=cost, revenue=cost + profit, minus_profit=-profit))
    sc, mica = delta
    return dict(sc=sc, mica=mica, spread={k: sc[k] - mica[k] for k in sc})


def _decomposition(rows):
    labels = {'rise': 1, 'fall': -1, 'rounding_ambiguous': 0}
    return dict(**{component: {name: sum(r[component].sign == sign for r in rows)
                               for name, sign in labels.items()}
                   for component in ('cost', 'revenue', 'minus_profit')},
                components_opposite=sum(r['revenue'].sign * r['minus_profit'].sign == -1 for r in rows),
                cost_and_margin_only_opposite=sum(r['cost'].sign * r['minus_profit'].sign == -1 for r in rows),
                cost_and_revenue_same_direction=sum(r['cost'].sign * r['revenue'].sign == 1 for r in rows))


def _screens(days, changes):
    return dict(same_day=dict(pairs=len(days),
                              exact_display_match=sum(r['revenue_gap'].middle == 0 for r in days),
                              same_sale_compatible=sum(r['revenue_gap'].sign == 0 for r in days),
                              sc_higher=sum(r['revenue_gap'].sign == 1 for r in days),
                              mica_higher=sum(r['revenue_gap'].sign == -1 for r in days),
                              robust_cost_profit_opposition=sum(r['cost_gap'].sign * r['profit_gap'].sign == -1
                                                               for r in days)),
                seven_day=dict(pairs=len(changes),
                               common_revenue_change_compatible=sum(r['spread']['revenue'].sign == 0 for r in changes),
                               sc_revenue_change_larger=sum(r['spread']['revenue'].sign == 1 for r in changes),
                               mica_revenue_change_larger=sum(r['spread']['revenue'].sign == -1 for r in changes),
                               **{k: _decomposition([r[k] for r in changes]) for k in ('sc', 'mica', 'spread')}))


def _links(pairs):
    return {(d - timedelta(days=7), d): _change(pairs[d - timedelta(days=7)], pairs[d])
            for d in sorted(pairs) if d - timedelta(days=7) in pairs}


def _score(previous, current):
    left, right = [{d: _same_day(v) for d, v in edition.items()} for edition in (previous, current)]
    before, after = map(_links, (previous, current))
    require(all(left[d] == right[d] for d in left) and all(before[k] == after[k] for k in before),
            'Hold report amounts and conservative precision fixed when expanding coverage')
    added_days = [right[d] for d in sorted(right.keys() - left.keys())]
    added_edges = [after[k] for k in sorted(after.keys() - before.keys())]
    counts = dict(previous=_screens(list(left.values()), list(before.values())),
                  current=_screens(list(right.values()), list(after.values())),
                  newly_verified=_screens(added_days, added_edges))
    details = dict(same_day={d.isoformat(): dict(previous=int(d in left),
                                                **{k: v.bounds() for k, v in x.items()}) for d, x in sorted(right.items())},
                   seven_day={b.isoformat(): dict(previous=int((a, b) in before), start=a.isoformat(),
                                                  **{k: {field: v.bounds() for field, v in row.items()}
                                                     for k, row in change.items()})
                              for (a, b), change in after.items()})
    return counts, details


def _edition(study, version):
    folders = [(study / f'数据归档_{vintage}' / f'归档{version}').resolve() for vintage in VINTAGES]
    require(all(p.is_relative_to(study) for p in folders), 'Original data archives in the private study')
    old, new = [_archive(p, v) for p, v in zip(folders, VINTAGES, strict=True)]
    pin = read(CERT)['local_sha256']['quotes.csv']
    quote_path = (study/f'真实校准_20261225/钢联成本{version}/quotes.csv').resolve()
    require(quote_path.is_relative_to(study), 'Previously certified quote table within the study')
    quotes = mapped(rows(quote_path, pin), 'source')
    precision = _precision(old, new, quotes, _previous_reviews(old), _new_reviews(old, new))
    previous, current = [_body_pairs(record, precision) for record in (old, new)]
    counts, detail = _score(previous, current)
    counts['coverage'] = dict(articles=len(new['articles']), same_day_pairs=len(new['pairs']),
                              previous_body_articles=len(old['selected'])//2, current_body_articles=len(new['selected'])//2)
    archived = {v: [z['extended'][k] for k in sorted(z['extended'])]
                for v, z in zip(VINTAGES, (old, new), strict=True)}
    return dict(counts=counts, detail=detail, archived_fields=archived,
                source_files={v: z['used'] for v, z in zip(VINTAGES,(old,new),strict=True)})


def run(study):
    """Check both archived editions and print only counts; keep source detail in local/."""
    study = Path(study).resolve()
    require(not study.is_relative_to(ROOT), 'Licensed archives outside the repository')
    archive_editions = [(study/f'数据归档_{v}'/f'归档{edition}'/'audit.json') for v in VINTAGES for edition in 'AB']
    before = [digest(p) for p in archive_editions]
    proof = fingerprints(FILES)
    a, b = [_edition(study, v) for v in 'AB']
    require(a == b and before == [digest(p) for p in archive_editions] and proof == fingerprints(FILES),
            'Identical A/B source fields, dates, intervals and evidence')
    counts = a['counts']
    require(OUTPUT.resolve().is_relative_to(ROOT/'local'), 'Private result in the ignored local tree')
    receipt = dict(**counts, checked_editions=2, private_detail=a, archive_audits=before, sha256_lf=proof)
    if not OUTPUT.exists():
        write_json(OUTPUT, receipt)
    require(read(OUTPUT) == json.loads(json.dumps(receipt, ensure_ascii=False, allow_nan=False)),
            'Same private readback')
    return dict(**counts, checked_editions=2)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--study', type=Path, required=True)
    print(json.dumps(run(cli.parse_args().study), ensure_ascii=False, indent=2))
