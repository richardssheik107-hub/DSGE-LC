"""Clocked weekly comparisons of verified ore series, with no balance across series."""

import argparse
from collections import Counter
from dataclasses import dataclass
from datetime import date, timedelta
from decimal import Decimal
import json
from pathlib import Path

from . import delivery_clock as clock, delivery_vintage as vintage, emp_steel_feed as feed
from .record import ROOT, digest, finish, fingerprints, mapped, private_directory, read, require, rows


DEST = ROOT/'local/dispatch_20261227/ore_clock'
REVIEW = '登录逐篇复核_20261227.csv'
TOPICS = ('port', 'trader', 'ship')
NAMES = {key: feed.TABLES[key] for key in TOPICS}
FILES = list(dict.fromkeys([*clock.FILES, *feed.FILES, Path(__file__).resolve()]))
GRADES = ('网页正文', '登录页正文核对', '已核对登录正文')
STATUSES = ('same', 'opposite', 'unresolved')
LAGS = ('same_week', 'prior_period', 'prior_printed', 'prior_guarded')
WINDOWS = ('spot_vs_saleable', 'port_vs_spot_same_week', 'port_vs_saleable_same_week',
           *(f'gap_vs_{series}_{lag}' for series in ('port', 'ship') for lag in LAGS))
WEEK = timedelta(days=7)


@dataclass(frozen=True)
class Point:
    start: date
    end: date
    shown: date
    safe: date | None
    firms: str
    level: tuple
    selected: bool


@dataclass(frozen=True)
class Change:
    left: Point
    right: Point
    total: int
    part: int | None = None
    gap: int | None = None

    def announced(self, guarded):
        times = [p.safe if guarded else p.shown for p in (self.left, self.right)]
        return max(times) if None not in times else None


def row_key(r):
    return r['来源'], r['指标'], r['统计期']


def check_receipt(base, version):
    updated = base/'数据归档_20261227'
    transcript = updated/REVIEW
    folder = updated/('归档'+version)
    receipt = read(folder/'audit.json')
    require(receipt['version'] == '20261227.1' and receipt['inspected'] == 51 and receipt['matched'] == 50
            and receipt['amounts_edited'] == 0 and digest(transcript) == receipt['transcription'],
            'The second-round signed transcription')
    review = rows(transcript, receipt['transcription'])
    good = mapped([r for r in review if r['访问结果'] == '已读正文'], '来源')
    require(len(review) == 51 and len(good) == 50, 'Same 50 completed article checks')
    return receipt, good


def normalize(k, row, long, screen, stamps):
    field = '起始日' if k == 'ship' else '统计日'
    begin, finish = row[field], row.get('终止日', '')
    start, end = date.fromisoformat(begin), date.fromisoformat(finish or begin)
    shown = date.fromisoformat(row['发布时点'][:10])
    url = row['来源']
    fields = feed.FIELDS[k] if k != 'port' else feed.FIELDS[k][:1]
    present = []
    for name in fields:
        if not row[name]:
            continue
        entry = long[url, name, begin]
        require((entry['数据表'], entry['区间终日'], entry['单位'], entry['频率'],
                 entry['发布时点'], entry['样本家数'], entry['证据'], entry['数值']) ==
                (NAMES[k], finish, '万吨', '周', row['发布时点'], row.get('样本家数', ''),
                 row['证据'], row[name]), 'Topic values agree with the signed long ledger')
        present.append(entry)
    selected = (row['证据'] in GRADES and len(present) == len(fields)
                and all(row_key(entry) in screen for entry in present))
    stamp = stamps[url]
    require((stamp['topic'], stamp['period'], stamp['end'], stamp['shown'], stamp['evidence']) ==
            (NAMES[k], begin, finish, row['发布时点'], row['证据']) and
            end >= start and shown >= end and row['频率'] == '周', 'Original event and release clocks')
    safe = date.fromisoformat(stamp['safe_day']) if stamp['screened'] == '1' else None
    require(safe is None or safe >= shown, 'Conservative clock cannot precede displayed release')
    if k == 'ship':
        require(int(row['天数']) == (end-start).days+1, 'Inclusive shipment report length')
    level = tuple(Decimal(row[k]) if row[k] else None for k in fields)
    if k == 'trader':
        require(row['样本家数'] and level[0] >= level[1] >= 0, 'Trade spot includes labeled saleable ore')
    require(all(x is None or x >= 0 for x in level), 'No negative raw ore quantity')
    return Point(start, end, shown, safe, row.get('样本家数', ''), level, selected)


def grade_change(k, prior, current, detail):
    require(prior.keys() == current.keys() and all(
        value == current[key] for key, value in prior.items() if key not in ('证据', '备注')),
        'Round two must preserve the published quantities, dates and scope')
    if prior['证据'] == current['证据']:
        return False
    require(current['证据'] == GRADES[-1] and detail is not None and detail['单位'] == '万吨' and
            detail['标示发布时点'] == current['发布时点'] and
            detail['正文统计日'] == next(iter(current.values())) and
            detail['正文区间终日'] == current.get('终止日', '') and
            detail['正文样本家数'] == current.get('样本家数', ''),
            'A changed grade needs the matching article body and original scope')
    numbers = tuple(Decimal(s.strip()) for s in detail['正文数值'].split('/'))
    require(numbers == tuple(Decimal(current[field]) for field in feed.FIELDS[k]),
            'Every upgraded ore quantity agrees with the re-read body')
    return True


def vintage_inputs(base, version):
    old = base/'数据归档_20261226'/('归档'+version)
    new = base/'数据归档_20261227'/('归档'+version)
    prior = vintage.verify(old)
    later, reviews = check_receipt(base, version)
    new_clocks = mapped(rows(new/'clocks.csv', later['files']['clocks.csv']), 'source')
    ledgers, counts, source_hashes = {}, {}, {}
    raw = {}
    for label, folder, receipt, stamps in [('before', old, prior, clock.inputs(base, version)),
                                           ('after', new, later, new_clocks)]:
        def load(name):
            path = '10_surveys/'+name+'.csv'
            return rows(folder/path, receipt['files'][path])

        long = {row_key(r): r for r in load('数值长表') if r['数据表'] in NAMES.values()}
        screen = {row_key(r): r for r in load('正文筛选表') if r['数据表'] in NAMES.values()}
        require(all(long.get(key) == r for key, r in screen.items()), 'Body selection remains a long-table subset')
        raw[label] = {key: mapped(load(NAMES[key]), '来源') for key in TOPICS}
        ledgers[label] = {key: [normalize(key, r, long, screen, stamps) for r in raw[label][key].values()]
                          for key in TOPICS}
        source_hashes[label] = {p: h for p, h in receipt['files'].items()
                                if p in [f'10_surveys/{n}.csv' for n in (*NAMES.values(), '数值长表', '正文筛选表')]
                                or p == 'clocks.csv'}
    for key in TOPICS:
        before, after = (raw[label][key] for label in ('before', 'after'))
        require(set(before) == set(after), 'No added or dropped ore periods')
        counts[key] = dict(upgraded=sum(grade_change(key, before[u], after[u], reviews.get(u)) for u in before),
                           periods=len(before))
    source_hashes['transcription'] = later['transcription']
    return ledgers, counts, source_hashes


def difference_interval(total, sale):
    a, b = feed.interval(total)
    c, d = feed.interval(sale)
    require(total >= sale and b >= c, 'Physical saleable subset')
    return max(Decimal(0), a-d), b-c


def adjacent(kind, points):
    ordered = sorted(points, key=lambda z: z.start)
    require(len({s.start for s in ordered}) == len(points), 'One original period per ore series')
    result = {}
    for left, right in zip(ordered[:-1], ordered[1:], strict=True):
        if not (left.selected and right.selected):
            continue
        if kind == 'ship':
            valid = (left.end-left.start == right.end-right.start == timedelta(days=6)
                     and right.start-left.end == timedelta(days=1))
        else:
            valid = (right.start-left.end == WEEK and left.firms == right.firms)
        if not valid:
            continue
        if kind == 'trader':
            a, b = left.level
            c, d = right.level
            result[right.end] = Change(left, right, feed.trend(feed.interval(a), feed.interval(c)),
                                       feed.trend(feed.interval(b), feed.interval(d)),
                                       feed.trend(difference_interval(a, b), difference_interval(c, d)))
        else:
            result[right.end] = Change(left, right,
                                       feed.trend(feed.interval(left.level[0]), feed.interval(right.level[0])))
    return result


def week_ending(t):
    return t+timedelta(days=6-t.weekday())


def outcome(x, y):
    return 'same' if x*y > 0 else 'opposite' if x*y < 0 else 'unresolved'


def comparisons(ledgers):
    changes = {key: adjacent(key, table) for key, table in ledgers.items()}
    out = {k: {} for k in WINDOWS}

    def add(name, anchor, source, x, y):
        t, d = anchor.right.end, source.right.end
        out[name][t, d] = dict(trader_from=anchor.left.end.isoformat(), trader_to=t.isoformat(),
                              other_from=source.left.end.isoformat(), other_to=d.isoformat(),
                              other_printed=to_iso(source.announced(False)),
                              other_guarded=to_iso(source.announced(True)), trader_sign=x, other_sign=y,
                              status=outcome(x, y))

    for t, trade in changes['trader'].items():
        add('spot_vs_saleable', trade, trade, trade.total, trade.part)
        port = changes['port'].get(t)
        if port is not None and port.left.end == trade.left.end:
            add('port_vs_spot_same_week', trade, port, trade.total, port.total)
            add('port_vs_saleable_same_week', trade, port, trade.part, port.total)
        for kind, endpoint in (('port', t), ('ship', week_ending(t))):
            contemporaneous = changes[kind].get(endpoint)
            if contemporaneous is not None:
                add(f'gap_vs_{kind}_same_week', trade, contemporaneous, trade.gap, contemporaneous.total)
            prior = changes[kind].get(endpoint-WEEK)
            if prior is None:
                continue
            require(prior.right.end < t, 'Lagged statistical period must end before current stock')
            add(f'gap_vs_{kind}_prior_period', trade, prior, trade.gap, prior.total)
            for guarded, key in [(False, 'printed'), (True, 'guarded')]:
                announced = prior.announced(guarded)
                if announced is not None and announced < t:
                    add(f'gap_vs_{kind}_prior_{key}', trade, prior, trade.gap, prior.total)
    return out, {key: len(table) for key, table in changes.items()}


def to_iso(day):
    return day.isoformat() if day else None


def aggregate(table):
    values = [row['status'] for row in table.values()]
    count = Counter(values)
    # Leave one matched window out at a time; unresolved directions remain in the window count.
    robust = Counter()
    margin = count['same']-count['opposite']
    for status in values:
        left = margin-((status == 'same')-(status == 'opposite'))
        robust['same_majority' if left > 0 else 'opposite_majority' if left < 0 else 'tie'] += 1
    return dict(windows=len(values), **{key: count[key] for key in STATUSES},
                leave_one={key: robust[key] for key in ('same_majority', 'opposite_majority', 'tie')})


def analyze(ledgers):
    before, after = [comparisons(ledgers[key]) for key in ('before', 'after')]
    public, detailed = {}, []
    for name in WINDOWS:
        old, new = before[0][name], after[0][name]
        both = old.keys() & new.keys()
        require(all(old[key]['status'] == new[key]['status'] for key in both),
                'Evidence-only upgrades cannot change a retained direction')
        public[name] = dict(before=aggregate(old), after=aggregate(new), shared=len(both),
                            newly_eligible=aggregate({k: v for k,v in new.items() if k not in old}),
                            lost=len(old.keys()-new.keys()))
        detailed.extend(dict(vintage=label, comparison=name, **row)
                        for label, table in [('before', old), ('after', new)] for row in table.values())
    return dict(adjacent={k: v[1] for k,v in [('before', before), ('after', after)]},
                comparisons=public), detailed


def run(study, dest=DEST):
    require(not study.resolve().is_relative_to(ROOT) and dest.resolve().is_relative_to(ROOT/'local'),
            'Authorized survey root and ignored local output')
    first, second = (vintage_inputs(study, v) for v in 'AB')
    require(first == second, 'Same independently signed ore grades, amounts and clocks')
    ledgers, upgrades, sources = first
    summary, detailed = analyze(ledgers)
    public = dict(upgrades=upgrades, **summary)
    audit = dict(editions=['A', 'B'], vintages=['20261226.1', '20261227.1'], **public,
                 source_hashes=sources, sha256_lf=fingerprints(FILES))
    finish(private_directory(dest), audit, {'pairs.csv': detailed})
    return public


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study', type=Path, required=True)
    parser.add_argument('--dest', type=Path, default=DEST)
    args = parser.parse_args()
    print(json.dumps(run(args.study, args.dest), ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
