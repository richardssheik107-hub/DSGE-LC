"""#821. Realized national work calendar, not plant activity or exchange sessions."""
from datetime import date, timedelta
from pathlib import Path

from .record import ROOT, read, require


REG = ROOT/'references/lc_industry_official_calendar_2020_2025.json'
CATALOG = ROOT/'scripts/lc_evidence/early_output_sources.json'
FILES = [REG, CATALOG, Path(__file__).resolve(), ROOT/'tests/test_lc_dispatch_industry_days.py']
DAY = timedelta(days=1)


def _days(first, last):
    require(first <= last, 'Reversed holiday interval')
    return (first+i*DAY for i in range((last-first).days+1))


def _schedule(spec):
    """Keep the 2020 original posting and amendment separately auditable."""
    notices = spec['annual']
    patch = spec['amendment']
    require(spec['id'] == 821 and spec['period'] == ['2020-01', '2025-09']
            and [r['year'] for r in notices] == list(range(2020, 2026))
            and spec['source_catalog'] == CATALOG.relative_to(ROOT).as_posix(), 'Calendar scope')
    refs = {r['key']: r for r in read(CATALOG)}
    for row in [*notices, patch]:
        ref = refs[row['key']]
        require(ref['url'] == row['url'] and ref['published'] == row['published']
                and ref['observed'] == str(row.get('year', 2020))
                and date.fromisoformat(row['issued']) <= date.fromisoformat(row['published']),
                'Original government notice, release and signature dates')

    off, work = {}, set()
    for row in notices:
        year = row['year']
        names = [event[0] for event in row['events']]
        festivals = ['元旦', '春节', '清明', '劳动', '端午']
        if year in (2020, 2023, 2025):
            festivals.append('中秋国庆' if year == 2023 else '国庆中秋')
        else:
            festivals.extend(['中秋', '国庆'])
        require(names == festivals, 'One record per official holiday block')
        for name, first, last, *shifts in row['events']:
            start, end = date.fromisoformat(first), date.fromisoformat(last)
            require(end.year == year and start >= date(year, 1, 1)-DAY, 'Holiday year')
            for d in _days(start, end):
                require(d not in off, 'Overlapping holidays')
                off[d] = name
            for d in map(date.fromisoformat, shifts):
                require(d.year == year and d.weekday() >= 5 and d not in work, 'Weekend shift')
                work.add(d)
    require(work.isdisjoint(off), 'Conflicting original postings')
    begin, end = map(date.fromisoformat, (patch['extend_from'], patch['through']))
    added = set(_days(begin, end))
    cancelled = set(map(date.fromisoformat, patch['cancel_work']))
    require(patch['event'] == off[begin-DAY] == '春节' and begin.year == end.year == 2020
            and date.fromisoformat(patch['published']) < begin
            and added.isdisjoint(off) and added & work == cancelled
            and end+DAY == date.fromisoformat(patch['resume']) and end+DAY not in off
            and (end+DAY).weekday() < 5, 'Apply the extension to the original Spring Festival')
    off.update(dict.fromkeys(added, '春节'))
    return off, work-cancelled


def build():
    """Count by actual Gregorian date, including shifts tied to later holidays."""
    off, work = _schedule(read(REG))
    months = {}
    for d in _days(date(2020, 1, 1), date(2025, 9, 30)):
        m = months.setdefault(d.isoformat()[:7], dict(days=0, work=0, spring=0))
        m['days'] += 1
        m['work'] += int(d in work or (d.weekday() < 5 and d not in off))
        m['spring'] += int(off.get(d) == '春节')
    require(len(months) == 69 and all(0 < m['work'] <= m['days']-m['spring'] for m in months.values()),
            'Complete national work calendar')
    return months
