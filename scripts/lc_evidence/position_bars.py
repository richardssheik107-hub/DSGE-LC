"""Check fixed-maturity end-of-session open interest without seeding it from daily data.

The signed cjbs field is tested as a change in lots, not taken as a published
stock or an exchange definition. The two intraday files share a vendor.
"""
import argparse
import csv
import hashlib
import json
from dataclasses import dataclass
from itertools import groupby
from pathlib import Path

from .record import (VERIFY, check_hashes, doc, fingerprints, finish, months, private_directory,
                     read, require, rows, write_json)

OUT = VERIFY/'lc_evidence_position_bars_20261223.json'
SUP = VERIFY/'lc_evidence_supplement_20261217.json'
DAILY = doc('gfex_extra')
RULES = VERIFY/'lc_evidence_contract_target_sources_20261223.json'
FILES = [DAILY, SUP, RULES, Path(__file__).resolve()]
SAMPLE = months('2024-06', '2025-08')
DELIVERY = months('2024-06', '2026-07')
PLAN = dict(sample=SAMPLE, maturity=DELIVERY, sessions=list(range(1, 11)), quote=10, leads=list(range(1, 12)),
            control=0, unit='lots; 1 tonne per lot per rule article 8; no model inputs',
            daily='Sina archive, open_interest and volume. Do not anchor or reset the intraday sum.',
            hypothesis='Sum signed cjbs from observed issue with opening stock zero, separately '
                       'for snapshots and 5min. Include all updates, even after 15:00:00.',
            check='Compare the two reconstructions with the daily field by contract and date. '
                  'Verify missing bars independently with snapshots. No fill of a missing daily field.',
            limitation='The pyTSL sources share a vendor. No exchange certification or trader matching.')
BAR_TIMES = tuple(f'{i//60:02}:{i%60:02}:00' for a, b in [(545, 615), (635, 690), (815, 900)]
                  for i in range(a, b+1, 5))
TAPE_FIELDS = ['StockID', 'date', 'price', 'vol', 'amount', 'cjbs', 'buy1', 'sale1', 'bc1', 'sc1']
BAR_FIELDS = ['StockID', 'date', 'open', 'high', 'low', 'close', 'vol', 'amount', 'cjbs']


def code(month):
    return 'LC'+month[2:4]+month[5:]


def lots(x, signed=False):
    value = float(x)
    require(value.is_integer() and (signed or value >= 0), 'Fractional or invalid lots')
    return int(value)


@dataclass
class Session:
    n: int = 0
    vol: int = 0
    delta: int = 0
    late_vol: int = 0
    late_delta: int = 0
    zero_events: int = 0
    zero_delta: int = 0
    last_active: str = ''
    last_change: str = ''


def snapshots(path, sym, end):
    """Bound memory to a single input line and daily counters. Equal timestamps are possible."""
    by_date = {}
    prior = b''
    symbol = sym.lower().encode()
    stop = end.encode()
    with path.open('rb') as stream:
        require(stream.readline().decode('utf-8-sig').strip().split(',') == TAPE_FIELDS, 'Tick fields')
        for line in stream:
            ticker, stamp, _, vol, _, delta, _ = line.split(b',', 6)
            day = stamp[:10]
            if day > stop:
                break
            if day != prior[:10]:
                s = by_date[day.decode()] = Session()
            when = stamp[11:]
            if not (ticker == symbol and len(stamp) == 19 and stamp >= prior and
                    b'08:00:00' <= when < b'16:00:00'):
                raise ValueError(f'Snapshot key {sym} {stamp!r}')
            prior = stamp
            amount = lots(vol)
            change = lots(delta, True)
            s.n += 1
            s.vol += amount
            s.delta += change
            if when > b'15:00:00':
                s.late_vol += amount
                s.late_delta += change
            if amount:
                s.last_active = when.decode()
            if change:
                s.last_change = when.decode()
                if not amount:
                    s.zero_events += 1
                    s.zero_delta += change
    return by_date


def bars(path, sym, end):
    by_date = {}
    with path.open(encoding='utf-8-sig', newline='') as src:
        reader = csv.DictReader(src)
        require(reader.fieldnames == BAR_FIELDS, 'Five-minute fields')
        for day, group in groupby(reader, key=lambda r: r['date'][:10]):
            if day > end:
                break
            require(not by_date or day > next(reversed(by_date)), 'Unordered bar day')
            s = by_date[day] = Session()
            for slot, r in zip(BAR_TIMES, group, strict=True):
                require(r['StockID'].upper() == sym and r['date'] == day+' '+slot, 'Five-minute key')
                vol, delta = lots(r['vol']), lots(r['cjbs'], True)
                s.vol += vol
                s.delta += delta
                s.n += 1
                if vol:
                    s.last_active = slot
                if delta:
                    s.last_change = slot
    return by_date


def stream_hash(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for data in iter(lambda: f.read(1024*1024), b''):
            h.update(data)
    return h.hexdigest()


def raw_daily(home, stop):
    """Parse the archived JSON payload, never execute the wrapper or use the transformed panel."""
    base = home/'补采_期货'
    manifest = base/'来源清单.json'
    require(stream_hash(manifest) == read(DAILY)['sha256_lf'][DAILY.name], 'Sina manifest')
    files = {d['name']: d for d in read(manifest)['files']}
    result = {}
    for maturity in DELIVERY:
        sym = code(maturity)
        path = base/f'sina_{sym.lower()}.txt'
        entry = files[path.name]
        require(entry['url'].endswith('getDailyKLine?symbol='+sym) and
                stream_hash(path) == entry['sha256'], 'Sina JSONP source')
        payload = path.read_text(encoding='utf-8-sig')
        items = json.loads(payload[payload.index('['):payload.rindex(']')+1])
        for item in items:
            if item['d'] <= stop:
                key = sym, item['d']
                require(key not in result, 'Sina duplicate date')
                result[key] = lots(item['p']), lots(item['v'])
    return result


def rules(base):
    from pypdf import PdfReader
    docs = read(RULES)['documents']
    evidence = {}
    for key in ('old', 'new'):
        record = docs[key]
        file = base/record['relative']
        require(stream_hash(file) == record['sha256'], 'Rule changed')
        pages = PdfReader(file).pages
        text2, text4 = (''.join(pages[i].extract_text().split()) for i in [1, 3])
        require('第八条碳酸锂期货合约的交易单位为1吨/手' in text2 and
                'N为某一合约单边持仓总量' in text4, 'Contract text')
        evidence[key] = dict(sha256=record['sha256'], url=record['url'], unit_page=2, limit_note_page=4)
    return evidence


def inputs(base):
    home = base/'第一阶段_产业依据与方程检验/研究复核'
    day_path = home/'补采_期货/数据表/market.csv'
    reg_path = home/'缺口补采_20261217/期货与报价/source_hashes.csv'
    day = rows(day_path, read(DAILY)['local_sha256']['market.csv'])
    first = rows(reg_path, read(SUP)['tables_read_or_catalogued']['期货与报价/source_hashes.csv'])
    source = {(k['contract'], k['frequency']): k for k in first}
    market = {(r['contract'], r['trade_date']): (lots(r['open_interest']), lots(r['volume'])) for r in day}
    require(len(first) == len(source) and len(market) == len(day) == 6119, 'Duplicate or missing rows')
    stop = calendar(d for _, d in market)[SAMPLE[-1]][9]
    raw = raw_daily(home, stop)
    symbols = {code(m) for m in DELIVERY}
    panel = {k: v for k, v in market.items() if k[0] in symbols and k[1] <= stop}
    require(raw == panel, 'Raw daily and transformed panel differ')
    return raw, source


def calendar(dates):
    days = sorted(set(dates))
    by_month = {m: list(g) for m, g in groupby(days, lambda t: t[:7])}
    require(all(len(by_month[m]) >= 10 for m in SAMPLE), 'Session coverage')
    return {m: by_month[m][:10] for m in SAMPLE}


def lifespan(days, maturity):
    """Observed listing pattern, not a rule for forecasting a listing."""
    if maturity <= '2024-07':
        start = '2023-07-21'
    else:
        prior = str(int(maturity[:4])-1)+maturity[4:]
        start = [d for d in days if d[:7] == prior][10]
    end = calendar(days)[maturity][9] if maturity in SAMPLE else days[-1]
    return [d for d in days if start <= d <= end]


def history(sym, days, daily, tape, chart):
    """Keep the two sums separate. An absent bar contributes no observation."""
    require(list(tape) == days and set(chart) <= set(tape), 'Incomplete snapshot calendar')
    tick_total = bar_total = 0
    bar_path_ok = True
    for day in days:
        t, b = tape[day], chart.get(day)
        oi, vol = daily.get((sym, day), (None, None))
        tick_total += t.delta
        require(tick_total >= 0, 'Negative cumulative position')
        if b is None:
            # A missing zero-trade session can still have a change in open interest.
            bar_path_ok &= t.vol == t.delta == 0
        else:
            bar_total += b.delta
            bar_path_ok &= (t.delta == b.delta and t.vol == b.vol)
        cross = b is not None and bar_path_ok and bar_total == tick_total
        valid = cross and tick_total == oi
        yield dict(contract=sym, date=day, oi=oi, vol=vol, tick_n=t.n, tick_vol=t.vol,
                   tick_delta=t.delta, tick_total=tick_total, late_vol=t.late_vol, late_delta=t.late_delta,
                   last_trade_tag=t.last_active, last_change_tag=t.last_change,
                   zero_changes=t.zero_events, zero_delta=t.zero_delta,
                   bar_n=b.n if b else 0, bar_delta=b.delta if b else None,
                   bar_total=bar_total if b else None, bar_vol=b.vol if b else None,
                   last_positive_bar=b.last_active if b else '', bar_path_ok=bar_path_ok,
                   cross=cross, matched=valid, joint=valid and vol == t.vol,
                   early=oi is not None and tick_total-t.late_delta == oi)


def scan(base, root):
    daily, reg = inputs(base)
    # Independently check the session union on all three sources after aggregation.
    dates = sorted({d for _, d in daily})
    slots = calendar(dates)
    end = slots[SAMPLE[-1]][9]
    dates = [d for d in dates if d <= end]
    index, all_rows = [], []
    for maturity in DELIVERY:
        sym = code(maturity)
        series = {}
        for folder, tag, parse in [('data_tick', 'tick', snapshots), ('option_5min data', '5min', bars)]:
            path = root/folder/'futures'/(sym+'.csv')
            sha, size = stream_hash(path), path.stat().st_size
            old = reg.get((sym, tag))
            if old:
                require((path.name, sha, size) == (old['filename'], old['sha256'], int(old['bytes'])),
                        'Old source changed')
            series[tag] = parse(path, sym, end)
            index.append(dict(contract=sym, frequency=tag, bytes=size, sha256=sha, previous=bool(old)))
        expected = lifespan(dates, maturity)
        all_rows.extend(history(sym, expected, daily, series['tick'], series['5min']))
        print(sym, len(expected), flush=True)
    require(sorted({r['date'] for r in all_rows if r['bar_n']}) == dates and
            sorted({r['date'] for r in all_rows}) == dates, 'Intraday session union')
    return index, all_rows, slots, rules(base)


def profile(items):
    n = len(items)
    return dict(cells=n, daily=sum(r['oi'] is not None for r in items),
                bars=sum(bool(r['bar_n']) for r in items),
                positive=sum(r['tick_vol'] > 0 for r in items),
                no_trade_change=sum(not r['tick_vol'] and r['tick_delta'] != 0 for r in items),
                final_positive=sum(r['last_positive_bar'] == '15:00:00' for r in items),
                late_volume=sum(r['late_vol'] > 0 for r in items),
                late_net=sum(r['late_delta'] != 0 for r in items),
                late_without_trade=sum(r['late_delta'] != 0 and r['late_vol'] == 0 for r in items),
                odd=sum(r['oi'] is not None and r['oi'] % 2 for r in items),
                early_match=sum(r['early'] for r in items),
                tick_match=sum(r['oi'] == r['tick_total'] for r in items),
                volume_match=sum(r['vol'] == r['tick_vol'] for r in items),
                cross=sum(r['cross'] for r in items),
                matched=sum(r['matched'] for r in items), joint=sum(r['joint'] for r in items))


def select(all_rows, slots):
    keyed = {(r['contract'], r['date']): r for r in all_rows}
    require(len(keyed) == len(all_rows), 'Duplicate contract date')
    result = []
    for i, month in enumerate(SAMPLE):
        for session, date in enumerate(slots[month], 1):
            for lead, maturity in enumerate(DELIVERY[i:i+12]):
                row = keyed[code(maturity), date]
                result.append(dict(month=month, session=session, lead=lead, **row))
    require(len(result) == len(SAMPLE)*10*12, 'Board size')
    return result


def monthly(selected):
    for month, group in groupby(selected, lambda r: r['month']):
        strip = [r for r in group if r['lead'] > 0]
        tenth = [r for r in strip if r['session'] == 10]
        near = [r for r in strip if r['lead'] == 1]
        require(len(strip) == 110 and len(tenth) == 11 and len(near) == 10, 'Calendar grid')
        first = near[-1]
        total = sum(r['tick_total'] for r in tenth)
        require(first['tick_total'] > 0 and total > 0, 'Positive scale denominator')
        yield dict(month=month, date=first['date'], contract=first['contract'],
                   near_cutoff_gap=-first['late_delta']/first['tick_total'],
                   total_cutoff_gap=-sum(r['late_delta'] for r in tenth)/total,
                   any_odd=any(r['oi'] is not None and r['oi'] % 2 for r in tenth),
                   next_supported=first['joint'], all_supported=all(r['joint'] for r in tenth),
                   next_ten=all(r['joint'] for r in near), all_ten=all(r['joint'] for r in strip),
                   next_no_late=first['early'], all_no_late=all(r['early'] for r in tenth),
                   next_peak=max(r['tick_total'] for r in near),
                   near_lots=first['tick_total'], strip_lots=total,
                   largest_lots=max(r['tick_total'] for r in tenth),
                   daily_sum=sum(r['oi'] for r in tenth) if all(r['oi'] is not None for r in tenth) else None)


def summarize(files, all_rows, slots, evidence):
    block = select(all_rows, slots)
    board = list(monthly(block))
    flags = ('next_supported', 'all_supported', 'next_ten', 'all_ten', 'next_no_late', 'all_no_late')
    sets = dict(next=[r for r in block if r['lead'] == 1],
                strip=[r for r in block if r['lead'] > 0], expiring=[r for r in block if not r['lead']])
    cases = {k: dict(first_ten=profile(x), tenth=profile([r for r in x if r['session'] == 10]))
             for k, x in sets.items()}
    anomalies = [r for r in sets['strip'] if not r['joint']]
    gaps = [r for r in sets['expiring'] if r['oi'] is None]
    clean = [r for r in all_rows if r['contract'] > code(r['date'][:7])]
    comparable = [r for r in anomalies if r['oi'] is not None]
    details = dict(contracts=len(DELIVERY), files=len(files), prior=sum(r['previous'] for r in files),
                   sessions=len({r['date'] for r in all_rows}), tick_rows=sum(r['tick_n'] for r in all_rows),
                   bar_rows=sum(r['bar_n'] for r in all_rows), all_days=profile(all_rows),
                   pre_delivery=profile(clean),
                   absent_bars_with_flat_tape=sum(not r['bar_n'] and not r['tick_vol'] and not r['tick_delta']
                                                 for r in all_rows),
                   bar_tick_difference=sum(bool(r['bar_n']) and
                                           (r['bar_delta'], r['bar_vol']) != (r['tick_delta'], r['tick_vol'])
                                           for r in all_rows))
    summary = dict(plan=PLAN, sha256_lf=fingerprints(FILES), coverage=details, windows=cases, rules=evidence,
                   odd_months=sum(r['any_odd'] for r in board),
                   cutoff_gap_percent={key: round(100*max(abs(r[key]) for r in board), 4)
                                       for key in ('near_cutoff_gap', 'total_cutoff_gap')},
                   supported={k: sum(r[k] for r in board) for k in flags},
                   incomplete_full=[r['month'] for r in board if not r['all_ten']],
                   exceptions=[{k: r[k] for k in ('contract', 'date', 'lead', 'session')} for r in anomalies],
                   max_abs_lot_gap=max((abs(r['tick_total']-r['oi']) for r in comparable), default=0),
                   max_abs_volume_gap=max((abs(r['tick_vol']-r['vol']) for r in comparable), default=0),
                   control=dict(missing_days=len(gaps),
                                silent=sum(not r['tick_vol'] and not r['bar_n'] for r in gaps),
                                late_reduction=sum(r['late_delta'] == r['tick_delta'] < 0 for r in gaps),
                                missing_tenth=sum(r['session'] == 10 for r in gaps),
                                still_open=sum(r['tick_total'] > 0 for r in gaps),
                                final_zero=sum(not r['tick_total'] and r['session'] == 10
                                               for r in sets['expiring'])))
    return summary, {'sources.csv': files, 'history.csv': all_rows, 'window.csv': block, 'monthly.csv': board}


def validate(v):
    check_hashes(v, FILES)
    require(v['plan'] == PLAN, 'Changed design')
    for key in ('old', 'new'):
        ref = read(RULES)['documents'][key]
        require(v['rules'][key] == dict(sha256=ref['sha256'], url=ref['url'], unit_page=2,
                                        limit_note_page=4), 'Original and revised contract')
    area = v['coverage']
    require(area['contracts'] == 26 and area['files'] == 52 and area['prior'] == 32 and
            area['tick_rows'] >= area['all_days']['cells'] and
            area['bar_rows'] == area['all_days']['bars']*45, 'Intraday archive')
    for key, n in [('next', 15), ('strip', 165), ('expiring', 15)]:
        for name, mult in [('tenth', 1), ('first_ten', 10)]:
            row = v['windows'][key][name]
            require(row['cells'] == n*mult and all(0 <= x <= row['cells'] for x in row.values()), 'Cells')
            require(row['joint'] <= row['matched'] <= min(row['cross'], row['tick_match']) and
                    row['matched'] <= row['daily'] and row['joint'] <= row['volume_match'] and
                    row['final_positive'] <= row['positive'] and row['cross'] <= row['bars'], 'Evidence')
    s, w = v['supported'], v['windows']
    require(0 <= s['all_ten'] <= s['next_ten'] <= s['next_supported'] <= 15 and
            s['all_ten'] <= s['all_supported'] <= s['next_supported'] and
            s['next_supported'] == w['next']['tenth']['joint'] and
            s['all_ten'] + len(v['incomplete_full']) == 15 and
            1650-w['strip']['first_ten']['joint'] == len(v['exceptions']), 'Coverage')
    return v


def run(base, root, out):
    private_directory(out)
    v, records = summarize(*scan(base, root))
    return finish(out, validate(v), records)


if __name__ == '__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--base', type=Path, required=True)
    cli.add_argument('--tapes', type=Path, required=True)
    cli.add_argument('--out', type=Path, required=True)
    cli.add_argument('--publish', action='store_true')
    args = cli.parse_args()
    result = run(args.base, args.tapes, args.out)
    if args.publish:
        if OUT.exists():
            require(result == read(OUT), 'Different public receipt')
        else:
            write_json(OUT, result)
