"""Section 330. Replay archived quotes, publication clocks and missingness without fitting."""
import argparse
from datetime import date, datetime
import json
from math import isfinite, log
from pathlib import Path
import re
from urllib.parse import urljoin

from . import late_overlap as lo, production_followup as pdf, survey_followup as steel
from .record import (ROOT, VERIFY, check_hashes, close, digest, fingerprints, finish, mapped,
                     months, private_directory, read, require, rows, write_json)

REG = ROOT/'references/lc_evidence_emp_validation_20261225.json'
OUT = VERIFY/REG.name
PRIOR = VERIFY/'lc_evidence_emp_market_20261225.json'
ROUTES = VERIFY/'lc_evidence_emp_late_20261225.json'
PLANS = {REG.with_name(f'lc_evidence_emp_validation_{tag}_20261225.json'): sha for tag, sha in (
    ('plan', '3f08aee15c662c2099704f95bdb715d8a35613a0bd3b0573f33954cde7450d28'),
    ('more', 'd7c688ca5f980205626ef17549b1afe66bc8d09b13430f37e04fb6e8b3ac38ac'),
    ('spot', 'b04f833da016e802271b1876222dc74e5ef258b48f021d61441247f57126827f'))}
FILES = [REG, *PLANS, PRIOR, ROUTES, lo.REG, lo.FUTURES, lo.CHAIN, lo.NBS, steel.se.REG,
         *[Path(m.__file__).resolve() for m in (lo, pdf, steel)], Path(__file__).resolve()]
T = months('2026-01', '2026-11')
TARGETS = T[6:]
OLD = ['LC'+m[2:].replace('-', '') for m in months('2024-01', '2026-09')]
ADDED = ['LC2610', 'LC2611', 'LC2612']
TABLES = ['timing.csv', 'calendar.csv', 'hc_check.csv', 'inventory.csv', 'diagnostics.csv']


def protocol():
    require(all(digest(path, True) == expected for path, expected in PLANS.items()), 'Dated plans')
    sources = read(REG)['sources']
    require(len(sources) == 51 and all(k == r['key'] and r['status'] == 200 and
            r['url'] == r['final_url'] and r['url'].startswith('https://') and
            r['file'].split('.')[0] == k and Path(r['file']).name == r['file'] and
            r['utc'].startswith('2026-12-25T') and r['size'] > 0 and
            all(re.fullmatch(r'[0-9a-f]{64}', r[h]) for h in ('sha256', 'receipt_sha256'))
            for k, r in sources.items()), 'Receipt registry')
    return sources


def archives(src):
    paths, urls = {}, {}
    for key, r in protocol().items():
        file, receipt = src/r['file'], src/(key+'.json')
        require(digest(file) == r['sha256'] and file.stat().st_size == r['size'] and
                r == dict(read(receipt), receipt_sha256=digest(receipt)), 'Archive '+key)
        paths[key], urls[key] = file, r['url']
    return paths, urls


def book_and_cpi(book):
    from openpyxl import load_workbook
    spec = lo.PLAN['spot']
    require(digest(book) == spec['sha256'], 'Battery-grade archive')
    wb = load_workbook(book, read_only=True, data_only=True)
    spot = {}
    try:
        it = wb[spec['sheet']].iter_rows(min_row=3, max_col=6, values_only=True)
        require(next(it)[5] == spec['header'], 'SMM grade')
        for d, *_, v in it:
            if not isinstance(d, datetime) or v is None or d.year < 2026:
                continue
            day, p = d.date().isoformat(), float(v)*spec['scale']
            require(day not in spot and isfinite(p) and p > 0, 'Daily book')
            spot[day] = p
    finally:
        wb.close()
    cpi = mapped(rows(lo.CHAIN), 'month')
    rates = mapped([r for r in rows(lo.NBS) if r['series'] == 'CPI' and r['measure'] == 'mom'], 'month')
    level = 1.
    for m in months('2020-01', T[-1]):
        if m > '2020-01':
            level *= 1+float(rates[m]['rate_pct'])/100
        close(level, float(cpi[m]['cpi_chain_2020_01']), 2.e-10)
    return spot, cpi


def bars(path, code, url):
    require(url.endswith('symbol='+code), 'Sina URL')
    text = path.read_text(encoding='utf8')
    packet = re.search(r'var _'+code.lower()+r'=\((\[.*\])\);', text, re.S)
    data = mapped(json.loads(packet[1]), 'd')
    require(list(data) == sorted(date.fromisoformat(d).isoformat() for d in data), 'LC dates')
    return data


def market(home, paths, urls):
    known = mapped(read(lo.FUTURES)['files'], 'name')
    raw, checked = {}, 0
    for code in OLD:
        name = 'sina_'+code.lower()+'.txt'
        file = home/'补采_期货'/name
        require(digest(file) == known[name]['sha256'], 'Old bar hash')
        raw[code] = bars(file, code, known[name]['url'])
    for code in [*OLD[-3:], *ADDED, 'LC2701']:
        key = 'sina'+code[-4:]
        fresh = bars(paths[key], code, urls[key])
        if code in OLD:
            require(fresh == raw[code], 'All overlapping dates and fields')
            checked += len(fresh)
        else:
            raw[code] = fresh
    # LC2701 may confirm a printed quote, but cannot change the calendar.
    original = sorted(set().union(*(raw[c] for c in OLD)))
    expanded = sorted(set().union(*(raw[c] for c in OLD+ADDED)))
    require([d for d in expanded if d <= original[-1]] == original, 'Original union unchanged')
    cal = {}
    for i, t in enumerate(T, 1):
        first = [d for d in expanded if d[:7] == t][:10]
        require(len(first) == 10, 'Too few dates')
        d = first[-1]
        delivery, nxt = f'LC26{i:02}', f'LC26{i+1:02}'
        misses = [x for x in first if x not in raw[delivery]]
        supporting = [c for c in OLD+ADDED if all(x in raw[c] for x in first)]
        require(nxt in supporting, 'Next-contract rank check')
        price, settle, ok = lo.quote(raw[nxt][d])
        cal[t] = dict(month=t, day=d, next_session=expanded[expanded.index(d)+1],
                      delivery=delivery, missing_delivery=' '.join(misses), delivery_end=max(raw[delivery]),
                      full_prefix=len(supporting), contract=nxt, old_rank=d in original,
                      old_quote=nxt in OLD and d in original, close=price, settle=settle, settle_ok=ok)
    return cal, raw, checked


def spot_line(text, close_by_contract):
    """Printed level is mandatory. A spread is a consistency check, never a source of P."""
    level = re.findall(r'国产电池级碳酸锂\(Li2CO3≥99\.5%\)(上涨|下跌)\d+元至(\d+)元/吨', text)
    result = dict(move='', level=None, front='', front_close=None, quoted_basis=None,
                  match_close=False, identity=False, usable=False)
    if not level:
        require('国产电池级碳酸锂' not in text, 'Unrecognised quotation')
        return result
    (move, p), = level
    (front, c), = re.findall(r'期货主力合约(LC\d{4})收(?:[涨跌].{0,9}?至|于)(\d+)元/吨', text)
    b, = re.findall('SMM电池级碳酸锂均价-'+front+r'的基差为(-?\d+)元/吨', text)
    ok, identity = int(c) == close_by_contract(front), int(p)-int(c) == int(b)
    return dict(move=move, level=int(p), front=front, front_close=int(c), quoted_basis=int(b),
                match_close=ok, identity=identity, usable=ok and identity)


def notes(paths, urls, cal, raw, spot):
    from bs4 import BeautifulSoup
    def page(k):
        return BeautifulSoup(paths[k].read_bytes(), 'html.parser')
    entries = set()
    for j in range(1, 26):
        for a in page('hcList'+str(j)).find_all('a', href=True):
            entries.add((urljoin('https://www.hicend.com', a['href']), a.get_text(strip=True)))
    hc = {}
    for t, item in cal.items():
        day, note = item['day'], item['next_session']
        d = date.fromisoformat(note)
        key = 'morning'+d.strftime('%m%d')
        url = urls[key]
        require((url, d.strftime('%Y%m%d')+'海证期货研究所早评'+note) in entries, 'Report directory')
        pages = [''.join(p.split()) for p in pdf.pages(paths[key])]
        require(f'{d.year}年{d.month}月{d.day}日' in pages[0], 'Next session PDF date')
        number = next((n for n, p in enumerate(pages, 1) if '国产电池级碳酸锂' in p), None)
        check = spot_line(''.join(pages), lambda k: lo.quote(raw[k][day])[0])
        comparison = None
        if check['level'] and day in spot:
            comparison = abs(check['level']-spot[day]) < 1.e-6
        hc[t] = dict(month=t, day=day, label=note, url=url, page=number, **check, book_equal=comparison)
    ya, smm = (''.join(page(k).get_text(strip=True).split()) for k in ('yajul', 'smmjul'))
    price, = re.findall(r'SMM电池级碳酸锂7月14日报价(\d+)（0）', ya)
    jul = hc[TARGETS[0]]
    require('永安研究丨晨会纪要20260715' in ya and '7月14日碳酸锂现货价格持平' in smm and
            '今日SMM电池级碳酸锂现货价格较前一工作日持平' in smm and
            jul['day'] == '2026-07-14' and int(price) == jul['level'] and jul['move'] == '下跌',
            'July level matches, change description conflicts')
    return hc


def survey(base, paths, urls, prior):
    from bs4 import BeautifulSoup
    index = base/'改期与市场_20261225/调查扩展A/原件/lithium1.html'
    require(digest(index) == read(steel.se.REG)['discovery'][0]['sha256'], 'Survey directory')
    links = {a.get('href') for a in BeautifulSoup(index.read_bytes(), 'html.parser').select('a')}
    result = {}
    for t in T[5:]:
        key = 'steel'+t[-2:]
        page = BeautifulSoup(paths[key].read_bytes(), 'html.parser')
        title = 'Mysteel数据：中国碳酸锂库存（'+t.replace('-', '.')+'）_我的钢铁网'
        stamp, = re.findall(r'2026-\d\d-\d\d \d\d:\d\d', page.get_text(' ', strip=True))
        body = page.select_one('#article-content')
        require(urls[key] in links and page.title.get_text(strip=True) == title
                and stamp[:7] > t and body.select_one('.ai-summary'), 'Dated stock page')
        # Ignore generated summaries, including on pages without an accessible article.
        stock = steel.amount(body, t) if body.find_all('p', recursive=False) else None
        if t == T[5]:
            require(float(prior[t]['mysteel']) == stock and prior[t]['published'] == stamp
                    and prior[t]['stock_url'] == urls[key], 'June stock overlap')
        result[t] = dict(month=t, url=urls[key], published=stamp, stock=stock,
                         status='printed' if stock else 'no_direct_paragraph')
    return result


def latest(observations, day):
    """Return the latest verified adjacent change and the latest visible page label."""
    eligible = [t for t, row in observations.items() if row['published'][:10] < day]
    pairs = [(a, b) for a, b in zip(T, T[1:]) if a in eligible and b in eligible and
             observations[a]['stock'] is not None and observations[b]['stock'] is not None]
    if not pairs:
        return None, None, max(eligible, default=None)
    a, b = pairs[-1]
    return b, log(observations[b]['stock']/observations[a]['stock']), max(eligible)


def compare(prior, route, spot, cpi, raw, cal, hc, inventory):
    for t in T[:6]:
        item = cal[t]
        h = prior[t]
        require(item['day'] == h['day'] and item['contract'] == h['contract'] and
                item['close'] == float(h['close']) and item['settle'] == float(h['settle']),
                'Previous exact LC quotation')
        close(spot[item['day']], float(h['spot']))
        close(float(cpi[t]['cpi_chain_2020_01']), float(h['cpi']))
    known = {T[4]:dict(stock=float(prior[T[4]]['mysteel']), published=prior[T[4]]['published']),
             **inventory}
    ledger, changes = [], []
    last_joint = True
    for a, t in zip(T[5:], TARGETS):
        h, item, prev = hc[t], cal[t], cal[a]
        day, code = item['day'], item['contract']
        q_row = route[t]
        q = sum(int(q_row[k]) for k in ('sc', 'mica', 'salt')) if q_row['status'] == 'paired' else None
        i, old = known[t]['stock'], known[a]['stock']
        p = spot.get(day)
        printed, visible_di, label = latest(known, day)
        joint = bool(item['old_quote'] and p and q and i)
        ledger.append(dict(month=t, day=day, contract=code, original_f=item['old_quote'],
                           expanded_f=item['close'], settlement=item['settle'], book_p=p,
                           original_q=q, q_report=q_row['issued'], q_posted=q_row['posted'],
                           q_status=q_row['status'], stock=i, published=known[t]['published'],
                           latest_page=label, latest_change=printed, latest_di=visible_di,
                           cpi=float(cpi[t]['cpi_chain_2020_01']), cpi_release=cpi[t]['latest_release_date'],
                           joint_level=joint, joint_change=joint and last_joint))
        last_joint = joint
        bridge = lo.quote(raw[code][prev['day']])[0]
        same = log(item['close']/bridge)
        di = log(i/old) if i and old else None
        inflation = log(float(cpi[t]['cpi_chain_2020_01'])/float(cpi[a]['cpi_chain_2020_01']))
        # No substituted June level, and no spot change when either note failed its check.
        alt = h['level'] if h['usable'] else None
        before = hc[a]['level'] if hc[a]['usable'] else None
        basis = log(item['close']/alt) if alt else None
        dp, db, roll = None, None, None
        if alt and before:
            dp = log(alt/before)-inflation
            db = basis-log(prev['close']/before)
            roll = log(bridge/prev['close'])
            close(db, same+roll-inflation-dp)
        changes.append(dict(month=t, day=day, prev_day=prev['day'], contract=code,
                            bridge=bridge, same_return=same, stock_change=di,
                            inventory_agrees=di*same > 0 if di is not None else None, cpi_change=inflation,
                            hc_spot=alt, hc_basis=basis, hc_settlement_basis=log(item['settle']/alt) if alt else None,
                            hc_real_dp=dp, hc_db=db, roll=roll))
    return ledger, changes


def counts(data):
    def pair(x, y):
        s = [r[x]*r[y] for r in data if r[x] is not None and r[y] is not None]
        return dict(n=len(s), same=sum(a > 0 for a in s), opposite=sum(a < 0 for a in s),
                    zero=sum(a == 0 for a in s))
    return dict(future_stock=pair('same_return', 'stock_change'),
                alternative_dp_db=pair('hc_real_dp', 'hc_db'),
                alternative_dp_same_future=pair('hc_real_dp', 'same_return'))


def build(base, book, run, out):
    private_directory(out)
    paths, urls = archives(run/'后段核对来源A')
    prior = mapped(rows(run/'市场A/monthly.csv', read(PRIOR)['local_sha256']['monthly.csv']), 'month')
    route = mapped(rows(run/'工艺延后A/th_targets.csv', read(ROUTES)['local_sha256']['th_targets.csv']), 'month')
    require(list(prior) == months('2024-05', '2026-06') and list(route) == TARGETS, 'Signed inputs')
    spot, cpi = book_and_cpi(book)
    cal, raw, checked = market(base/'第一阶段_产业依据与方程检验/研究复核', paths, urls)
    hc = notes(paths, urls, cal, raw, spot)
    inventory = survey(base, paths, urls, prior)
    ledger, data = compare(prior, route, spot, cpi, raw, cal, hc, inventory)
    cover = {k:sum(bool(r[k]) for r in ledger) for k in
             ('original_f', 'expanded_f', 'book_p', 'original_q', 'stock', 'joint_level', 'joint_change')}
    result = dict(sha256_lf=fingerprints(FILES), targets=TARGETS, receipts=len(paths), coverage=cover,
                  last_book=max(spot), rank_days=[cal[t]['day'] for t in TARGETS], repeated_bars=checked,
                  delivery_prefix_misses=[cal[t]['missing_delivery'] for t in TARGETS],
                  supporting_calendars=[cal[t]['full_prefix'] for t in TARGETS],
                  settlement_flags=sum(not cal[t]['settle_ok'] for t in TARGETS),
                  pages=[r['published'] for r in inventory.values()],
                  latest_page=[r['latest_page'] for r in ledger], latest_change=[r['latest_change'] for r in ledger],
                  cpi_later=sum(r['cpi_release'] > r['day'] for r in ledger),
                  retrospective_notes=dict(label=[hc[t]['label'] for t in TARGETS],
                      prior_book_matches=[t for t in T[:6] if hc[t]['book_equal']],
                      prior_book_conflicts=[t for t in T[:6] if hc[t]['book_equal'] is False],
                      identity_conflicts=[t for t in T if hc[t]['level'] and not hc[t]['identity']],
                      missing=[t for t in T if not hc[t]['level']],
                      eligible=sum(hc[t]['usable'] for t in TARGETS),
                      july_level_confirms=True, july_change_conflicts=True),
                  diagnostic=counts(data), joint_extended=bool(cover['joint_change']), fitted=False)
    return finish(out, result, dict(zip(TABLES, [ledger, cal.values(), hc.values(), inventory.values(), data],
                                        strict=True)))


def validate(v):
    check_hashes(v, FILES)
    require(v['targets'] == TARGETS and v['receipts'] == len(protocol()) and
            v['coverage'] == dict(original_f=2, expanded_f=5, book_p=0, original_q=1, stock=2,
                                  joint_level=0, joint_change=0) and not v['joint_extended'] and not v['fitted'],
            'Original support')
    require(v['last_book'] == '2026-06-12' and v['rank_days'] == [
            '2026-07-14','2026-08-14','2026-09-14','2026-10-21','2026-11-13'] and
            v['delivery_prefix_misses'] == ['2026-07-07','2026-08-11','','',''] and
            v['supporting_calendars'] == [5,4,4,3,2] and v['settlement_flags'] == 0
            and v['repeated_bars'] == 724, 'Contract checks')
    require(v['pages'] == ['2026-07-06 17:12','2026-08-07 18:40','2026-09-07 17:24',
                            '2026-10-10 16:55','2026-11-06 11:33','2026-12-02 10:00']
            and v['latest_page'] == T[5:10] and v['latest_change'] == T[5:8]+[T[7]]*2
            and v['cpi_later'] == 5, 'Publication clocks')
    note = v['retrospective_notes']
    require(note == dict(label=['2026-07-15','2026-08-17','2026-09-15','2026-10-22','2026-11-16'],
                         prior_book_matches=[T[0],T[1],T[4]], prior_book_conflicts=T[2:4],
                         identity_conflicts=[T[3]], missing=[T[5]], eligible=5,
                         july_level_confirms=True,july_change_conflicts=True), 'Separate note series')
    for k, n in (('future_stock',2), ('alternative_dp_db',4), ('alternative_dp_same_future',4)):
        g = v['diagnostic'][k]
        require(g['n'] == n == g['same']+g['opposite']+g['zero'] and min(g.values()) >= 0,
                'Adjacent direction counts')
    require(set(v['local_sha256']) == set(TABLES) and
            all(re.fullmatch('[a-f0-9]{64}', h) for h in v['local_sha256'].values()), 'Private file hashes')
    return v


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    for k in ('base', 'book', 'run', 'out'):
        parser.add_argument('--'+k, type=Path, required=True)
    parser.add_argument('--publish', action='store_true')
    args = parser.parse_args()
    report = validate(build(args.base, args.book, args.run, args.out))
    if args.publish:
        write_json(OUT, report)
    print(report['coverage'], report['diagnostic'])
