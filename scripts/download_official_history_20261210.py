"""Download and replay official public sources for the 2026-12-10 intake.

Dependencies: requests and beautifulsoup4. Use a dedicated staging directory.
The log records each HTTP attempt. Raw bodies stay intact for offline replay.
"""
import argparse
import hashlib
import json
import re
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timezone
from pathlib import Path
from threading import Lock
from urllib.parse import urljoin, urlparse

import requests
from bs4 import BeautifulSoup

NBS_INDEX = 'https://www.stats.gov.cn/sj/zxfb/'
NBS_SEARCH = 'https://api.so-gov.cn/query/s'
MOF = 'https://yield.chinabond.com.cn/cbweb-czb-web/czb/historyQuery'
UN = 'https://comtradeapi.un.org/public/v1/preview/C/M/HS'
SAFE_ARCHIVE = 'https://www.safe.gov.cn/safe/2020/1218/17833.html'
SAFE_QUERY = 'https://www.safe.gov.cn/AppStructured/hlw/RMBQuery.do'
NBS_DOCUMENTS = {
    ('cpi','2024-07'): 'https://www.stats.gov.cn/sj/zxfb/202408/t20240809_1955948.html',
    ('ppi','2024-07'): 'https://www.stats.gov.cn/sj/zxfb/202408/t20240809_1955949.html',
    ('ppi','2024-01'): 'https://www.stats.gov.cn/sj/zxfb/202402/t20240208_1947624.html',
}
TOPICS = {'cpi': '居民消费价格', 'ppi': '工业生产者出厂价格'}
LOCK = Lock()


def months(end):
    return [f'{year}-{month:02}' for year in range(2020, int(end[:4])+1)
            for month in range(1, 13) if f'{year}-{month:02}' <= end]


def get(out, key, url, params=None, *, method='GET', form=None, retries=1):
    """Return bytes for HTTP 200; keep failed response bytes in the staging log."""
    target = out / key
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        return target.read_bytes()
    for attempt in range(retries+1):
        started = datetime.now(timezone.utc).isoformat()
        record = dict(file=key, method=method, url=url, params=params, form=form,
                      started_utc=started, attempt=attempt+1, http_status=None)
        body = None
        delay = 2 ** (attempt + 1)
        try:
            with requests.request(method, url, params=params, data=form, timeout=(8, 25)) as response:
                body = response.content
                record.update(http_status=response.status_code, final_url=response.url,
                              content_type=response.headers.get('Content-Type'),
                              sha256=hashlib.sha256(body).hexdigest(), bytes=len(body))
                if response.headers.get('Retry-After', '').isdigit():
                    delay = max(delay, int(response.headers['Retry-After']))
        except requests.RequestException as error:
            record['error'] = str(error)
        ok = record['http_status'] == 200
        if body is not None:
            raw = target if ok else target.with_name(target.name + f'.http{record["http_status"]}.{attempt+1}')
            raw.write_bytes(body)
            record['response_file'] = raw.relative_to(out).as_posix()
        with LOCK, (out / 'download_log.jsonl').open('a', encoding='utf-8') as log:
            log.write(json.dumps(record, ensure_ascii=False) + '\n')
        if ok:
            return body
        if record['http_status'] not in {None, 429, 500, 502, 503, 504} or delay > 60:
            return None
        if attempt < retries:
            time.sleep(delay)
    return None


def nbs_match(title):
    hit = re.match(r'\s*(20\d{2})年\s*(\d{1,2})月份?', title)
    if not hit:
        return None
    for kind, topic in TOPICS.items():
        if topic in title and ('同比' in title or '环比' in title):
            return kind, f'{hit[1]}-{int(hit[2]):02}'
    return None


def nbs(out, end, index_pages):
    periods = months(end)
    tasks = [(kind, month) for kind in TOPICS for month in periods]
    def listing(page):
        url = urljoin(NBS_INDEX, 'index.html' if page == 0 else f'index_{page}.html')
        raw = get(out, f'nbs_discovery/list_{page:02}.html', url)
        soup = BeautifulSoup(raw or b'', 'html.parser', from_encoding='utf-8')
        return [(nbs_match(a.get_text(' ', strip=True)), urljoin(url, a['href']))
                for a in soup.find_all('a', href=True)]
    candidates = {}
    with ThreadPoolExecutor(max_workers=4) as pool:
        for links in pool.map(listing, range(index_pages)):
            for match, url in links:
                if match and match[1] in periods and urlparse(url).hostname == 'www.stats.gov.cn':
                    candidates.setdefault(match, url)
        print(f'NBS: {len(candidates)} index candidates for {len(tasks)} publications', flush=True)
        def article(key):
            kind, month = key
            url = NBS_DOCUMENTS.get(key) or candidates.get(key)
            if not url:
                year, number = month.split('-')
                query = f'{year}年{int(number)}月份{TOPICS[kind]}同比'
                body = get(out, f'nbs_discovery/{kind}_{month}.json', NBS_SEARCH, method='POST',
                           form=dict(siteCode='bm36000002', tab='', qt=query, page=1, pageSize=20, ie=''))
                try:
                    entries = json.loads(body or b'{}').get('resultDocs') or []
                except ValueError:
                    entries = []
                for entry in entries:
                    row = entry.get('data', entry)
                    maybe = row.get('url', '').replace('http://', 'https://', 1)
                    if (nbs_match(row.get('titleO') or '') == key
                        and urlparse(maybe).hostname == 'www.stats.gov.cn'):
                        url = maybe
                        break
            if url:
                get(out, f'nbs_monthly_price_indices_raw/{kind}_{month}.html', url)
        list(pool.map(article, tasks))


def bond(out, end):
    stop = date.fromisoformat(end)
    for year in range(2020, stop.year+1):
        start, finish = date(year, 1, 1), min(date(year, 12, 31), stop)
        params = dict(startDate=start.isoformat(), endDate=finish.isoformat(),
                      gjqx='0.25,0.5,1', locale='en_US', qxmc=1)
        get(out, f'chinabond_mof_raw/mof_{year}.json', MOF, params, method='POST')
        print(f'ChinaBond MOF: requested {start} to {finish}', flush=True)


def comtrade(out, end, start):
    """One period and one flow at a time, using the documented preview endpoint."""
    for month in months(end):
        if month < start:
            continue
        for flow in ('M', 'X'):
            params = dict(period=month.replace('-', ''), reporterCode=156, partnerCode=0,
                          cmdCode='283691', flowCode=flow, motCode=0, customsCode='C00',
                          partner2Code=0, maxRecords=500)
            key = f'un_comtrade_hs283691_monthly_raw/{month}_{flow}.json'
            result = get(out, key, UN, params, retries=2)
            if result is None:
                # Honor service limits and authorization failures before further requests.
                logs = (out / 'download_log.jsonl').read_text(encoding='utf-8').splitlines()
                last = next(json.loads(line) for line in reversed(logs)
                            if json.loads(line)['file'] == key)
                if last['http_status'] in (401, 403, 429):
                    print(f'UN: stopped, HTTP {last["http_status"]} at {month}/{flow}', flush=True)
                    return
            time.sleep(1)


def safe(out, end):
    raw = get(out, 'safe_fx_raw/archive.html', SAFE_ARCHIVE)
    soup = BeautifulSoup(raw or b'', 'html.parser', from_encoding='utf-8')
    files = [a['href'] for a in soup.find_all('a', href=True)
             if re.search(r'1994.?2025', a.get_text()) and a['href'].endswith('.xlsx')]
    if len(files) != 1:
        raise ValueError('Expected one official 1994–2025 workbook')
    get(out, 'safe_fx_raw/rmb_parity_1994_2025.xlsx', urljoin(SAFE_ARCHIVE, files[0]))
    get(out, 'safe_fx_raw/rmb_parity_2026.html', SAFE_QUERY,
        dict(startDate='2026-01-01', endDate=end, queryYN='true'))


def probe(out):
    """Probe official public entry points with normal TLS verification."""
    targets = {
        'nbs_portal': 'https://data.stats.gov.cn/',
        'nbs_bulk': 'https://data.stats.gov.cn/easyquery.htm?m=QueryData&dbcode=hgyd',
        'customs_statistics': 'https://stats.customs.gov.cn/',
        'customs_service': 'https://online.customs.gov.cn/',
        'mof_history': 'https://yield.chinabond.com.cn/cbweb-czb-web/czb/showHistory?locale=en_US',
        'un_api_docs': 'https://comtrade.un.org/en/api-docs',
        'safe_parity': 'https://www.safe.gov.cn/safe/rmbhlzjj/index.html',
    }
    for name, url in targets.items():
        get(out, f'connectivity/{name}.html', url, retries=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', choices=['nbs', 'bond', 'un', 'safe', 'probe'])
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--end-month', default='2026-11')
    parser.add_argument('--end-date', default='2026-12-10')
    parser.add_argument('--start-month', default='2020-01')
    parser.add_argument('--index-pages', type=int, default=67)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.source == 'nbs':
        nbs(args.out, args.end_month, args.index_pages)
    elif args.source == 'bond':
        bond(args.out, args.end_date)
    elif args.source == 'un':
        comtrade(args.out, args.end_month, args.start_month)
    elif args.source == 'safe':
        safe(args.out, args.end_date)
    else:
        probe(args.out)


if __name__ == '__main__':
    main()
