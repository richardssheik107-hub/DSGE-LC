"""Supplement the original LC archives with public daily bars and two CFA workbooks."""
import argparse
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urljoin

from .position_sources import ROOT as CFA
from .record import digest, private_directory, require, write_json

SINA = 'https://stock2.finance.sina.com.cn/futures/api/jsonp.php/var%20_{0}=/InnerFuturesNewService.getDailyKLine?symbol={1}'
CODES = [f'LC270{i}' for i in range(2, 7)]
BULLETINS = {
    '202606': ('202607/t20260713_89336.html', 'P020260713495443813352.xlsx'),
    '202607': ('202608/t20260812_89938.html', 'P020260812531836965387.xlsx'),
}
URLS = {code+'.txt': SINA.format(code.lower(), code) for code in CODES}
for k, (page, filename) in BULLETINS.items():
    URLS[k+'.html'] = CFA+page
    URLS[k+'.xlsx'] = urljoin(CFA+page, filename)


def acquire(where):
    import requests
    from bs4 import BeautifulSoup

    folder = private_directory(where)
    info = {}
    for name, url in URLS.items():
        if name.endswith('.xlsx') and not info[name[:6]+'.html'].get('ok'):
            info[name] = dict(ok=False, url=url, issue='missing referring page')
            continue
        try:
            r = requests.get(url, timeout=28)
            r.raise_for_status()
            if name.endswith('.html'):
                links = BeautifulSoup(r.content, 'html.parser').find_all('a', href=True)
                require(URLS[name[:6]+'.xlsx'] in {urljoin(url, a['href']) for a in links}, 'CFA link')
            elif name.endswith('.xlsx'):
                require(r.content.startswith(b'PK'), 'Not a workbook')
            else:
                require(('var _'+name[:6].lower()+'=([').encode() in r.content, 'No contract data')
            file = folder/name
            with file.open('xb') as f:
                f.write(r.content)
            info[name] = dict(url=url, ok=True, status=r.status_code, sha256=digest(file),
                              nbytes=len(r.content), utc=datetime.now(timezone.utc).isoformat())
            print(name, 'OK', len(r.content), flush=True)
        except (requests.RequestException, ValueError) as err:
            info[name] = dict(url=url, ok=False, issue=type(err).__name__, status=getattr(
                getattr(err, 'response', None), 'status_code', None))
            print(name, info[name], flush=True)
    write_json(folder/'manifest.json', info)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, required=True)
    acquire(parser.parse_args().out)
