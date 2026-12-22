"""Association attachments for a local, product-specific open interest cross-check."""
import argparse
import datetime
from pathlib import Path
from urllib.parse import urljoin

from .record import digest, read, require, write_json

ROOT = 'https://www.cfachina.org/servicesupport/researchandpublishin/statisticalsdata/monthlytransactiondata/'
URLS = {
    '202312':('202401/t20240102_63316.html','202401/P020240102606849215024.xlsx'),
    '202401':('202402/t20240202_67095.html','202402/P020240202348264782376.xlsx'),
    '202402':('202403/t20240305_68972.html','202403/P020240305331155953032.xlsx'),
    '202412':('202501/t20250107_77901.html','202501/P020250107398710752522.xlsx'),
    '202508':('202509/t20250908_83440.html','202509/P020250908337169889935.xlsx'),
    '202509':('202510/t20251014_84149.html','202510/P020251014328012754751.xlsx'),
    '202512':('202601/t20260109_85987.html','202601/P020260120323145994503.xlsx')}
UNIT = 'https://www.gfex.com.cn/gfex/sytslqhhy/202307/9ad927b8ec4c458594e172fd1ada2a9b.shtml'
SIDE = 'https://edu.xzfutures.cn/upload/file/20200520/1589952606.pdf'


def download(out):
    import requests
    from bs4 import BeautifulSoup
    from .record import ROOT as repo
    require(not out.resolve().is_relative_to(repo),'Keep source files outside project')
    out.mkdir(parents=True,exist_ok=True)
    def get(name,url):
        dest = out/name
        meta = out/(name+'.json')
        if dest.exists():
            known = read(meta)
            require(known['url']==url and known['sha256']==digest(dest),'Cached source')
            return dest.read_bytes()
        r = requests.get(url,timeout=35)
        r.raise_for_status()
        if name.endswith(('.xlsx','.pdf')):
            require(r.content.startswith(b'PK' if name.endswith('.xlsx') else b'%PDF-'),'Source file type')
        with dest.open('xb') as fp:
            fp.write(r.content)
        write_json(meta,dict(url=url,time=datetime.datetime.now().astimezone().isoformat(),sha256=digest(dest)))
        return r.content

    get('investor.pdf',SIDE)
    for key,(a,b) in URLS.items():
        html = BeautifulSoup(get(key+'.html',ROOT+a),'html.parser')
        require(ROOT+b in {urljoin(ROOT+a,x['href']) for x in html.select('a[href]')},'Changed attachment')
        get(key+'.xlsx',ROOT+b)


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--out',type=Path,required=True)
    download(p.parse_args().out)
