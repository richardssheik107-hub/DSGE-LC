"""Fetch dated public evidence, without credentials, privately and without replacement."""
import argparse
from datetime import datetime,timezone
from pathlib import Path

from .record import ROOT,digest,require,write_json,read


def fetch(name,url,out):
    import requests
    def now():
        return datetime.now(timezone.utc).isoformat(timespec='seconds')
    finished=out/(name+'.json')
    if finished.exists():
        z=read(finished)
        require(z['url']==url and z['sha256']==digest(out/z['file']),'Cached response changed')
        return z
    log=[]
    suffix='.pdf' if url.lower().endswith('.pdf') else '.html'
    for i in range(3):
        row=dict(url=url,utc=now())
        try:
            r=requests.get(url,timeout=15)
        except requests.RequestException as exc:
            row.update(error=type(exc).__name__)
            log.append(row)
            continue
        row.update(status=r.status_code,kind=r.headers.get('Content-Type',''),length=len(r.content),
                   final=r.url)
        log.append(row)
        if r.status_code==200 and len(r.content)>500 and (suffix!='.pdf' or r.content.startswith(b'%PDF')):
            raw=out/(name+suffix)
            with raw.open('xb') as f:
                f.write(r.content)
            row.update(file=raw.name,sha256=digest(raw))
            write_json(finished,dict(**row,previous=log[:-1]))
            return row
        if r.status_code<500:
            break
    write_json(out/(name+'.'+str(datetime.now().timestamp())+'.failed.json'),log)
    return log[-1]


def run(sources,out):
    require(not out.resolve().is_relative_to(ROOT) or out.resolve().is_relative_to(ROOT/'local'),
            'Choose a private location')
    out.mkdir(parents=True,exist_ok=True)
    for name,url in sources.items():
        require(name.isidentifier() and url.startswith('https://'),'Explicit source expected')
        response=fetch(name,url,out)
        print(name,response.get('status',response.get('error')),response.get('length'),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    run({x['key']:x['url'] for x in read(Path(__file__).with_name('early_output_sources.json'))},
        args.out)
