"""Retain the first failure of each sequence as well as the unfiltered finite solutions."""
import argparse
from itertools import product
from pathlib import Path
import numpy as np
from . import live_timed_verify as direct
from .record import VERIFY,finish,require,private_directory,write_json,digest,check_hashes,fingerprints
src = direct.timed
P = src.P
OUT = VERIFY/src.DOC.name
FILES = list(dict.fromkeys([*direct.FILES,Path(__file__).resolve()]))


def design():
    return list(product(P['entries'],P['modes'],P['terms']))


def first(t,x,v):
    z = t.allocation(x[1],v[1])
    periods = {k:z[k] for k in ('spot','forward','q','inv','physical')}
    if t.extra:
        periods['down'] = z['down']
    signals = t.m.eps[1::2,:2]
    return {k:dict(minimum=float(a.min()),maximum=float(a.max()),mean=float(a.mean()),
                   demand=float(a@signals[:,0]/8),cost=float(a@signals[:,1]/8)) for k,a in periods.items()}


def collect(run,local,parts,timing,folder,dest):
    private_directory(dest)
    records,rows,details = [],[],[]
    for ix,mode,term in design():
        t = src.system(run,local,parts,timing,ix,mode,term)
        for d in P['horizons']:
            path = folder/f's{ix:02}'/mode/term/f'd{d}'
            a,v = src.inspect(t,path,d)
            item = dict(ix=ix,mode=mode,term=term,depth=d,passed=a['passed'],
                        archive=digest(path/'audit.json'),iterations=max(0,len(a['trace'])-1))
            if v is not None:
                x = t.state(v)
                r = src.verify(t,x,v)
                require(all(a[u]==b for u,b in r.items()),'Conditional reproduction')
                item.update(raw=max(r['errors']['raw']),normalized=max(r['errors']['score']),
                            full=r['full'],capacity=[b['any'] for b in r['cap']],
                            conflicts=[b['bad'] for b in r['stock']],zero=[b['zero'] for b in r['stock']],
                            root=r['root'],transition=r['transition'],room=r['room'],
                            positions=[b['active'] for b in r['limits']],scale=r['ratios'],
                            expanded=r['expanded'],artifact=a['artifact'])
                if a['passed']:
                    cert = direct.verify(t,path)
                    require(cert['verified'] and cert['branches']==r['expanded'],'Independent check')
                    details.append(cert)
                    item.update(independent=max(cert['maxima'].values()),first=first(t,x,v) if d>1 else None)
            else:
                item['failure'] = a['exception']
            rows.append(dict(ix=ix,mode=mode,term=term,depth=d,passed=int(a['passed']),
                             error=item.get('raw',''),maximum=item.get('normalized',''),
                             code=item.get('failure','')))
            print(ix,mode,term,d,item['passed'],flush=True)
            records.append(item)
            if not a['passed']:
                break
    write_json(dest/'audit16.json',details)
    return finish(dest,dict(sha256_lf=fingerprints(FILES),plan=P,rows=records,verified=len(details),
                            independent=digest(dest/'audit16.json'),estimated=False),{'conditional.csv':rows})


def validate(r):
    check_hashes(r,FILES)
    cases = r['rows']
    require(r['plan']==P and not r['estimated'] and r['verified']==sum(a['passed'] for a in cases)
            and set((a['ix'],a['mode'],a['term']) for a in cases)==set(design()),'Inventory')
    for c in design():
        x = [a for a in cases if (a['ix'],a['mode'],a['term'])==c]
        require([a['depth'] for a in x]==list(range(1,len(x)+1)) and all(a['passed'] for a in x[:-1])
                and (len(x)==5 or not x[-1]['passed']),'All attempts up to first failure')
        for a in x:
            if a['passed']:
                require(not any(a['conflicts']) and max(a['raw'],a['normalized'],a['full'],a['independent'])<=1e-8
                        and a['room']>0 and a['expanded']==16*(8**a['depth']-1)//7 and
                        (a['depth']>1)==bool(a['first']),'Eligible dynamics')
    return r


if __name__=='__main__':
    p = argparse.ArgumentParser()
    for name in ('run','local','timing','folder','dest'):
        p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--parts',type=int,required=True)
    p.add_argument('--public',action='store_true')
    args = vars(p.parse_args())
    public = args.pop('public')
    r = validate(collect(**args))
    if public:
        write_json(OUT,r)
