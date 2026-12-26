"""#562. Forecast-clock replay of the five physical extension months only."""
import argparse
from datetime import datetime
from pathlib import Path

from . import delivery_late_inputs as data, delivery_update as new
from .record import ROOT, read, digest, fingerprints, require, write_json

old = new.old
REG = ROOT/'references/lc_evidence_delivery_late_20261226.json'
FILES = list(dict.fromkeys([*new.FILES,*data.FILES,REG,Path(__file__).resolve()]))


def calendar(info,announcements):
    origins = {m for m,w in info.items() if w['where']=='tail'}
    require(len(origins)==5 and origins=={z['month'] for z in announcements.values()}
            and set(announcements)==set(old.a.tail.DATES),'Registered extension only')
    news = {}
    for d in old.a.tail.DATES:
        row = announcements[d]
        m = row['month']
        require(set(row)=={'month','first','cover','ratio','revision'} and
                min(row['ratio'],row['revision'],row['cover'])>0. and info[m]['amount']==row['cover']
                and info[m]['first']==row['first'] and info[m]['dates']==[d],
                'Unchanged reference period and independent first signal')
        # Do not pass the later publication into the first solve.
        news[m] = dict(first=row['first'],dates=[d],cover=row['cover'],ratio=row['ratio'])
    return news


def setup(base,ix,mode,edition):
    t,info,archive,indices,prior = old.h.cv.sol.inputs(base.parent,base,edition,ix,mode)
    announcements = data.inputs(base.parent,edition)
    news = calendar(info,announcements)
    require(read(REG)['id']==562 and old.a.H==4,'Original horizon')
    stamp = dict(prior,id=562,sha256_lf=fingerprints(FILES),leaf=old.h.certificate(t,base))
    def obtain(path,d,k,action):
        m = announcements[d]['month']
        original,w = old.process(t,archive,info,news,indices,stamp,path/'early',m,k,action)
        z = dict(day=d,pair=k,early=original,late=None)
        if w is None:
            return z,None
        x,v = w
        require(t.measure(x[1:],v[1:])['limit']<=old.b.K['raw'],'Intact continuation')
        key = dict(**stamp,opening=m,day=d,pair=k,layer=1,ratio=announcements[d]['revision'],
                   original=original['events'][-1]['receipt'])
        folder = path/'revised'/d/f'pair{k}'
        if action=='run' or (action=='resume' and not (folder/'audit.json').is_file()):
            new.attempt(t,folder,x,v,key)
        r,decision = new.load(t,folder,x,v,key,action=='verify')
        z['late'] = dict(passed=r['passed'],receipt=digest(folder/'audit.json'))
        return z,(x,v,*decision) if decision is not None else None
    return t,obtain,stamp,announcements


def run(base,dest,ix,mode,action):
    path = dest/f'i{ix}_{mode}'
    require(path.resolve().is_relative_to(base.resolve()) and not path.resolve().is_relative_to(ROOT)
            and (action!='run' or not path.exists()),'New private study')
    t,load,stamp,announcements = setup(base,ix,mode,'B' if action=='verify' else 'A')
    log = []
    for d in old.a.tail.DATES:
        for k in range(8):
            r,w = load(path,d,k,action)
            log.append(r)
            print('record',action,ix,mode,d,k,r['early']['passed'],w is not None,datetime.now().isoformat(),flush=True)
    index = dict(**stamp,items=log)
    require(len(log)==40 and stamp['sha256_lf']==fingerprints(FILES),'Complete extension')
    if action!='verify' and not (path/'index.json').exists():
        write_json(path/'index.json',index)
    require(index==read(path/'index.json'),'Same cases and retained failures')
    if action=='verify':
        b = dict(edition='B',first=digest(path/'index.json'),
                 early=sum(z['early']['passed'] for z in log),
                 late=sum(bool(z['late'] and z['late']['passed']) for z in log))
        if not (path/'review.json').exists():
            write_json(path/'review.json',b)
        require(b==read(path/'review.json'),'Same independent receipt')
        print('checked',ix,mode,b['early'],b['late'],flush=True)


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    for k in ('base','dest'):
        cli.add_argument('--'+k,type=Path,required=True)
    cli.add_argument('--ix',choices=(1,3),type=int,required=True)
    cli.add_argument('--mode',choices=('free','near'),required=True)
    cli.add_argument('--action',choices=('run','resume','verify'),required=True)
    run(**vars(cli.parse_args()))
