"""#550. Solve forward after replacing only the announced production-plan input."""
import argparse
from copy import copy
from datetime import datetime
from pathlib import Path
from types import MethodType

import numpy as np

from . import (delivery_informed as old, delivery_history_market as market,
               delivery_update_verify as verify)
from .record import (ROOT, read, require, check_hashes, digest, fingerprints,
                     private_directory, write_json)

REG = ROOT/'references/lc_evidence_delivery_update_20261226.json'
FILES = list(dict.fromkeys([*old.FILES,*market.FILES,*verify.FILES,REG,Path(__file__).resolve()]))
DAYS = tuple(market.seq.DAYS)


def roots(state,ratio,alpha):
    require(np.isfinite(ratio) and ratio>0 and alpha in (.5,1.),'Positive survey ratio')
    entry = state.copy()
    target = state[:,4]*ratio
    entry[:,17] = target if alpha==1. else .5*(state[:,17]+target)
    require((entry[:,17]>0).all(),'Admissible plans')
    return entry


def states(tree,controls):
    x = [tree.entry.copy()]
    for w in controls[:-1]:
        x.append(tree.move(x[-1],tree.allocation(x[-1],w)).reshape(-1,tree.ns))
    return x


def forward(t,entry,seed):
    """No modification to the original tree's methods, coefficients or stopping rules."""
    model = copy(t)
    model.entry = entry
    model.state = MethodType(states,model)
    model.depth = len(seed)-1
    with old.h.speed.accelerated(model) as counters:
        x,v = model.correct(model.depth,[z.copy() for z in seed])
    return x,v,model.trace,counters


def system(base,ix,mode,edition):
    require(read(REG)['id']==550 and len(DAYS)==22,'Registered experiments')
    t,info,news,archive,indices,stamp = old.system(base.parent,base,ix,mode,edition)
    path = old.b.group(base/'实报排产544',ix,mode,old.a.H)
    first,review = read(path/'index.json'),read(path/'review.json')
    items = first['events']
    signed = {(z['month'],z['pair']):z for z in items}
    require(first==dict(**stamp,events=items) and len(items)==168
            and list(signed)==[(m,k) for m in sorted(news) for k in range(8)]
            and review==dict(edition='B',first=digest(path/'index.json'),accepted=168)
            and all(z['passed'] for z in items),'Entire confirmed origin #544')
    panel = market.seq.market.panel(base.parent,edition)
    ratios = {d:float(np.exp(panel[d]['g'])) for d in DAYS}
    stamp2 = dict(id=550,ix=ix,mode=mode,inputs=review,sha256_lf=fingerprints(FILES))
    def source(d,k):
        m,layer = market.opening(d)
        j = layer-1
        require(d in news[m]['dates'] and news[m]['layers'][d]==j-1 and j in (1,2),
                'Preserve the published announcement clock')
        role,tree = old.process(t,archive,info,news,indices,stamp,path,m,k,'read')
        require(role==signed[m,k] and tree is not None,'Original signed controls')
        x,v = tree
        require(len(v)==5 and t.measure(x[j:],v[j:])['limit']<=old.b.K['raw'],
                'The unaltered forest passes the unchanged equations')
        key = dict(**stamp2,opening=m,day=d,pair=k,layer=j,ratio=ratios[d],
                   original=role['events'][-1]['receipt'])
        return key,x,v
    return t,source,stamp2,info,panel


def attempt(t,folder,x,v,key):
    private_directory(folder)
    j,r = key['layer'],key['ratio']
    record = dict(key=key,passed=False,steps=[])
    warm = v[j:]
    for label,alpha in (('direct',1.),('mid',.5),('retry',1.)):
        note = dict(label=label)
        record['steps'].append(note)
        try:
            entry = roots(x[j],r,alpha)
            with np.errstate(all='raise',under='ignore'):
                X,V,trace,counters = forward(t,entry,warm)
            name = folder/(label+'.npz')
            note.update(artifact=old.a.s.deep.snapshot(name,X,V),trace=trace,counters=counters)
            if alpha!=1.:
                if trace[-1]['limit']>old.b.K['raw']:
                    break
                warm = V
                continue
            report = verify.verify(t,x,v,X,V,j,r)
            note['review'] = report
            if report['passed']:
                record.update(passed=True,selected=label)
                break
        except (ValueError,AssertionError,RuntimeWarning,ArithmeticError,np.linalg.LinAlgError) as exc:
            note.update(failure=type(exc).__name__,detail=str(exc)[:250])
            if alpha!=1.:
                break
    write_json(folder/'audit.json',record)


def load(t,folder,x,v,key,replay):
    record = read(folder/'audit.json')
    entries = record['steps']
    require(record['key']==key and type(record['passed']) is bool and 1<=len(entries)<=3
            and [z['label'] for z in entries]==['direct','mid','retry'][:len(entries)],
            'Dated full input and fixed solver order')
    j,r = key['layer'],key['ratio']
    selected = None
    for z in entries:
        label = z['label']
        target = folder/(label+'.npz')
        require(('artifact' in z)==target.is_file(),'All computed witnesses retained')
        if not target.is_file():
            require('failure' in z,'Explicit failed attempt')
            continue
        require(digest(target)==z['artifact'],'Unmodified solution')
        if label=='mid' or 'failure' in z:
            continue
        with np.load(target,allow_pickle=False) as f:
            require(set(f.files)=={c+str(n) for n in range(5-j) for c in 'xv'},'Complete forest')
            X,V = [[f[c+str(n)] for n in range(5-j)] for c in 'xv']
        reference = roots(x[j],r,1.)
        for w,level in enumerate(X):
            old.h.cv.rr.close(level,reference,1.e-11)
            if w<len(V)-1:
                reference = t.move(level,t.allocation(level,V[w])).reshape(-1,t.ns)
        check = z['review']
        require(z['trace'][-1]['limit']==check['limit'] and
                check['scan']['branches']==16*sum(8**h for h in range(j,4)),'Original scope')
        if replay:
            require(check==verify.verify(t,x,v,X,V,j,r),'Frozen independent replay')
        if check['passed']:
            require(z is entries[-1] and record.get('selected')==label,'First accepted full target')
            selected = X,V
    require(record['passed']==(selected is not None) and
            record['passed']==('selected' in record),'All failed cases retained')
    return record,selected


def group(dest,ix,mode,lane):
    return dest/f'i{ix}_{mode}'/f'lane{lane}'


def run(base,dest,ix,mode,lane,action,stop=None):
    path = group(dest,ix,mode,lane)
    require(not path.resolve().is_relative_to(ROOT) and path.resolve().is_relative_to(base.resolve())
            and (action!='run' or not path.exists()),'Separate private destination')
    t,source,stamp,_,_ = system(base,ix,mode,'B' if action=='verify' else 'A')
    items = []
    for d in DAYS:
        for k in range(lane,8,2):
            key,x,v = source(d,k)
            p = path/d/f'pair{k}'
            if action=='run' or (action=='resume' and not (p/'audit.json').exists()):
                attempt(t,p,x,v,key)
            record,_ = load(t,p,x,v,key,action=='verify')
            items.append(dict(day=d,pair=k,passed=record['passed'],receipt=digest(p/'audit.json')))
            print('record',action,ix,mode,lane,d,k,record['passed'],len(record['steps']),
                  datetime.now().isoformat(),flush=True)
            if stop and len(items)>=stop:
                return
    index = dict(**stamp,lane=lane,items=items)
    require(len(items)==88 and stamp['sha256_lf']==fingerprints(FILES),'All matched cases')
    if action!='verify' and not (path/'index.json').exists():
        write_json(path/'index.json',index)
    require(index==read(path/'index.json'),'Reconstructed manifest')
    if action=='verify':
        seal = dict(first=digest(path/'index.json'),edition='B',accepted=sum(z['passed'] for z in items))
        if not (path/'review.json').exists():
            write_json(path/'review.json',seal)
        require(seal==read(path/'review.json'),'Same independent manifest')
    print('verified',action,ix,mode,lane,len(items),sum(z['passed'] for z in items),flush=True)


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    for name in ('base','dest'):
        cli.add_argument('--'+name,type=Path,required=True)
    cli.add_argument('--ix',type=int,choices=(1,3),required=True)
    cli.add_argument('--mode',choices=('free','near'),required=True)
    cli.add_argument('--lane',type=int,choices=(0,1),required=True)
    cli.add_argument('--action',choices=('run','verify','resume'),required=True)
    cli.add_argument('--stop',type=int,help='Unsealed prefix only')
    run(**vars(cli.parse_args()))
