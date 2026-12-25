"""Frozen-tree checks of the sixth horizon against its shorter parent."""
import argparse
from pathlib import Path

import numpy as np

from . import live_deep as deep, live_deep_verify as independent
from .record import (VERIFY,read,write_json,require,digest,check_hashes,fingerprints)

OUT = VERIFY/deep.DOC.name
P,T = deep.P,deep.D
FILES = list(dict.fromkeys([*deep.FILES,*independent.FILES,Path(__file__).resolve()]))


def load(t,folder,meta):
    check_hashes(meta,deep.FILES)
    require(meta['source']==t.artifact and meta['depth']==6 and not meta['smoke'] and
            meta['mode']==t.mode and meta['term']==t.closure and
            independent.digest(folder/'solution.npz')==meta['artifact'],'Archived solution')
    with np.load(folder/'solution.npz',allow_pickle=False) as data:
        x,v = [[data[f'{k}{j}'] for j in range(7)] for k in ('x','v')]
    require(np.array_equal(t.center,x[0][0]),'Opening')
    transition = 0.
    for j in range(6):
        for k in range(0,len(v[j]),256):
            sl = slice(k,k+256)
            z = t.allocation(x[j][sl],v[j][sl])
            u = t.move(x[j][sl],z).reshape(-1,t.ns)
            transition = max(transition,independent.peak(x[j+1][8*k:8*k+len(u)]-u))
    require(transition<=1e-11,'State transition')
    result = deep.diagnostics.verify(t,x,v)
    require(all(meta[k]==a for k,a in result.items() if k!='passed') and
            meta['passed']==(result['passed'] and meta['termination']!='deadline'),
            'Serial verification mismatch')
    return x,v,transition


def spread(y,z):
    base = abs(y['inv'])<=T['raw']
    current = abs(z['inv'])<=T['raw']
    keep = lambda a:int(np.count_nonzero(a))
    values = {}
    for k in ('spot','forward','q','physical','inv','c','j','hurry'):
        delta = z[k]-y[k]
        values[k] = [float(y[k].mean()),float(z[k].mean()),float(abs(delta).mean()),
                     float(abs(delta).max())]
    u = np.log(y['forward']/y['spot'])
    w = np.log(z['forward']/z['spot'])
    values['log_basis'] = [float(u.mean()),float(w.mean()),float(abs(u-w).mean()),float(abs(u-w).max())]
    return dict(n=len(base),both=keep(base&current),lost=keep(base&~current),added=keep(~base&current),
                before=keep(base),after=keep(current),values=values,
                tight=[keep((a['mult']>T['raw']).any(1)) for a in (y,z)])


def compare(t,old,x,v):
    xx = t.state(old)
    return [dict(month=j,old_projection=j==5,**spread(t.allocation(xx[j],old[j]),t.allocation(x[j],v[j])))
            for j in range(6)]


def record(study,mode,term,version):
    folder = study/'实据校核_20261225'
    parent = folder/('库存底线A' if mode=='free' else '限仓树A')
    source = folder/'六期A'/f'{mode}_{term}'
    t = deep.system((study/'真实校准_20261225',folder/('双标尺'+version),
                     folder/('仓量'+version),mode,term)) if version=='A' else alternate(study,folder,mode,term)
    r = read(source/'audit.json')
    prior,baseline = deep.inherited(t,parent,5)
    require(baseline==r['previous'],'Parent inventory')
    x,v,err = load(t,source,r)
    change = compare(t,prior,x,v)
    del x,v
    other = independent.verify(t,source)
    require(other['agrees'] or not r['passed'],'Independent audit rejects accepted solution')
    return dict(sha256_lf=fingerprints(FILES),mode=mode,term=term,source=t.artifact,
                witness=r['artifact'],audit=digest(source/'audit.json'),parent=r['previous'],
                trace=[(a['alpha'],a['limit']) for a in r['trace']],reason=r['termination'],
                parity=r['parity'],transition=err,limit=r['errors']['limit'],full=r['full'],
                ledger=max(b['acc'] for b in r['stock']),kkt=max(b['stock_error'] for b in r['stock']),
                bad=[b['bad'] for b in r['stock']],passed=r['passed'],
                independent=other,delta=change)


def alternate(study,folder,mode,term):
    # The independently rebuilt A/B inputs used five vs four partitions.
    args = (study/'真实校准_20261225',folder/'双标尺B',4,6,term)
    t = deep.gate.floor.Floor(*args) if mode=='free' else deep.gate.quota.Quota(*args,folder/'仓量B','near')
    t.mode = mode
    return t

def validate(obj):
    check_hashes(obj,FILES)
    planned = [tuple(p) for p in P['steps']]
    runs = obj['runs']
    pairs = [(r['mode'],r['term']) for r in runs]
    require(len(pairs)>0 and pairs==planned[:len(pairs)] and
            obj['not_checked']==P['steps'][len(pairs):],'Unattempted combinations')
    for r in runs:
        q = r['independent']
        require(q['nodes']==299593 and q['parents']==37449 and q['branches']==599184 and
                q['artifact']==r['witness'] and r['bad']==[v['bad'] for v in q['layers']],
                'Check full histories')
        require(max(r['parity'].values())<=T['serial'] and r['transition']<=1e-11 and
                r['trace'][-1][1]==r['limit'],'Parallel and serial')
        require(r['passed']==q['reported_passed'] and (not r['passed'] or
            (max(r['limit'],r['full'],r['ledger'],r['kkt'])<=T['raw'] and q['verified'] and
             q['economic'] and q['numerical'] and sum(r['bad'])==0)),'Acceptance')
        for j,item in enumerate(r['delta']):
            require(j==item['month'] and item['old_projection']==(j==5) and
                    item['before']==item['lost']+item['both'] and
                    item['after']==item['added']+item['both']==q['layers'][j]['zero'] and
                    item['both']+item['lost']+item['added']<=item['n']==8**j,'Paired paths')
    return obj


def combine(dest):
    runs = []
    for mode,term in P['steps']:
        path = dest/f'{mode}_{term}.json'
        if path.exists():
            r = read(path)
            check_hashes(r,FILES)
            runs.append({k:v for k,v in r.items() if k!='sha256_lf'})
    return validate(dict(sha256_lf=fingerprints(FILES),runs=runs,not_checked=P['steps'][len(runs):]))


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--study',type=Path,required=True)
    p.add_argument('--dest',type=Path,required=True)
    p.add_argument('--version',choices=['A','B'],default='A')
    p.add_argument('--index',type=int,nargs='+',choices=range(4))
    p.add_argument('--public',action='store_true')
    args = p.parse_args()
    require(not args.dest.resolve().is_relative_to(deep.ROOT),'Outside repository')
    if args.index:
        for i in args.index:
            m,b = P['steps'][i]
            result = record(args.study,m,b,args.version)
            write_json(args.dest/f'{m}_{b}.json',result)
            print(m,b,result['passed'],result['bad'],flush=True)
    else:
        summary = combine(args.dest)
        write_json(args.dest/'audit.json',summary)
        if args.public:
            write_json(OUT,summary)
