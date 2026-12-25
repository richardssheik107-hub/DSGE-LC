"""Re-read every opening-stock continuation step. No optimization or path selection."""
import argparse
from itertools import product
from pathlib import Path

import numpy as np

from . import live_opening_verify as independent
from .record import (VERIFY, read, require, digest, fingerprints, check_hashes,
                     private_directory, write_json)

op = independent.src
P = op.P
FILES = list(dict.fromkeys([*independent.FILES,Path(__file__).resolve()]))
OUT = VERIFY/'lc_evidence_live_opening_20261225.json'


def series(t,x,v):
    profile = []
    for i,(s,u) in enumerate(zip(x,v,strict=True)):
        z = t.allocation(s,u)
        cover = z['physical']/z['q']
        profile.append(dict(n=len(s),terminal=i==len(v)-1,
                            ratio_mean=float(z['physical'].sum()/z['q'].sum()),
                            mean_ratio=float(cover.mean()),low=float(cover.min()),high=float(cover.max()),
                            q=float(z['q'].mean()/t.m.c0.q),
                            all_goods=float(z['physical'].mean()/t.m.c0.q),
                            unsold=float(z['inv'].mean()/t.m.c0.q),
                            P=float(z['spot'].mean()/t.m.c0.spot),
                            F=float(z['forward'].mean()/t.m.c0.spot),
                            basis=float(np.log(z['forward']/z['spot']).mean()),
                            position=float((abs(z['h']).max(1)/z['q']).mean()),
                            zero=int((abs(z['inv'])<=op.T['raw']).sum())))
    return profile


def one(t,folder,record):
    check_hashes(record,op.FILES)
    t.opening = record['opening']
    r = record
    result = dict(opening=t.opening,tag=r['tag'],accepted=r['passed'],source=digest(folder/'audit.json'),
                  nsteps=len(r['trace'])-1,solution=r.get('artifact'))
    if not r.get('artifact'):
        require('error' in r and not r['passed'],'Unexplained missing tree')
        return dict(**result,error=r['error'])
    require(r['artifact']==digest(folder/'solution.npz'),'Witness')
    with np.load(folder/'solution.npz',allow_pickle=False) as data:
        v = [data[f'v{j}'] for j in range(r['depth']+1)]
        x = t.state(v)
        for j,s in enumerate(x):
            np.testing.assert_allclose(s,data[f'x{j}'],atol=1.e-11,rtol=0)
    fresh = op.diagnose(t,x,v)
    require(fresh=={k:r[k] for k in fresh},'Reevaluation mismatch')
    checked = independent.verify(t,folder)
    require(bool(checked['verified'])==r['passed'],'Independent decision')
    upper = {k:v for k,v in checked['maxima'].items() if v>independent.threshold(k)}
    lower = {k:v for k,v in checked['minima'].items() if v<=0}
    result.update(branches=checked['branches'],limit=r['errors']['limit'],full=max(
           b['full'] for b in r['levels']),kkt=max(max(b['complementary'],b['rush'])
           for b in r['levels']),bad=sum(b['conflicts'] for b in r['levels']),
           independent=checked['verified'],violation=upper,invalid_margin=lower)
    if r['passed'] and r['tag']!='intermediate':
        result.update(path=series(t,x,v),maxima=checked['maxima'],minima=checked['minima'],
                      inactive=[a['no_expedite'] for a in r['levels']],
                      binding=[a['active'] for a in r['limits']])
    return result


def steps(rows,marks):
    h,high,minimum = P['increments']
    at = rows[0]['reference']
    index = 0
    for i,a in enumerate(rows):
        target = marks[P['cases'][index]]
        trial = min(at+h,target)
        require(a['opening']==trial,'Unregistered step')
        if a['passed']:
            at = trial
            h = min(high,h*(2 if len(a['trace'])<=7 else 1))
            index += int(at==target)
        else:
            h = (trial-at)*.5
        done = h<minimum or index==len(marks)
        require(done==(i==len(rows)-1),'Incomplete or extra steps')
    return index

def collect(study,version,root,d,mode,term):
    marks = op.covers(study)
    t,v = op.build(study,version,mode,term,d)
    fs = sorted((root/mode/term/f'd{d}').glob('r*/audit.json'))
    require(fs and [a.parent.name for a in fs]==[f'r{i:03}' for i in range(len(fs))],'Sequence')
    rows = [read(f) for f in fs]
    require(all((r['depth'],r['mode'],r['term'],r['reference'],r['origin'],r['source'])==
              (d,mode,term,t.anchor,t.origin,t.artifact) for r in rows),'Fixed start and policy')
    reached = independent.check_order(rows,marks)
    require(steps(rows,marks)==reached,'Continuation order')
    path = series(t,t.state(v),v)
    trials = [one(t,f.parent,r) for f,r in zip(fs,rows,strict=True)]
    return dict(sha256_lf=fingerprints(FILES),marks=marks,depth=d,mode=mode,term=term,
                anchor=t.anchor,source=t.artifact,original=t.origin,reference=path,
                reached=reached,trials=trials)


def validate(r):
    check_hashes(r,FILES)
    require(list(r['marks'])==P['cases'] and P['cases']==sorted(r['marks'],key=r['marks'].get),
            'Cover order')
    expected = list(product(P['horizons'],P['modes'],P['terms']))
    require([(a['depth'],a['mode'],a['term']) for a in r['runs']]==expected,'Coverage')
    for a in r['runs']:
        d = a['depth']
        completed = []
        for b in a['trials']:
            if b['solution']:
                require(b['branches']==16*(8**d-1)//7 and b['accepted']==b['independent'],
                        'Full audit')
            if not b['accepted']:
                require('path' not in b,'Invalid response')
                continue
            require(b['solution'] and max(b['limit'],b['full'],b['kkt'])<=op.T['raw'] and
                    not any((b['bad'],b['violation'],b['invalid_margin'])),'Joint numerical gate')
            if b['tag']=='intermediate':
                continue
            completed.append(b['tag'])
            require(b['opening']==r['marks'][b['tag']] and len(b['path'])==d+1 and
                    all(c['n']==8**i and c['terminal']==(i==d) and
                        c['low']-1e-11<=c['mean_ratio']<=c['high']+1e-11 and
                        abs(c['ratio_mean']*c['q']-c['all_goods'])<1e-11
                        for i,c in enumerate(b['path'])),'Target path')
        require(P['cases'][:a['reached']]==completed,'Missing target')
    return r


def join(dest):
    a = [read(dest/f'{m}_{t}_{d}.json') for d,m,t in product(P['horizons'],P['modes'],P['terms'])]
    for rec in a:
        check_hashes(rec,FILES)
        require(rec['marks']==a[0]['marks'],'Different input coverages')
    return validate(dict(sha256_lf=fingerprints(FILES),marks=a[0]['marks'],
                         runs=[{k:b for k,b in row.items() if k not in ('marks','sha256_lf')} for row in a]))


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--study',type=Path,required=True)
    p.add_argument('--archive',type=Path,required=True)
    p.add_argument('--dest',type=Path,required=True)
    p.add_argument('--version',choices=['A','B'],default='A')
    p.add_argument('--depth',choices=P['horizons'],type=int,nargs='+',default=P['horizons'])
    p.add_argument('--term',choices=P['terms'],nargs='+',default=P['terms'])
    p.add_argument('--join',action='store_true')
    p.add_argument('--public',action='store_true')
    args = p.parse_args()
    if not args.join:
        for d,m,t in product(args.depth,P['modes'],args.term):
            print('Check',d,m,t,flush=True)
            obj = collect(args.study,args.version,args.archive,d,m,t)
            require(not args.dest.resolve().is_relative_to(op.ROOT),'Local checks only')
            write_json(args.dest/f'{m}_{t}_{d}.json',obj)
    if args.join or args.public:
        obj = join(args.dest)
        write_json(args.dest/'audit.json',obj)
        if args.public:
            write_json(OUT,obj)
