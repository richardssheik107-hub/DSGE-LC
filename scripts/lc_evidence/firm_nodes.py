"""R26 development states, including low-wealth regime changes and controls for high wealth."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from . import wealth_reference as ref
from .record import (digest,read,rows,check_hashes,fingerprints,write_json,private_directory,require)

rr = ref.rr
rat = rr.base.rat
FILES = list(dict.fromkeys([*ref.FILES,ref.OUT,rr.OUT,Path(__file__).resolve()]))
PLAN = dict(seed=202612204801,regular_stride=3,dates=[18,30,42,50,56,61,65,67],
            tree=[42,56,67],deep=[3,7],deep_start=[40,50,57,61],
            offsets=[1,2,4,6,8],continuations=40,probe_seed=202612204802,
            probe_paths=24,probe_blocks=[30,22,17],probe_at=[15,29,30,33,51,52,60,68],
            note='Prior indexed failures and visited histories are training. Fixed probe is development only.')


def weight(base):
    return base/'合同与生产_20261220/备货敏感性七阶/order7.npz'


def load(base):
    path = weight(base)
    require(digest(path)==read(rr.OUT)['support']['weights']['7'],'Wrong R26 reference')
    model = rr.guard.engine().load(path)
    return model,rat.Frozen(model,True)


def archive(base):
    prior = base/'合同与生产_20261220'
    old = rr.validate(read(rr.OUT)['support'])
    more = ref.validate(read(ref.OUT))
    seen = set()
    constant = {}
    labels,points = [],[]
    for folder,record in [('备货敏感性验证',old),('单中心追加验证',more)]:
        root = prior/folder
        require(read(root/'audit.json')==record,'Wrong predecessor')
        def table(name):
            return rows(root/name,record['local_sha256'][name])
        tapes = {(t['group'],int(t['path'])):tuple(json.loads(t['tape'])) for t in table('tapes.csv')}
        take = set()
        for (k,j),tape in tapes.items():
            if k in ('stress','persistent'):
                if tape in seen:
                    continue
                seen.add(tape)
            take.add((k,j))
        failures = 0
        for t in table('observations.csv'):
            k,i,j = t['tag'],int(t['path']),int(t['t'])
            if (k,i) not in take:
                continue
            require(int(t['sign'])==tapes[k,i][j] and not t['error'],'Invalid reference')
            v = np.array(json.loads(t['state']))
            if k=='stress' and i>=9:
                require(int(t['sign'])==2*(i-9)+1,'Constant signs')
                constant[i-9,j]=v
            if k in ('stress','persistent'):
                failures += int(t['valid']=='False')
            elif j%PLAN['regular_stride']:
                continue
            labels.append(k)
            points.append(v)
    require(len(seen)==40 and len(constant)==552 and failures==36,'Stress count')
    return labels,points,constant


def advance(m,f,x,sign):
    z = f(x)
    return m.successors(x,z)[np.arange(len(x)),sign]


def additional(m,f,constant):
    for t in PLAN['dates']:
        start = np.array([constant[j,t-1] for j in range(8)])
        first = advance(m,f,np.repeat(start,8,axis=0),np.tile(np.arange(0,16,2),8))
        yield 'one',first
        if t in PLAN['tree']:
            second = advance(m,f,np.repeat(first,8,axis=0),np.tile(np.arange(0,16,2),len(first)))
            yield 'two',second
    rng = np.random.default_rng(PLAN['seed'])
    # 3 and 7 label economic sign triples (sign IDs 7 and 15).
    # Include ID 5 (triple 2) from the maximum failure as well.
    for u in sorted(set(PLAN['deep']+[2])):
        for t in PLAN['deep_start']:
            x = np.tile(constant[u,t-1],(PLAN['continuations'],1))
            for step in range(1,max(PLAN['offsets'])+1):
                x = advance(m,f,x,rng.integers(16,size=len(x)))
                if step in PLAN['offsets']:
                    yield 'release',x
    # Deterministic changes between every two economic signs at several dates.
    for t in [17,37,55]:
        x = np.repeat(np.array([constant[i,t-1] for i in range(8)]),8,axis=0)
        for step in range(1,15):
            x = advance(m,f,x,np.tile(np.arange(1,16,2),8))
            if step in (2,4,7,10,14):
                yield 'turn',x


def probes(m,f):
    rng = np.random.default_rng(PLAN['probe_seed'])
    n = PLAN['probe_paths']
    tape = np.repeat(rng.integers(16,size=(n,len(PLAN['probe_blocks']))),PLAN['probe_blocks'],axis=1)
    x = np.tile(m.base,(n,1))
    x[:,:4] += np.array(m.p.shock_scales)*m.eps[tape[:,0]]
    for t in range(tape.shape[1]):
        if t in PLAN['probe_at']:
            yield x
        if t+1<tape.shape[1]:
            x = advance(m,f,x,tape[:,t+1])


def build(base,out):
    dest = private_directory(out)
    sig = fingerprints(FILES)
    m,f = load(base)
    labels,points,const = archive(base)
    print('base',len(labels),flush=True)
    for name,block in additional(m,f,const):
        labels.extend([name]*len(block))
        points.extend(block)
    x = np.array(points)
    dev = np.vstack(list(probes(m,f)))
    require(x.shape==(9384,20) and dev.shape==(192,20) and sig==fingerprints(FILES)
            and np.isfinite(x).all() and np.isfinite(dev).all(),'Coverage')
    key = dest/'nodes.npz'
    with key.open('xb') as stream:
        np.savez(stream,states=x,probe=dev,groups=np.array(labels))
    info = dict(plan=PLAN,sha256_lf=sig,design=digest(key),weight=digest(weight(base)),
                training=len(labels),probe=len(dev),groups=dict(Counter(labels)))
    print(info['groups'],len(x),flush=True)
    write_json(dest/'design.json',info)


def inputs(base,path):
    v = read(path/'design.json')
    check_hashes(v,FILES)
    require(v['plan']==PLAN and digest(path/'nodes.npz')==v['design']
            and v['weight']==digest(weight(base)),'Design identity')
    with np.load(path/'nodes.npz',allow_pickle=False) as data:
        require(len(data['states'])==v['training'] and len(data['probe'])==v['probe'] and
                dict(Counter(data['groups']))==v['groups'],'Missing nodes')
        return data['states'],data['probe'],v


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('--base',type=Path,required=True)
    cli.add_argument('--out',type=Path,required=True)
    build(**vars(cli.parse_args()))
