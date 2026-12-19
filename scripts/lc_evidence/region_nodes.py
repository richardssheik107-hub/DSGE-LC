"""Development states for a further numerical policy, preserving all old failures."""
import argparse
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from . import structure_run as prev
from .record import (digest, write_json, read, fingerprints, require, private_directory,
                     rows, check_hashes)

sn = prev.sn
w = sn.w
FILES = list(dict.fromkeys([*prev.FILES,prev.RECEIPT,Path(__file__).resolve()]))
SEED = 202612191003


def old(base):
    return base/'结构检验与参数恢复'


def cached(base):
    path = old(base)/'切换配点'
    require(digest(path/'index.json')==read(prev.RECEIPT)['freeze']['cache'],'Cached derivatives')
    return sn.load(path)[0]


def get_inputs(base):
    parent = prev.validate(read(prev.RECEIPT))
    stored = old(base)/'独立验证_S'
    require(digest(stored/'index.json')==parent['index'][3], 'Archived S sample')
    blocks = {'failed':[], 'archive':[], 'regular':[], 'tree':[], 'continuation':[], 'probe':[]}
    const = {}
    for tag,b in read(stored/'index.json')['parts'].items():
        data = rows(stored/tag/'history.csv',b['local_sha256']['history.csv'])
        for v in data:
            h,i,k = int(v['h']),int(v['path']),v['kind']
            if k=='constant':
                const[int(v['group']),h] = prev.state(v)
            if k in ('release','suffix'):
                start = int(v['group'])//10
                if v['accepted']=='False':
                    blocks['failed'].append(prev.state(v))
                elif h>=start and ((i in (0,1,4,5) and h>=51 and (h-start)%2==0) or
                                   (i%2==0 and (h-start)%7==0)):
                    blocks['archive'].append(prev.state(v))
            if k=='iid' and i in (1,3,5,7) and h in (15,38,68):
                blocks['regular'].append(prev.state(v))
    require(len(blocks['failed'])==54 and len(const)==16*69,'Prior exceptions')
    m,_ = prev.ck.fit.load(base,old(base)/'冻结投影_S')
    def advance(x,seq):
        c = m.controls(None,x)
        return m.successors(x,c)[np.arange(len(x)),seq]
    rng = np.random.default_rng(SEED)
    def pulses():
        for i in range(0,16,2):
            long = i in (0,4)
            for t in ([42,52,58,62,65,67] if long else [52,66]):
                start = const[i,t-1][None]
                first = advance(np.repeat(start,8,axis=0),np.arange(0,16,2))
                second = advance(np.repeat(first,8,axis=0),np.tile(np.arange(0,16,2),8))
                yield first
                yield second
                if long and t in (58,62,65):
                    for xx in np.array_split(second,4):
                        yield advance(np.repeat(xx,8,axis=0),np.tile(np.arange(0,16,2),16))
    blocks['tree'] = np.vstack(list(pulses()))
    for i in (0,4):
        for t in (45,54,60,63):
            x = np.repeat(const[i,t-1][None],64,axis=0)
            for dt in range(1,70-t):
                x = advance(x,rng.integers(16,size=len(x)))
                if dt in (4,5,6,8,11,15,20,24):
                    blocks['continuation'].extend(x)
    for i in range(0,16,2):
        for t in (49,59,64):
            x = np.repeat(const[i,t-1][None],32 if i in (0,4) else 8,axis=0)
            for dt in range(1,70-t):
                x = advance(x,rng.integers(16,size=len(x)))
                if dt in (3,5,9,16):
                    blocks['probe'].extend(x)
    return {k:np.array(v) for k,v in blocks.items()}


def build(base,path,workers):
    path = private_directory(path)
    hashes = fingerprints(FILES)
    groups = get_inputs(base)
    counts = {k:len(v) for k,v in groups.items()}
    print(counts,flush=True)
    probe = groups.pop('probe')
    with (path/'probe.npy').open('xb') as f:
        np.save(f,probe,allow_pickle=False)
    # Repeated nodes are kept with their implicit weights. Fixed branch duplicates
    # differ in slack only. Save the full state even when slack is inactive.
    x = np.vstack(list(groups.values()))
    tasks = [(base,path,i,b) for i,b in enumerate(np.array_split(x,40))]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        entries = dict(pool.map(sn.part,tasks))
    require(hashes==fingerprints(FILES),'Source changed')
    write_json(path/'index.json',dict(sha256_lf=hashes,groups=counts,files=entries,seed=SEED,
                                      probe=digest(path/'probe.npy')))


def load(base,path):
    idx = read(path/'index.json')
    check_hashes(idx,FILES)
    blocks = [cached(base)]
    for name,expected in idx['files'].items():
        require(digest(path/name)==expected,'Derivative hash')
        with np.load(path/name,allow_pickle=False) as data:
            blocks.append(list(data.values()))
    require(digest(path/'probe.npy')==idx['probe'],'Probe hash')
    return tuple(np.concatenate(v) for v in zip(*blocks,strict=True)),np.load(
        path/'probe.npy',allow_pickle=False)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--base',type=Path,required=True)
    cli.add_argument('--out',type=Path,required=True)
    cli.add_argument('--workers',type=int,default=6)
    a=cli.parse_args()
    build(a.base,a.out,a.workers)
