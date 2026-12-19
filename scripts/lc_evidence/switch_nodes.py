"""Build reusable offline collocation derivatives from development cases only."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from . import wealth_projection as w, wealth_paths as paths
from .record import (VERIFY, digest, fingerprints, private_directory, read, require,
                     rows, write_json, check_hashes)

REF = VERIFY / 'lc_evidence_wealth_20261217.json'
FILES = [*paths.FILES, REF, Path(__file__).resolve()]


def locations(base):
    home = base / '第一阶段_产业依据与方程检验/研究复核'
    return (home / '高阶复核/S7_v1/policies',
            home / '实证准备_20261216/10_有理近似/冻结系数',
            base / '第五阶段_结构与求解边界')


def visited(prior):
    ref = read(REF)
    root = prior/'独立验证_A'
    short = prior/'短冲击对照_A'
    require(digest(root/'index.json') == ref['local_index']
            and digest(short/'audit.json') == ref['local_short'], 'Parent indexes')
    for key, part in read(root/'index.json')['parts'].items():
        if key.startswith(('turn_', 'release_', 'iid_')):
            for row in rows(root/key/'history.csv', part['local_sha256']['history.csv']):
                h = int(row['h'])
                if row['kind']=='iid':
                    if int(row['path'])==0 and h in (11,34,68):
                        yield 'iid', row
                    continue
                g = int(row['group'])
                t = g if row['kind']=='turn' else g//10
                if h < t:
                    continue
                if row['accepted']=='False':
                    yield 'old_bad', row
                elif (h-t)%6 == 0:
                    yield 'grid', row
    for key, sha in sorted(read(short/'audit.json')['block_sha256'].items()):
        if not key.startswith('candidate_'):
            continue
        f = short/key/'audit.json'
        require(digest(f)==sha, 'Short prefix index')
        for row in rows(f.parent/'history.csv', read(f)['local_sha256']['history.csv']):
            if row['accepted']=='False':
                yield 'short_bad', row
            elif int(row['h']) == int(key.split('_')[1])+15:
                yield 'short', row


def inputs(base):
    src, pol, prior = locations(base)
    m = w.original(src,pol)
    blocks = {'original':w.nodes(m, prior/'原政策复现/corners/history.csv')}
    more = {}
    for k, row in visited(prior):
        more.setdefault(k, []).append([float(row[f'state{j}']) for j in range(m.ns)])
    require(len(more['old_bad'])==462 and len(more['short_bad'])==1, 'Rejected points')
    blocks.update({k:np.array(more[k]) for k in sorted(more)})
    return np.vstack(list(blocks.values())), {k:len(v) for k,v in blocks.items()}


def part(args):
    base, folder, i, x = args
    m = w.original(*locations(base)[:2])
    a = w.linearize(m,x)
    name = f'block{i:02d}.npz'
    with (folder/name).open('xb') as f:
        np.savez(f,x,*a)
    print(name,len(x),float(abs(a[0]).max()),flush=True)
    return name,digest(folder/name)


def build(base,folder,workers):
    folder = private_directory(folder)
    hashes = fingerprints(FILES)
    x, groups = inputs(base)
    print(groups,flush=True)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        entries = dict(pool.map(part,[(base,folder,i,b) for i,b in enumerate(np.array_split(x,12))]))
    require(hashes==fingerprints(FILES),'Source changed')
    write_json(folder/'index.json',dict(sha256_lf=hashes,groups=groups,files=entries))


def load(folder):
    meta = read(folder/'index.json')
    check_hashes(meta, FILES)
    blocks = []
    for name, sha in meta['files'].items():
        require(digest(folder/name)==sha,'Derivative cache')
        with np.load(folder/name,allow_pickle=False) as f:
            blocks.append(list(f.values()))
    return [np.concatenate(v) for v in zip(*blocks, strict=True)], meta['groups']


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--base',type=Path,required=True)
    cli.add_argument('--out',type=Path,required=True)
    cli.add_argument('--workers',type=int,default=4)
    a=cli.parse_args()
    build(a.base,a.out,a.workers)
