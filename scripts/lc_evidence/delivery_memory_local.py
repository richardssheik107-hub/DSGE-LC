"""#557. Local response of pre-target moments to two common inherited states."""
import argparse
from datetime import datetime
from pathlib import Path

import numpy as np

from . import delivery_informed as old, delivery_memory_tangent as diff
from .record import ROOT, digest, require, fingerprints, read, write_json, check_hashes

REG = ROOT/'references/lc_evidence_delivery_memory_local_20261226.json'
FILES = list(dict.fromkeys([*old.FILES,*diff.FILES,REG,Path(__file__).resolve()]))


def setup(base,ix,mode,edition):
    require(read(REG)['id']==557,'Registered local test')
    t,info,news,archive,indices,stamp = old.system(base.parent,base,ix,mode,edition)
    root = old.b.group(base/'实报排产544',ix,mode,4)
    a,b = read(root/'index.json'),read(root/'review.json')
    require(a==dict(**stamp,events=a['events']) and
            b==dict(first=digest(root/'index.json'),edition='B',accepted=168)
            and [(r['month'],r['pair']) for r in a['events']]==[(m,n) for m in sorted(news) for n in range(8)]
            and all(z['passed'] for z in a['events']),'Previously sealed #544 controls')
    records = {(r['month'],r['pair']):r for r in a['events']}
    def original(m,k):
        event,w = old.process(t,archive,info,news,indices,stamp,root,m,k,'read')
        require(event==records[m,k] and w is not None,'No swapped seed')
        return w
    return t,news,original,dict(ix=ix,mode=mode,earlier=b['first'],sha256_lf=fingerprints(FILES))


def direct(t,x,v,j):
    return diff.observed(t.allocation(x[j-1],v[j-1])).mean(axis=0)


def projection(t,x,v,depths):
    with old.h.speed.accelerated(t):
        update = t.eliminate(x,v)
    result = {}
    for j in depths:
        mean,J = diff.tangent(t,x,v,j,update)
        diff.close(mean,direct(t,x,v,j),diff.STATE,'Direct state measurement')
        result[str(j)] = dict(level=mean.tolist(),J=J.tolist())
    return result


def run(base,dest,ix,mode):
    folder = dest/f'i{ix}_{mode}'
    require(folder.resolve().is_relative_to(base.resolve()) and not folder.resolve().is_relative_to(ROOT)
            and not (folder/'index.json').exists(),'New private study')
    t,news,original,stamp = setup(base,ix,mode,'A')
    items = []
    for m,r in sorted(news.items()):
        levels = {d:1+r['layers'][d] for d in r['dates']}
        path = folder/m/'audit.json'
        if not path.exists():
            rows = [projection(t,*original(m,k),sorted(levels.values())) for k in range(8)]
            write_json(path,dict(**stamp,month=m,levels=levels,rows=rows))
        obj = read(path)
        require(len(obj['rows'])==8 and obj==dict(**stamp,month=m,levels=levels,rows=obj['rows']),
                'Intact sensitivities')
        items.append(dict(month=m,digest=digest(path)))
        print('measured',ix,mode,m,datetime.now().isoformat(),flush=True)
    require(stamp['sha256_lf']==fingerprints(FILES),'Frozen inputs')
    write_json(folder/'index.json',dict(**stamp,items=items))


def collect(dest,stamp,news):
    folder = dest/f"i{stamp['ix']}_{stamp['mode']}"
    manifest = read(folder/'index.json')
    check_hashes(manifest,FILES)
    items,output = [],{}
    for m,r in sorted(news.items()):
        path = folder/m/'audit.json'
        items.append(dict(month=m,digest=digest(path)))
        a = read(path)
        layers = {d:1+r['layers'][d] for d in r['dates']}
        require(a==dict(**stamp,month=m,levels=layers,rows=a['rows']) and len(a['rows'])==8,'Full block')
        for d,j in layers.items():
            z = [x[str(j)] for x in a['rows']]
            output[d] = tuple(np.mean([v[k] for v in z],axis=0) for k in ('level','J'))
    require(manifest==dict(**stamp,items=items) and set(output)==set(old.b.DATES),'Original calendar')
    return output


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--base',type=Path,required=True)
    cli.add_argument('--dest',type=Path,required=True)
    cli.add_argument('--ix',type=int,choices=(1,3),required=True)
    cli.add_argument('--mode',choices=('free','near'),required=True)
    run(**vars(cli.parse_args()))
