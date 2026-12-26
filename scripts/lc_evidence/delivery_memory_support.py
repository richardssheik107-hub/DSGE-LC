"""#557. Compare the two distinct condition signals with the equal-weight local image."""
import argparse
import json
from pathlib import Path
import numpy as np
from . import (delivery_memory_local as local, delivery_memory_box as box,
               delivery_memory_inputs as inputs, delivery_memory_verify as verify)
from .record import ROOT, read, require, write_json, private_directory, fingerprints, digest

REG = ROOT/'references/lc_evidence_delivery_memory_support_20261226.json'
FILES = list(dict.fromkeys([*local.FILES,*box.FILES,*inputs.FILES,*verify.FILES,REG,Path(__file__).resolve()]))


def subset(t,signal,values):
    radii = verify.bounds(t)
    result = {}
    for d,(baseline,J) in values.items():
        gap = np.asarray(signal[d])-baseline
        response = box.inspect(J,gap,radii)
        result[d] = dict(request=signal[d],unchanged=baseline.tolist(),slope=J.tolist(),
                         gap=gap.tolist(),radii=radii.tolist(),response=response)
    return result


def summary(data):
    require(set(data)==set(local.old.b.DATES),'Full survey cohort')
    n = len(data)
    rows = [v['response'] for v in data.values()]
    out = dict(targets=n,rank_two=sum(r['rank']==2 for r in rows),
               **{k:sum(r['status']==k for r in rows) for k in ('reachable','gray','separated')})
    require(sum(out[k] for k in ('reachable','gray','separated'))==n,'All classifications')
    for j,key in enumerate(('plan','basis')):
        out[key+'_outside'] = sum(abs(z['gap'][j])>z['response']['intervals'][j][1]+box.TOLERANCE
                                  for z in data.values())
    return out


def one(base,ix,mode,edition):
    t,news,original,stamp = local.setup(base,ix,mode,edition)
    dest = base/'开盘切线557'
    values = local.collect(dest,stamp,news)
    signal = inputs.inputs(base.parent,edition)
    details = subset(t,signal,values)
    for m,r in news.items():
        empirical = {d:[] for d in r['dates']}
        for k in range(8):
            x,v = original(m,k)
            for d in r['dates']:
                empirical[d].append(local.direct(t,x,v,1+r['layers'][d]))
        for d in r['dates']:
            local.diff.close(np.mean(empirical[d],axis=0),values[d][0],1.e-11,'Signed conditional moments')
    return dict(details=details,summary=summary(details),manifest=digest(dest/f'i{ix}_{mode}'/'index.json'))


def run(base,dest):
    require(read(REG)['id']==557 and not dest.resolve().is_relative_to(ROOT),'Private work area')
    stamp = fingerprints(FILES)
    issued = [inputs.check(base.parent,v) for v in 'AB']
    require(issued[0]==issued[1],'Two timing checks')
    counts = {}
    for i,m in local.old.h.r.keys():
        key = f'i{i}_{m}'
        a,b = [one(base,i,m,v) for v in 'AB']
        require(a==b,'Frozen records in both source copies')
        path = dest/key/'audit.json'
        note = dict(sha256_lf=stamp,**a)
        if not path.exists():
            write_json(private_directory(path.parent)/path.name,note)
        require(read(path)==note,'Immutable tangent comparison')
        counts[key] = a['summary']
    require(fingerprints(FILES)==stamp,'Frozen measurement')
    return dict(id=557,timing=issued[0],groups=counts)


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--base',type=Path,required=True)
    cli.add_argument('--dest',type=Path,required=True)
    print(json.dumps(run(**vars(cli.parse_args())),indent=2,allow_nan=False))
