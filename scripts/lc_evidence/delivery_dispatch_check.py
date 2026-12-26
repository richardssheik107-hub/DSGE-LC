"""Apply the #518 production relaxation to the actual support replayed by #509."""
import argparse
from collections import Counter
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path

import numpy as np

from . import delivery_capacity_joint as j, delivery_dispatch_envelope as relax
from .record import (ROOT, check_hashes, digest, finish, fingerprints, private_directory, read,
                     require)

cv = j.cv
LABELS = ('fixed_salt_child','fixed_salt_both','all_routes_child','all_routes_both')
FILES = list(dict.fromkeys([*j.FILES,*cv.FILES,cv.a.OUT,*relax.FILES,Path(__file__).resolve()]))


def inputs(family):
    return [*FILES]+([cv.c.OUT] if family==495 else [])


def metric(estimate,support):
    require(set(LABELS)==set(relax.SCENARIOS),'Same allocation problems')
    cv.rr.close(estimate['actual'],np.asarray(support).reshape(8,8,2)[:,:,0],1.e-11)
    for key in LABELS:
        col = estimate[key]
        valid = col['valid']
        require(valid.shape==col['lower'].shape==col['upper'].shape==col['gap'].shape==(8,8) and
                np.isfinite([col['lower'][valid],col['upper'][valid],col['gap'][valid]]).all() and
                (col['gap'][valid]>=0.).all() and (col['status'][~valid]=='uncertain').all(),'Every parent-child edge, no rejected branch silently omitted')
        actual = np.asarray(support).reshape(8,8,2)[:,:,0]
        require((col['lower'][valid]<=actual[valid]+1.e-8).all() and (col['upper'][valid]>=actual[valid]-1.e-8).all(),
                'Relaxation must include the original production choice')
    for small,big in ((0,1),(0,2),(1,3),(2,3)):
        z,w = (estimate[LABELS[i]] for i in (small,big))
        sel = z['valid']&w['valid']
        require((w['lower'][sel]<=z['lower'][sel]+1.e-10).all() and
                (w['upper'][sel]>=z['upper'][sel]-1.e-10).all(),
                'Nested physical intervals')
    out = {}
    for key in LABELS:
        u = estimate[key]
        valid = u['valid']
        gap = float(u['gap'][valid].min()) if valid.any() else None
        out[key] = dict(nearest=gap,status='compatible' if gap==0 else (
                        'separated' if valid.all() and gap>1.e-8 else 'uncertain'),
                        counts=dict(Counter([str(v) for v in u['status'].ravel()])))
    z = estimate['wedge']
    mask = z['eligible']
    require(mask.shape==(8,8) and mask.dtype.kind=='b','Explicit eligibility')
    signed = z['signed'][mask]
    lower = z['lower_bound'][mask]
    require(np.isfinite(signed).all() and np.isfinite(lower).all() and
            np.all(lower>=0.) and np.all(lower<=np.abs(signed)+1.e-8),'Finite conditional charges')
    if not estimate['fixed_salt_child']['valid'].all():
        reason = 'unresolved'
    elif len(signed)==0:
        reason = 'not_evaluated'
    elif (lower<=1.e-8).any():
        reason = 'unresolved'
    elif (signed>0.).all():
        reason = 'higher'
    elif (signed<0.).all():
        reason = 'lower'
    else:
        reason = 'mixed'
    out['wedge'] = dict(eligible=int(mask.sum()),direction=reason,signed=signed.tolist(),
                        lower=lower.tolist(),mask=mask.tolist())
    return out


def run(study,base,source,dest,family,version,archive=None):
    require(family in (489,495) and (family==495)==(archive is not None) and
            not dest.resolve().is_relative_to(ROOT) and not source.resolve().is_relative_to(ROOT),
            'Private signed source and outputs')
    paths = inputs(family)
    stamps = fingerprints(paths)
    with redirect_stdout(StringIO()):
        replay = j.compare(source,family)
    observed = j.data.observations(study,version)
    controls = j.r.validate() if family==489 else cv.validate()
    cases = {}
    for case in replay['cases']:
        ix,mode = case['ix'],case['mode']
        key = f'i{ix}_{mode}'
        t,info,src,indices,stamp = cv.sol.inputs(study,base,version,ix,mode)
        row = None
        if family==495:
            row, = [v for v in controls['cases'] if (v['ix'],v['mode'])==(ix,mode)]
        good,bad = {},{}
        for d in j.DATES:
            month, = [m for m,item in info.items() if d in item['dates']]
            x,u,cause = j.identify(t,month,info[month],row,family,archive,src,indices,stamp)
            if x is None:
                bad[d] = cause
                continue
            track = case['model'][d]
            require(track['opening']==month,'Identical dates')
            q = tuple(observed[d]['shared_axis']['q'])
            cv.rr.close(q,observed[d]['rectangle']['q'],1.e-12)
            support = j.model.changes(t,x[0],u[0],x[1],u[1]).reshape(64,2)
            cv.rr.close(support,track['branches'],1.e-12)
            values = relax.independent(t,x[0],u[0],x[1],u[1],q)
            good[d] = metric(values,support)
        require(bad==case['failed'] and sorted(good)==sorted(case['model']),'Same failures')
        cases[key] = dict(failed=bad,table=good)
        print(family,version,key,len(good),flush=True)
    require(fingerprints(paths)==stamps,'Frozen dispatch rules')
    return finish(private_directory(dest/version),dict(id=518,version=version,family=family,
                  originals=[digest(source/v/'audit.json') for v in ('A','B')],
                  cases=cases,sha256_lf=stamps),{})


def compare(dest,source,family):
    u,v = [read(dest/k/'audit.json') for k in ('A','B')]
    check_hashes(u,inputs(family))
    require(u.pop('version')=='A' and v.pop('version')=='B' and u==v and
            u['originals']==[digest(source/k/'audit.json') for k in ('A','B')] and
            u['id']==518 and u['family']==family and
            list(u['cases'])==[f'i{i}_{m}' for i,m in j.r.keys()],'Same complete inputs and projections')
    result = {}
    for key,z in u['cases'].items():
        rows = list(z['table'].values())
        require(sorted([*z['failed'],*z['table']])==j.DATES,'Date count')
        out = dict(n=len(rows),failed=len(z['failed']))
        if len(rows)>=6:
            for name in LABELS:
                labels = [k[name]['status'] for k in rows]
                require(set(labels)<={'compatible','separated','uncertain'},'No unregistered field')
                out[name] = dict(Counter(labels))
            directions = [k['wedge']['direction'] for k in rows]
            require(set(directions)<={'higher','lower','unresolved','mixed','not_evaluated'},
                    'Controlled charge direction codes')
            out['wedge'] = dict(Counter(directions))
        result[key] = out
    return dict(id=518,family=family,designs=result)


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    for k in ('study','base','archive','dest','source'):
        cli.add_argument('--'+k,type=Path,required=k in ('dest','source'))
    cli.add_argument('--version',choices=('A','B'))
    cli.add_argument('--family',type=int,choices=(489,495),required=True)
    args = cli.parse_args()
    if args.version:
        run(**vars(args))
    else:
        print(json.dumps(compare(args.dest,args.source,args.family),indent=2))
