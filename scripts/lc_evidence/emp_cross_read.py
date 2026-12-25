"""Paired diagnostics for two fixed draws, without discarding failed windows."""
import argparse
from pathlib import Path

import numpy as np

from . import emp_cross as cross, emp_resolution as audit
from .record import VERIFY, check_hashes, fingerprints, finish, private_directory, read, require, write_json

PLAN = cross.PLAN
FILES = list(dict.fromkeys([*cross.FILES,*audit.FILES,audit.OUT,Path(__file__).resolve()]))
OUT = VERIFY/'lc_evidence_emp_cross_20261225.json'
CONTRASTS = (('rock','mix'),('expanded','rock'),('proposal','rock'))


def collect(root,expanded,proposed,out,v,d):
    if v in PLAN['run'][d]:
        return cross.unpack(root,expanded,out,v,d)
    require(v in PLAN['reuse'][d],'Frozen lookup')
    if v=='proposal':
        return audit.pull(root,proposed,'rock',d,'long_'+d)
    label = 'mix' if v=='mix' else 'rock'
    return audit.pull(root,expanded,label,'fresh',label+'_fresh')


def windows(z,prior):
    answer = []
    for key in audit.pair.VIEWS:
        obs = prior['observations'][key]
        lo,hi = np.array(obs['low'])[:4],np.array(obs['high'])[:4]
        data,bad = audit.pair.paths(z,key)
        for i,weight in enumerate(audit.pair.TEST['inventory']):
            x = audit.pair.metrics(data,i)
            vals = x[:,audit.pair.INDEX[:4]]
            same = np.all((vals>=lo)&(vals<=hi),axis=1)
            answer.append(dict(period=key,weight=weight,count=len(x),flagged=int(bad.sum()),
                               inside=int(same.sum()),inside_flagged=int((same&bad).sum()),
                               median=np.median(x,axis=0).tolist()))
    return answer


def run(root,expanded,proposed,out,dest):
    private_directory(dest)
    prior = audit.original.validate(read(audit.pair.OUT))
    known = audit.validate(read(audit.OUT))
    records,contrasts,failures,detail = [],[],[],[]
    for d,(n,t,seed) in PLAN['designs'].items():
        saved = {}
        rng = np.random.default_rng(seed)
        signs = np.c_[np.arange(n),rng.integers(16,size=(n,t-1))]
        for v in PLAN['policies']:
            r,z,fail = collect(root,expanded,proposed,out,v,d)
            np.testing.assert_array_equal(signs,z['sign'])
            require(r['points']==n*t and r['failures']==len(fail),'Full archive')
            if v in PLAN['reuse'][d]:
                other = next(u for u in known['records'] if u['archive']==r['archive'])
                require(all(other[k]==u for k,u in r.items()),'Existing run')
            records.append(dict(draw=d,variant=v,seed=seed,**r,windows=windows(z,prior)))
            failures.extend(dict(draw=d,variant=v,**f) for f in fail)
            for j in range(n):
                failed = np.flatnonzero(~z['passed'][j].astype(bool))
                detail.append(dict(draw=d,variant=v,path=j,first=int(failed[0]) if len(failed) else '',
                              count=len(failed),peak=float(z['peak'][j].max()),
                              minimum=float(z['floor'][j].min()),cash=float(z['settlement'][j].max())))
            saved[v] = z
            print(d,v,r['complete'],r['failures'],r['peak'],flush=True)
        for target,source in CONTRASTS:
            result = audit.delta(saved[target],saved[source])
            contrasts.append(dict(draw=d,target=target,source=source,**result))
    info = dict(sha256_lf=fingerprints(FILES),columns=prior['columns'],plan=PLAN,rows=records,
                contrasts=contrasts,failed=[{k:x[k] for k in ('draw','variant','path','t','peak','binding')}
                                           for x in failures],estimated=False,prospective=False)
    tables = {'path.csv':detail}
    if failures:
        tables['failures.csv'] = failures
    return finish(dest,info,tables)


def validate(z):
    check_hashes(z,FILES)
    require(z['plan']==PLAN and not z['estimated'] and not z['prospective'],'Locked comparison')
    before = audit.original.validate(read(audit.pair.OUT))
    follow = audit.validate(read(audit.OUT))
    require(z['columns']==before['columns'],'Same statistics')
    lookup = {r['label']:r for r in before['paths']}
    lookup.update(expanded=follow['records'][0],proposal=follow['records'][3])
    by = {(r['draw'],r['variant']):r for r in z['rows']}
    require(len(by)==len(z['rows'])==8 and len({r['archive'] for r in z['rows']})==8,'Factorial layout')
    require(len(z['contrasts'])==6 and sum(r['failures'] for r in z['rows'])==len(z['failed']),
            'Retained all failure rows')
    for d,(n,h,seed) in PLAN['designs'].items():
        for v in PLAN['policies']:
            r = by[d,v]
            require(all(r[k]==lookup[v][k] for k in ('policy','training','correction')),
                    'Changed policy')
            require(r['seed']==seed and r['points']==n*h and r['paths']==n,'Sample')
            failed = [e for e in z['failed'] if (e['draw'],e['variant'])==(d,v)]
            require(r['failures']==len(failed)==len({(e['path'],e['t']) for e in failed})
                    and r['complete']==n-len({e['path'] for e in failed})
                    and r['first']==min((e['t'] for e in failed),default=None)
                    and (not failed)==(r['peak']<=1.e-8 and r['settlement']<=1.e-12 and r['floor']>0),
                    'Raw gates')
            require(len(r['windows'])==6 and all(u['count']==64 and
                0<=u['inside_flagged']<=min(u['inside'],u['flagged']) and np.isfinite(u['median']).all()
                for u in r['windows']),'Fixed windows')
        for target,source in CONTRASTS:
            pair = next(u for u in z['contrasts'] if (u['draw'],u['target'],u['source'])==(d,target,source))
            old = {(e['path'],e['t']) for e in z['failed'] if (e['draw'],e['variant'])==(d,source)}
            new = {(e['path'],e['t']) for e in z['failed'] if (e['draw'],e['variant'])==(d,target)}
            require([pair[k] for k in ('pass_both','fail_both','recovered','new_fail')]==
                    [n*h-len(old|new),len(old&new),len(old-new),len(new-old)],'Paired failures')
    return z


if __name__=='__main__':
    p = argparse.ArgumentParser()
    for key in ('root','expanded','proposed','out','dest'):
        p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--publish',action='store_true')
    a = p.parse_args()
    v = validate(run(a.root,a.expanded,a.proposed,a.out,a.dest))
    if a.publish:
        write_json(OUT,v)
    else:
        require(v==read(OUT),'Unexpected change')
