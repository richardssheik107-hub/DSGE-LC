"""Compare matched decisions with and without changed project starts, on all prior solutions."""
import argparse
import json
from pathlib import Path
import numpy as np

from . import start_rigidity as sr, line_observation as lo
from .record import (VERIFY,read,rows,check_hashes,close,require,private_directory,
                     finish,digest,write_json,fingerprints)

rev = sr.rev
lines = rev.lines
OUT = VERIFY/'lc_evidence_start_overlap_20261220.json'
FILES = list(dict.fromkeys([*sr.FILES,*lo.FILES,sr.OUT,lo.OUT,rev.OUT,Path(__file__).resolve()]))


def reference(case):
    x = case.copy()
    x.pop('project')
    if not x['known']:
        x.pop('known')
        x.pop('ratio')
        return 'line',list(lines.designs()).index(x)
    return 'revised',list(rev.designs()).index(x)


def joint(t):
    return all(t[h][k]>0. for h in ('now','lag') for k in ('total','updated'))


def compatible(r,bounds):
    x = r['window']
    return bounds['implied']['lo']<=x['effective']<=bounds['implied']['hi']


def data():
    u = sr.validate(read(sr.OUT))['cases']
    raw = lo.validate(read(lo.OUT))['market']['samples']['latest_aggregate_monthly']
    a = lines.validate(read(lines.OUT))
    b = rev.validate(read(rev.OUT))
    return u,raw,a,b


def compare(u,raw):
    target = read_scale()
    report = []
    for v in sr.PLAN['changes']:
        prev,section = [],[]
        for i,r in enumerate(u):
            if r['case']['project']!=v:
                continue
            other = dict(r['case'],project=0)
            j = list(sr.designs()).index(other)
            prev.append(u[j])
            section.append(r)
        def dist(r):
            return r['window']['effective']
        def count(pred):
            return int(sum(pred(r) for r in section))
        change = [dist(r)-dist(p) for r,p in zip(section,prev,strict=True)]
        report.append(dict(factor=v,n=len(section),range=[min(map(dist,section)),max(map(dist,section))],
            decreases=sum(d<0 for d in change),joint=count(joint),base=count(lambda t:compatible(t,raw)),
            both=count(lambda t:joint(t) and compatible(t,raw)),
            both_rates=count(lambda t:joint(t) and compatible(t,raw) and
                      raw['rate']['lo']<=t['window']['utilization']<=raw['rate']['hi']),
            above_price_scale=count(lambda t:t['tracking']['p_over_q']>=target)))
    return report


def read_scale():
    return read(sr.ed.si.OUT)['observed']['p_over_q']


def validate(v):
    check_hashes(v,FILES)
    u,raw,a,b = data()
    require(v['report']==compare(u,raw),'Counts')
    require(len(v['matched'])==72 and [r['id'] for r in v['matched']]==
            [i for i,t in enumerate(u) if not t['case']['project']],'Matched indices')
    for z in v['matched']:
        t = u[z['id']]
        group,i = reference(t['case'])
        require((group,i)==(z['group'],z['parent']) and 0<=z['peak']<1e-9,'Nested impulse')
        p = (a if group=='line' else b)['cases'][i]
        for name in ('now','lag'):
            y = p[name]
            close(t[name]['total'],y[0] if group=='line' else y['total'],1.e-9)
            close(t[name]['updated'],y[1] if group=='line' else y['updated'],1.e-9)
    return v


def run(line,revision,source,out):
    private_directory(out)
    sig = fingerprints(FILES)
    u,raw,a,b = data()
    ir = {int(t['id']):np.array(json.loads(t['impulse'])) for t in
          rows(line/'ir.csv',a['local_sha256']['ir.csv'])}
    pairs,summary = [],[]
    for i,t in enumerate(u):
        require('error' not in t and t['minimum']>0,'Case')
        f = source/f'load{i:03}.npy'
        require(digest(f)==t['pulse'],'Impulse mismatch')
        z = np.load(f,allow_pickle=False)
        w = sr.projected_window(z)
        require(max(abs(w[k]-t['window'][k]) for k in w if k!='split')<1.e-12,'Dispersion')
        summary.append(dict(id=i,sign=joint(t),implied=compatible(t,raw),
                            ratio=w['effective'],project=t['case']['project']))
        if t['case']['project']:
            continue
        group,j = reference(t['case'])
        parent = ir.get(j)
        if group=='revised':
            p = revision/f'pulse{j:03}.npy'
            require(digest(p)==b['cases'][j]['pulse'],'Revised impulse')
            parent = np.load(p,allow_pickle=False)
        require(z.shape==parent.shape==(69,21,4),'All states')
        pairs.append(dict(id=i,group=group,parent=j,peak=float(abs(z-parent).max())))
    v = validate(dict(sha256_lf=sig,matched=pairs,report=compare(u,raw)))
    return finish(out,v,{'comparison.csv':summary})


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ('line','revision','source','out'):
        cli.add_argument('--'+k,required=True,type=Path)
    cli.add_argument('--publish',action='store_true')
    args = cli.parse_args()
    v = run(args.line,args.revision,args.source,args.out)
    if args.publish:
        write_json(OUT,v)
