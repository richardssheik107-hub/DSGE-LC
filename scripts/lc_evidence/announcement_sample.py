"""Finite reference distribution for the shrinkage gap with the same dates and centered changes."""
import argparse
from pathlib import Path

import numpy as np

from . import announcement_gap as gap, operating_sample as sample
from .record import (VERIFY,require,read,rows,close,check_hashes,digest,
                     private_directory,fingerprints,finish,write_json)

FILES = list(dict.fromkeys([*sample.FILES,sample.OUT,*gap.FILES,gap.OUT,Path(__file__).resolve()]))
OUT = VERIFY/'lc_evidence_announcement_sample_20261220.json'
PLAN = dict(draws=sample.PLAN['paths'],seed=sample.PLAN['seed'],steps=26,
            windows=['full','month','omit','physical','short','lag2'],
            note='Use common signs and fixed local filters for reference frequencies. Price lag 2 '
                 'excludes the first month. Observations remain matched, not contiguous after deletions. '
                 'These simulations are not a null test for all signal or revision processes.')


def gap_values(data):
    # Rows contain price, actual output growth and plan. Only a 3x3 Gram matrix is needed.
    v = data-data.mean(axis=2,keepdims=True)
    G = v@v.transpose(0,2,1)
    L = np.sqrt(G[:,0,0])
    Y = np.sqrt(G[:,1,1])
    require(min(L)>0 and min(Y)>0,'Zero dispersion')
    a,b = G[:,0,1]/L,G[:,0,2]/L
    c = np.maximum(0.,G[:,1,1]-a*a)
    r = .5*np.sqrt(c)
    e = np.maximum(0.,G[:,2,2]-b*b)
    d = G[:,1,2]-a*b
    def norm(z):
        return np.sqrt(np.maximum(1e-30,e-z*d+.25*z*z*c))
    lo,hi = np.zeros(len(v)),np.ones(len(v))
    for _ in range(PLAN['steps']):
        z = (lo+hi)*.5
        t = norm(z)
        slope = (a*z-b)*a+np.maximum(0.,t-z*r)*((z*.25*c-.5*d)/t-r)
        lo = np.where(slope<0,z,lo)
        hi = np.where(slope<0,hi,z)
    z = (lo+hi)*.5
    return np.sqrt((b-a*z)**2+np.maximum(0.,norm(z)-z*r)**2)/Y


def markets(base,panel):
    data = dict(gap.source(base,panel))
    rec = gap.validate(read(gap.OUT))
    full = data['book']
    old = {r[0]:i for i,r in enumerate(full)}
    source = gap.unit.pi.empirical
    history = rows(base/'合同与生产_20261220/排产分解/正式核验/monthly.csv',
                   read(source.OUT)['local_sha256']['monthly.csv'])[:28]
    target = {}
    for label in PLAN['windows']:
        use = 'physical' if label in ('physical','short') else 'book'
        remove = gap.PLAN['skip']['both'] if label in ('omit','short') else []
        sample_ = [list(row) for row in data[use] if row[0] not in remove]
        if label=='month':
            sample_ = [r for r in sample_ if history[old[r[0]]]['issue'][:7]==r[0]]
            require(len(sample_)==26,'Issue months')
        if label=='lag2':
            sample_ = sample_[1:]
            for i,u in enumerate(sample_):
                u[1] = full[i][1]
        z = np.array([r[1:] for r in sample_]).T
        t,_ = gap.measure(*z)
        close(float(gap_values(z[:3][None])[0]),t['residual'],1e-7)
        if label not in ('month','lag2'):
            require(t==rec['data'][use]['both' if remove else 'all']['lag_price'],'Observed values')
        ix = np.array([old[u[0]] for u in sample_])
        target[label] = (ix,t)
    return target


def simulation(H,eps,markets):
    parts = {s:[] for s in markets}
    for block in np.split(eps,len(eps)//1024):
        a = (block@H.T).reshape(len(block),3,28)
        for s,(ix,_) in markets.items():
            subset = a[:,:,ix].copy()
            if s=='lag2':
                subset[:,0] = a[:,0,:-1]
            parts[s].append(gap_values(subset))
    return {k:np.concatenate(v) for k,v in parts.items()}


def validate(v):
    check_hashes(v,FILES)
    require(v['plan']==PLAN and list(v['windows'])==PLAN['windows'] and v['cases']==288
            and v['tape']==read(sample.OUT)['tape'],'Scope')
    for k,r in v['windows'].items():
        require(r['observed']['n']==dict(full=28,month=26,omit=26,physical=18,short=16,lag2=27)[k],
                'Sample count')
        for j in ['at_least','printed']:
            z = r[j]
            require(0<=z[0]<=z[1]<=z[2]<=PLAN['draws'],'Counts')
        require(all(y>=x for x,y in zip(r['at_least'],r['printed'],strict=True)),'Lower bound')
    return v


def run(base,panel,source,archive,out):
    private_directory(out)
    sig = fingerprints(FILES)
    tapes = archive/'tape.npy'
    require(digest(tapes)==read(sample.OUT)['tape'],'Sign tape')
    indices = np.load(tapes,allow_pickle=False)
    require(np.array_equal(indices,sample.tape()),'Seed')
    keys = sample.sr.Starts(next(sample.sr.designs())).eps
    eps = np.ascontiguousarray(keys[indices[:,:63],:3].reshape(len(indices),-1))
    targets = markets(base,panel)
    record = []
    for i,_,raw,_,_ in sample.joint.loads(source):
        H = np.stack(raw[1:]).reshape(84,-1)
        answers = simulation(H,eps,targets)
        for tag,a in answers.items():
            t = targets[tag][1]
            require(len(a)==PLAN['draws'] and np.isfinite(a).all(),'Complete sample')
            record.append(dict(id=i,window=tag,at_least=int(np.sum(a>=t['residual'])),
                          printed=int(np.sum(a>=t['print_lower'])),p95=float(np.quantile(a,.95)),
                          median=float(np.median(a))))
        if i%48==47:
            print(i+1,flush=True)
    def bounds(v):
        return [min(v),float(np.median(v)),max(v)]
    summaries = {}
    for k,(_,t) in targets.items():
        section = [r for r in record if r['window']==k]
        summaries[k] = dict(observed=t,**{j:bounds([r[j] for r in section]) for j in
                               ['at_least','printed','median','p95']})
    v = validate(dict(sha256_lf=sig,plan=PLAN,windows=summaries,cases=len(record)//len(targets),
                      tape=digest(tapes)))
    return finish(out,v,{'gaps.csv':record})


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    for name in ('base','panel','source','archive','out'):
        cli.add_argument('--'+name,type=Path,required=True)
    cli.add_argument('--publish',action='store_true')
    args = cli.parse_args()
    v = run(args.base,args.panel,args.source,args.archive,args.out)
    if args.publish:
        write_json(OUT,validate(v))
