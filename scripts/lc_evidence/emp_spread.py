"""Finite-sample dispersion of the historical contrasts, kept separate by origin."""
import argparse
from pathlib import Path

import numpy as np

from . import emp_covariance as cov
from .record import (ROOT,VERIFY,check_hashes,fingerprints,finish,
                     private_directory,read,require,write_json)

DOC = ROOT/'references/lc_evidence_emp_spread_20261225.json'
OUT = VERIFY/DOC.name
e = cov.e
PLAN = read(DOC)
FILES = list(dict.fromkeys([*cov.FILES,cov.OUT,DOC,Path(__file__).resolve()]))
N = PLAN['replications']


def signs():
    return np.random.default_rng(PLAN['seed']).choice([-1.,1.],size=(N,112,8))


def paths(z,i,tape):
    group = e.S.sp.PLAN['families'][e.S.KEYS[i]]
    active = [0,1,2,3]+[4+j for j in group]
    x = np.zeros((N,len(z['T'])))
    obs = np.empty((N,112,10))
    for j in range(112):
        x = x@z['T'].T+tape[:,j,active]@z['W'].T
        obs[:,j] = x@z['M'][:10].T
    return obs


def moments(x,sd):
    d = np.diff(x,axis=1)
    z = np.stack([d[:,:,5],d[:,:,4],d[:,:,7],x[:,1:,6]-x[:,1:,5],
                  d[:,:,0]-d[:,:,3],d[:,:,1]-d[:,:,2]],axis=2)/sd
    def product(u,v):
        a = u-u.mean(axis=1,keepdims=True)
        b = v-v.mean(axis=1,keepdims=True)
        return a.transpose(0,2,1)@b/(u.shape[1]-1)
    same = product(z,z)
    lead = product(z[:,:-1],z[:,1:])
    return np.column_stack([same[:,i,j] for i,j in e.PAIRS]+[lead[:,i,j] for i,j in e.LAG])


def views():
    v = cov.validate(read(cov.OUT))
    scales = e.validate(read(e.OUT))['scales']
    return {k:(n,np.array(scales[k]),[r for r in v['reports'] if
            r['period']==k and r['result']=='separated']) for k,n in e.pair.VIEWS.items()}


def assess(panel,info):
    result = []
    for key,(n,sd,checks) in info.items():
        for t in PLAN['starts']:
            z = panel[:,t:t+n].copy()
            for ix,w in enumerate(PLAN['inventory']):
                z[:,:,7] = panel[:,t:t+n,7+ix]
                m = moments(z,sd)
                for r in checks:
                    q,index = e.unit(m,r['block'])
                    require(np.array_equal(index,np.arange(len(z))),'Positive dispersion')
                    v = q@r['w']
                    lo,mid,hi = np.percentile(v,[5,50,95])
                    result.append(dict(period=key,block=r['block'],target=r['target'],start=t,
                               inventory=w,n=len(v),at_or_below=int((v<=r['empirical']+PLAN['tol']).sum()),
                               market_high=r['empirical'],model_low=r['lower']+r['empirical'],
                               bottom=v.min(),p05=lo,median=mid,p95=hi,top=v.max()))
    return result


def run(folder,out):
    private_directory(out)
    tape = signs()
    report = []
    info = views()
    for i in range(37):
        _,z = e.S.sp.load(folder,i)
        x = paths(z,i,tape)
        scores = assess(x,info)
        report.extend(dict(candidate=i,**r) for r in scores)
        print(i,len(scores),flush=True)
    summary = []
    for key,(_,sd,checks) in info.items():
        for r in checks:
            subset = [a for a in report if a['period']==key and a['block']==r['block']
                      and a['target']==r['target']]
            fields = dict(period=key,block=r['block'],target=r['target'])
            for name,filtered in [('all',subset),('main',[a for a in subset if a['inventory']==.5]),
                                ('common',[a for a in subset if a['inventory']==.5 and a['candidate']==0]),
                                ('first_fit',[a for a in subset if a['inventory']==.5 and a['candidate']==21])]:
                most = max(filtered,key=lambda a:a['at_or_below'])
                ratios = [a['at_or_below'] for a in filtered]
                summary.append(dict(fields,view=name,m=len(filtered),low=min(ratios),
                       med=float(np.median(ratios)),high=max(ratios),argmax=[most[k] for k in
                       ('candidate','start','inventory')],no_hits=ratios.count(0)))
    rec = dict(plan=PLAN,sha256_lf=fingerprints(FILES),n=N,rows=len(report),summary=summary,
               postselection=True,significance_test=False)
    return finish(out,rec,{'counts.csv':report})


def validate(v):
    check_hashes(v,FILES)
    total = sum(len(h) for n,s,h in views().values())
    require(v['plan']==PLAN and v['rows']==total*37*4*3 and len(v['summary'])==4*total
            and v['n']==N and v['postselection'] and not v['significance_test'],'Grid')
    for row in v['summary']:
        require(0<=row['low']<=row['med']<=row['high']<=N and
                0<=row['no_hits']<=row['m']=={'all':444,'main':148,'common':4,
                                              'first_fit':4}[row['view']],'Counts')
    return v


if __name__=='__main__':
    p = argparse.ArgumentParser()
    for k in ('folder','out'):
        p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--publish',action='store_true')
    args = p.parse_args()
    result = validate(run(args.folder,args.out))
    if args.publish:
        write_json(OUT,result)
    else:
        require(read(OUT)==result,'Replay')
