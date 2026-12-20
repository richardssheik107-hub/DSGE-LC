"""Is the reported production surprise orthogonal to last month's price? Matched windows and draws."""
import argparse
import calendar
import json
from pathlib import Path

import numpy as np
from scipy.linalg import eigvalsh

from . import schedule_envelope as frontier
from .record import (VERIFY,check_hashes,read,require,close,rows,finish,
                     private_directory,write_json,fingerprints)

pi = frontier.pi
VINTAGE = VERIFY/'lc_evidence_plan_vintages_20261220.json'
OUT = VERIFY/'lc_evidence_execution_residual_20261220.json'
FILES = [*frontier.FILES,frontier.OUT,VINTAGE,Path(__file__).resolve()]
PLAN = dict(seed=202612204808,paths=32768,months=63,start=35,signs=16,block=512,
            window=pi.PLAN['window'],drop=[1,2,3,6],details=[0,22,24,35],
            note='New seeds, fixed linear filters. Model population covariance divided by '
                 'output variance and finite-path ratios are distinct. Matched-row '
                 'centering after exclusions. No alignment by maximizing in-sample fit.')


def projections(ms,pairs):
    n = len(ms)
    one = np.ones((n,1))
    def build(name,mask=None,Z=one):
        if mask is None:
            mask = np.ones(n,dtype=bool)
        z = Z[mask]
        q = np.eye(len(z))-z@np.linalg.pinv(z)
        L = np.eye(n)[mask]
        a = L.T@q@L
        require(np.max(abs(a-a.T))+np.max(abs(a@a-a))<1e-11 and
                np.allclose(a@one,0.),'Projection')
        return name,a,int(sum(mask))
    yield build('all')
    sub = np.array([m in pairs for m in ms])
    yield build('tons',sub)
    yield build('others',~sub)
    month = np.array([int(m[-2:]) for m in ms])
    yield build('outside_jan_feb',month>2)
    days = np.array([calendar.monthrange(int(m[:4]),int(m[-2:]))[1] for m in ['2022-11']+ms])
    yield build('month_length',Z=np.column_stack((one,np.diff(np.log(days)))))
    yield build('calendar',Z=np.eye(12)[month-1])
    for k in PLAN['drop']:
        for j in range(n-k+1):
            yield build(f'drop_{k}_{j}',(np.arange(n)<j)|(np.arange(n)>=j+k))


def records(base,vintage):
    prior = base/'合同与生产_20261220/排产分解/正式核验'
    def local(name):
        return rows(prior/name,read(pi.empirical.OUT)['local_sha256'][name])
    raw = local('monthly.csv')[:28]
    adj = local('adjacent.csv')
    early = rows(vintage/'same.csv',read(VINTAGE)['local_sha256']['same.csv'])
    ms = [r['month'] for r in raw]
    require(ms==[r['month'] for r in early]==pi.empirical.months(*PLAN['window']),'Months')
    def a(k,data=raw):
        return np.array([float(z[k]) for z in data])
    price,q,F = a('lag_price'),a('book'),a('plan')
    require(max(abs(a('report',early)-F))<1e-12,'Report vintage')
    direct = np.zeros(28)
    ix = [ms.index(t['month']) for t in adj]
    direct[ix] = a('miss_now',adj)
    require(len(ix)==16,'Common reporting base')
    for name,W,n in projections(ms,[r['month'] for r in adj]):
        den = q@W@q
        weight = (price@W)/den
        def score(value):
            return float(weight@value)
        def bounds(lo,hi):
            return [float(k(weight*lo,weight*hi).sum()) for k in [np.minimum,np.maximum]]
        t = dict(name=name,n=n,main=score(q-F),printed=bounds(q-a('high'),q-a('low')),
                 first=score(q-a('first',early)),last=score(q-a('last',early)),
                 release=score(a('miss')),release_range=bounds(a('ylo')-a('high'),a('yhi')-a('low')),
                 version=score(a('version')),tons=score(direct) if name=='tons' else None)
        close(t['main'],t['release']+t['version'])
        yield W,t


def filters(source):
    meta = frontier.revision.validate(read(frontier.revision.OUT))
    load = rows(source/'ir.csv',meta['local_sha256']['ir.csv'])
    require([int(t['id']) for t in load]==list(range(44)),'Design')
    for r in load:
        a = np.array(json.loads(r['impulse']))
        ir = a[:,:-4].reshape((69,15,4))
        (x,l,q,_,u),_ = pi.expose(ir[:,[0,1,4],:].transpose(0,2,1))
        u[np.arange(len(q)),np.arange(pi.START,pi.END)] -= a[0,-4:-1]
        require(np.max(abs(np.einsum('itj,itk->jk',l,u)))<=1e-14,'Prior knows a current shock')
        yield np.stack([z.reshape(len(l),-1) for z in (x,l,q,u)])


def compress(W,load):
    def weighted_gram(i,j):
        x = load[:,i].reshape(len(load),28,-1)
        y = load[:,j].reshape(len(load),28,-1)
        r = np.einsum('ntlj,ntlk->njk',(W@x).reshape(len(x),28,-1,3),y.reshape(len(x),28,-1,3))
        return (r+r.transpose(0,2,1))/2
    a,b = weighted_gram(1,3),weighted_gram(2,2)
    nominal = np.trace(a,axis1=1,axis2=2)/np.trace(b,axis1=1,axis2=2)
    upper = [eigvalsh(u,v)[-1] for u,v in zip(a,b,strict=True)]
    return dict(nominal_low=float(nominal.min()),nominal_high=float(nominal.max()),
                psd_high=float(max(upper)),index=int(np.argmax(upper)))


def generate():
    rng = np.random.default_rng(PLAN['seed'])
    return rng.integers(PLAN['signs'],size=(PLAN['paths'],PLAN['months']),dtype=np.int8)


def distribution(z,eps,bound,target):
    out = []
    for seq in np.split(eps,len(eps)//PLAN['block']):
        x,l,q,u = ((seq@z.reshape(-1,z.shape[-1]).T).reshape(len(seq),4,-1)).transpose(1,0,2)
        x,l,q,u = [v-v.mean(axis=1,keepdims=True) for v in (x,l,q,u)]
        den = (q*q).sum(1)
        score = (l*u).sum(1)/den
        def total(p):
            return (p*q).sum(1)/np.sqrt(den*(p*p).sum(1))
        out.append(np.column_stack((score,total(x),total(l))))
    a = np.vstack(out)
    require(a.shape==(PLAN['paths'],3) and np.isfinite(a).all(),'Missing simulation')
    yes = a>=target
    return dict(n=len(a),above=yes.sum(0).tolist(),joint=int(np.all(yes,axis=1).sum()),
                lower_print=int((a[:,0]>=bound).sum()),quantiles=np.quantile(a[:,0],
                [.025,.5,.975,.999]).tolist(),maximum=float(a[:,0].max())),a


def validate(v):
    check_hashes(v,FILES)
    require(v['plan']==PLAN and len(v['checks'])==6 and len(v['cases'])==44,'Coverage')
    require(len(v['deletions'])==4 and [r['n'] for r in v['deletions']]==[28,27,26,23],'Deletion sets')
    close(v['checks'][0]['main'],v['target'][0])
    close(v['target'][1],pi.target()[0][0])
    close(v['target'][2],pi.target()[1][0])
    for r in v['checks']:
        close(r['main'],r['release']+r['version'])
        require(r['printed'][0]<=r['main']<=r['printed'][1] and
                r['nominal_low']<=r['nominal_high']<=r['psd_high']+1e-10,'Scale')
    for j,r in enumerate(v['cases']):
        require(j==r['id'] and r['n']==PLAN['paths'] and
                0<=r['joint']<=min(r['above'])<=max(r['above'])<=r['n'] and
                r['above'][0]<=r['lower_print']<=r['n'],'Sample accounting')
    return v


def run(base,source,vintage,out):
    private_directory(out)
    sig = fingerprints(FILES)
    load = np.stack(list(filters(source)))
    checks = [dict(**v,**compress(W,load)) for W,v in records(base,vintage)]
    drops = []
    for k in PLAN['drop']:
        g = [t for t in checks if t['name'].startswith(f'drop_{k}_')]
        drops.append(dict(k=k,n=len(g),low=min(t['main'] for t in g),high=max(t['main'] for t in g),
            gap=min(t['main']-t['psd_high'] for t in g),
            printed_gap=min(t['printed'][0]-t['psd_high'] for t in g)))
    first = checks[0]
    target = [first['main'],*[s[0] for s in pi.target()]]
    m = frontier.revision.grid.rv.Reserved(**frontier.revision.PLAN['anchor'])
    require(np.max(abs(m.eps.T@(m.prob[:,None]*m.eps)-np.eye(4)))<1e-12,'Kernel')
    tape = generate()
    eps = m.eps[tape,:3].reshape(len(tape),-1)
    cases,details = [],[]
    for j,z in enumerate(load):
        result,values = distribution(z,eps,first['printed'][0],target)
        cases.append(dict(id=j,**result))
        if j in PLAN['details']:
            with (out/f'values{j}.npy').open('xb') as f:
                np.save(f,values,allow_pickle=False)
        details.append(dict(id=j,draws=len(values),mean=float(values[:,0].mean()),
                            sd=float(values[:,0].std()),exceed=result['above'][0]))
        if j%10==0:
            print(j,result['above'],result['joint'],flush=True)
    require(sig==fingerprints(FILES),'Sources changed')
    rec = validate(dict(plan=PLAN,sha256_lf=sig,checks=checks[:6],deletions=drops,target=target,cases=cases))
    return finish(out,rec,{'comparisons.csv':checks,'distributions.csv':details})


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ('base','source','vintage','out'):
        cli.add_argument('--'+name,type=Path,required=True)
    cli.add_argument('--publish',action='store_true')
    a = cli.parse_args()
    rec = run(a.base,a.source,a.vintage,a.out)
    if a.publish:
        write_json(OUT,rec)
