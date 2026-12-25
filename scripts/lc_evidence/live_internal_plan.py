"""#436. Keep endogenous schedules and price the complete conditional distribution."""
import argparse
from pathlib import Path

import numpy as np

from . import live_deep_credit as d
from .record import (ROOT, VERIFY, read, require, digest, rows, check_hashes, fingerprints,
                     private_directory, finish, write_json)

DOC = ROOT/'references/lc_evidence_live_internal_plan_20261225.json'
P = read(DOC)
OUT = VERIFY/DOC.name
FILES = [*d.FILES,d.OUT,DOC,Path(__file__).resolve()]
FIELDS = ['schedule','physical','lag_basis','price','q','stock','basis','premium','jensen',
          'level_premium','prior_price','prior_q','prior_stock','price_variance','q_variance',
          'lower_q','upper_q','min_price','max_price']
T = d.combined.base.op.T['raw']


def same(x,y):
    np.testing.assert_allclose(x,y,rtol=1.e-11,atol=1.e-11)


def saved(study,version,mode,depth,record):
    _,t,cert,x,v = d.inputs(study,mode,version,depth)
    require(t.artifact==record['policy'] and t.closure=='worker','Policy')
    if depth==6:
        folder = study/'实据校核_20261225'/'六期借款A'/mode
        r = read(folder/'audit.json')
        check_hashes(r,d.FILES)
        require(r['previous']==cert['artifact'] and r['artifact']==record['artifact'] and
                r['policy']==t.artifact and r['passed'],'Verified long policy')
        if r['reused']:
            require(r['previous']==r['artifact'],'Exact reuse')
        else:
            require(r['artifact']==digest(folder/'solution.npz'),'Revised long policy')
            with np.load(folder/'solution.npz',allow_pickle=False) as a:
                v = [a[f'v{j}'] for j in range(7)]
                x = t.state(v)
                for i,z in enumerate(x):
                    same(a[f'x{i}'],z)
        key = r['artifact']
    else:
        require(depth==5 and cert['passed'],'Original five-period witness')
        key = cert['artifact']
    verdict = d.check.tree(t,x,v)
    limit = t.measure(x,v)['limit']
    require(d.accepted(verdict,limit) and verdict['branches']==16*(8**depth-1)//7,
            'Joint feasibility and raw limits')
    if depth==6:
        require(verdict==record['verification'] and limit==record['trace'][-1]['limit'],
                'Identical archived long audit')
    return t,x,v,dict(mode=mode,depth=depth,artifact=key,limit=limit,branches=verdict['branches'])


def extract(t,x,v,j):
    n = 8**j
    m = t.m
    require(j+1<len(v)-1 and len(x[j])==n and len(x[j+1])==n*8,'Two dynamic decisions')
    prev = t.allocation(x[j-1],v[j-1])
    z = t.allocation(x[j],v[j])
    require(np.array_equal(m.prob,np.full(16,1/16)),'Original kernel')
    future = m.successors(x[j],z)
    same(future[:,1::2].reshape(-1,27),x[j+1])
    same(future[:,:,17],np.broadcast_to(z['planned'][:,None],(n,16)))
    f = t.allocation(future.reshape(-1,27),np.repeat(v[j+1],2,axis=0))
    direct = t.allocation(x[j+1],v[j+1])
    for key in ['q','spot','physical','forward','consumption','inv','h']:
        same(f[key][::2],direct[key])
        same(f[key][1::2],direct[key])
    now = lambda k:z[k][:,None]
    ahead = lambda k:f[k].reshape(n,16)
    P0,F,N,Q,I = map(now,['spot','forward','planned','q','physical'])
    S,Y,R,H = map(ahead,['spot','q','physical','forward'])
    require(all(w.min()>0. for w in [P0,F,N,Q,I,S,Y,R,H]),'Positive prices and levels')
    w = m.p.beta*(z['consumption'][:,1,None]/f['consumption'][:,1].reshape(n,16))**m.p.gamma[1]
    mean = lambda y:y@m.prob
    r = mean(w*(N-Y))
    implied = mean(w*Y)/mean(w)
    folded = t.equations(x[j],z,direct,False)[:,18]
    same(folded,r)
    same(t.equations(x[j],z,direct,True)[:,18],r/m.qref)
    same(N[:,0]-implied,r/mean(w))
    require(np.max(np.abs(r))<=T and np.max(np.abs(r/m.qref))<=T,'Production plan row')
    price = np.log(S/P0)
    quantity = np.log(Y/Q)
    basis = np.log(F[:,0]/P0[:,0])
    expected = mean(S)
    premium = np.log(expected/F[:,0])
    premium_level = expected-F[:,0]
    jensen = np.log(expected)-mean(np.log(S))
    same(mean(price),basis+premium-jensen)
    same(premium_level,F[:,0]*np.expm1(premium))
    require(jensen.min()>=-1.e-12,'Jensen gap')
    old = lambda k:np.log(z[k]/np.repeat(prev[k],8))
    values = np.column_stack([np.log(N/Q),np.log(mean(Y)/Q[:,0]),basis,mean(price),mean(quantity),
             mean(np.log(R/I)),mean(np.log(H/S)),premium,jensen,premium_level,old('spot'),
             old('q'),old('physical'),price.var(1),quantity.var(1),quantity.min(1),quantity.max(1),
             price.min(1),price.max(1)])
    require(values.shape==(n,len(FIELDS)) and np.isfinite(values).all(),'Finite observations')
    same(values[:,3:7],np.stack([np.log(direct[k]/np.repeat(z[k],8)).reshape(n,8).mean(1)
                                 for k in ['spot','q','physical']]+[
                      np.log(direct['forward']/direct['spot']).reshape(n,8).mean(1)],axis=1))
    return values,float(abs(r).max())

def summary(values):
    x = values
    rms = lambda u:float(np.sqrt(np.mean(u**2)))
    return dict(n=len(x),endpoints=[x[:,0].min().item(),x[:,0].max().item()],
             tilt=rms(x[:,0]-x[:,1]),growth_jensen=rms(x[:,1]-x[:,4]),
             basis=rms(x[:,2]),premium=rms(x[:,7]),jensen=rms(x[:,8]),
             price=rms(x[:,3]),benefit_positive=int((x[:,9]>0.).sum()),
             range_break=int(((x[:,0]<x[:,15]-T)|(x[:,0]>x[:,16]+T)).sum()))


def table_key(mode,depth,layer):
    return f'{mode}_{depth}_{layer}.csv'


def load(folder,report,mode,depth,j):
    name = table_key(mode,depth,j)
    table = rows(folder/name,report['local_sha256'][name])
    require([int(r['parent']) for r in table]==list(range(8**j)),'Every parent')
    z = np.array([[float(r[c]) for c in FIELDS] for r in table])
    require(report['layers'][name]['statistics']==summary(z),'Parent digest')
    same(z[:,3],z[:,2]+z[:,7]-z[:,8])
    return z


def run(study,version,dest):
    original = d.validate(read(d.OUT))
    cases,layers,tables = [],{},{}
    for mode in P['modes']:
        r = next(c for c in original['cases'] if c['mode']==mode)
        for dep in [5,6]:
            t,x,v,case = saved(study,version,mode,dep,r)
            cases.append(case)
            for horizon,j in P['layers']:
                if dep!=horizon:
                    continue
                z,rmax = extract(t,x,v,j)
                name = table_key(mode,dep,j)
                layers[name] = dict(statistics=summary(z),raw=rmax)
                tables[name] = [dict(parent=i,**dict(zip(FIELDS,row,strict=True))) for i,row in enumerate(z)]
                print(mode,dep,j,rmax,len(z),flush=True)
            del t,x,v
    data = dict(sha256_lf=fingerprints(FILES),fields=FIELDS,layers=layers,cases=cases)
    return finish(dest,data,tables)


def validate(r):
    check_hashes(r,FILES)
    source = d.validate(read(d.OUT))
    require(r['fields']==FIELDS and [(a['mode'],a['depth']) for a in r['cases']]==
            [(m,j) for m in P['modes'] for j in [5,6]],'Both regimes')
    for a in r['cases']:
        z = next(c for c in source['cases'] if c['mode']==a['mode'])
        require(a['limit']<=T and a['branches']==16*(8**a['depth']-1)//7,'Whole-tree bound')
        if a['depth']==6:
            require(a['artifact']==z['artifact'],'Corresponding solution')
    names = [table_key(m,l,j) for m in P['modes'] for l,j in P['layers']]
    require(names==list(r['layers'])==list(r['local_sha256']),'Parent tables')
    for k,v in r['layers'].items():
        w = v['statistics']
        n = 8**int(k[-5])
        require(w['n']==n and w['range_break']==0 and v['raw']<=T and
                0<=w['benefit_positive']<=n,'Dynamic parent rows')
    return r


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--study',type=Path,required=True)
    p.add_argument('--version',choices=['A','B'],required=True)
    p.add_argument('--dest',type=Path,required=True)
    p.add_argument('--public',action='store_true')
    args = p.parse_args()
    require(not args.dest.resolve().is_relative_to(ROOT),'Private tables')
    result = validate(run(args.study,args.version,private_directory(args.dest)))
    if args.public:
        write_json(OUT,result)
