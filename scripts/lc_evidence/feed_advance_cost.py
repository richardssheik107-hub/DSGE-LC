"""Downstream opportunity cost of an extra unit prepared one month early.
Marginal price-taking deviation at the contractual allocation; no new policy is fitted.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from . import feed_accounts as ac
from .record import (VERIFY,check_hashes,close,digest,fingerprints,finish,private_directory,read,require,
                     rows,write_json)

fs = ac.fs
OUT = VERIFY/'lc_evidence_feed_advance_cost_20261223.json'
FILES = [*ac.FILES,ac.OUT,Path(__file__).resolve()]
PLAN = dict(agents=ac.PLAN,branches=16,tags=['impact','matched','second'],width=32,
            interpretation='Downstream payer. Advance one gross unit today, save the surviving fraction '
                           'of the point invoice next month. Hold the quantity due and prices fixed.')
FIELDS = ['spot','point','store','rush','loss','time','risk','future','advance','gap','margin',
          'without_fee','benefit_at_due','risk_neutral_gap']


def margin(m,z,f):
    p = m.p
    n = len(z['spot'])
    def nxt(k):
        return f[k].reshape(n,-1)
    M = p.beta*(f['consumption'][:,2].reshape(n,-1)/z['consumption'][:,2,None])**(-p.gamma[2])
    p1 = nxt('spot')+m.tau*nxt('charge')
    point = z['spot']+m.tau*z['charge']
    storage = np.full(n,m.charge_store)
    rush = -m.share*z['U']
    pre = point+rush+storage
    close(abs(p1-nxt('point_price')).max(),0.,1.e-12)
    close(abs(pre-z['advance_price']).max(),0.,1.e-12)
    expected = (M*p1)@m.prob
    cost = pre-m.loss*expected
    mean = p1@m.prob
    discount = M@m.prob
    risk = -m.loss*((M-discount[:,None])*(p1-mean[:,None]))@m.prob
    time = m.loss*(1.-discount)*mean
    spoil = (1.-m.loss)*mean
    lhs = point-mean+time+risk+spoil+rush+storage
    close(abs(cost-lhs).max(),0.,1.e-12)
    benefit = (p.alpha_c*nxt('pb')*nxt('yb')/nxt('due')*M)@m.prob
    # Equivalent shadow expression, using one net change relative to payment entirely at delivery.
    alt = benefit-expected-m.e/m.loss*cost
    deviation = np.abs(alt-z['shadow_due'])
    require(np.allclose(m.prob,np.full(16,1./16),rtol=0.,atol=1.e-15)
            and deviation.max()<1.e-8,'Invoice and shadow')
    values = np.stack([z['spot'],point,storage,rush,spoil,time,risk,mean,pre,cost,cost/z['spot'],
                       cost-storage,cost/m.loss,cost-risk],axis=1)
    require(values.shape==(n,len(FIELDS)) and np.isfinite(values).all(),'Price units')
    return values,deviation


def summary(x):
    return {label:dict(n=len(col),below=int(np.sum(col<0)),above=int(np.sum(col>0)),
                       lo=float(col.min()),hi=float(col.max()),avg=float(col.mean()))
            for label,col in zip(FIELDS,x.T,strict=True)}


def one(root,key,ref):
    folder = root/('原料投影冻结' if fs.RULES[key]=='projection' else '原料冻结6')/key
    info = read(folder/'audit.json')
    m,rule,sha,change = fs.rule(root,key)
    require(digest(folder/'audit.json')==ref['source'] and sha==ref['policy'] and change==ref['correction'],
            'Reference')
    sample = rows(folder/'rows.csv',info['local_sha256']['rows.csv'])
    center = m.center[None].copy()
    center[:,m.hslice] = m.base[m.hslice]
    h = np.column_stack([center[:,m.hslice],-center[:,m.hslice].sum(1)])
    z = m.recover(center,m.positive_anchor[None],h)
    future = {k:np.repeat(u,16,axis=0) for k,u in z.items()}
    vals,d = margin(m,z,future)
    v = dict(policy=sha,correction=change,anchor=dict(zip(FIELDS,vals[0].tolist(),strict=True)),groups={})
    saved = []
    for tag,tape in fs.ft.a.driver(6).tapes():
        obs = [r for r in sample if r['tag']==tag]
        require(len(obs)==tape.size and len({(r['path'],r['t']) for r in obs})==tape.size and
                all(r['valid']=='True' and int(r['sign'])==tape[int(r['path']),int(r['t'])] for r in obs),'Dates')
        all_values = []
        gap,err = 0.,0.
        for i in range(0,len(obs),PLAN['width']):
            batch = obs[i:i+PLAN['width']]
            x = np.array([json.loads(r['state']) for r in batch])
            z = rule(x)
            f = rule(m.successors(x,z).reshape(-1,m.ns))
            y,diff = margin(m,z,f)
            forecast = f['spot'].reshape(-1,16)@m.prob
            for label,series in [('forecast',forecast),('spot',z['spot']),('advance_price',z['advance_price']),
                                 ('point_price',z['point_price']),('q',z['q']),('c',z['c'])]:
                err = max(err,float(abs(series-np.array([float(r[label]) for r in batch])).max()))
            gap = max(gap,float(diff.max()))
            require(err<1.e-10,'Same decision rule')
            all_values.append(y)
            saved.extend(dict(design=key,sample=tag,path=r['path'],date=r['t'],
                              **dict(zip(FIELDS,a.tolist(),strict=True))) for r,a in zip(batch,y,strict=True))
        v['groups'][tag] = dict(replay=err,invoice_gap=gap,summary=summary(np.vstack(all_values)))
        print(key,tag,err,gap,v['groups'][tag]['summary']['margin'],flush=True)
    return v,saved


def validate(v):
    check_hashes(v,FILES)
    ref = ac.validate(read(ac.OUT))
    require(v['plan']==PLAN and list(v['cases'])==list(fs.RULES),'Plan')
    for key,z in v['cases'].items():
        require(z['policy']==ref['cases'][key]['policy'] and z['correction']==ref['cases'][key]['correction']
                and list(z['groups'])==PLAN['tags'],'Rules')
        for t,n in zip(PLAN['tags'],[16,2208,552],strict=True):
            g = z['groups'][t]
            require(g['replay']<1.e-10 and g['invoice_gap']<1.e-8 and list(g['summary'])==FIELDS,'Crosschecks')
            for field,b in g['summary'].items():
                require(b['n']==n and b['lo']-1.e-14<=b['avg']<=b['hi']+1.e-14 and
                        0<=b['above']+b['below']<=n,'Support')
            s = {k:u['avg'] for k,u in g['summary'].items()}
            close(s['gap'],s['point']-s['future']+sum(s[j] for j in ['risk','time','loss','rush','store']),1.e-12)
    return v


def run(root,out):
    private_directory(out)
    ref = ac.validate(read(ac.OUT))
    v = dict(plan=PLAN,sha256_lf=fingerprints(FILES),cases={})
    saved = []
    for key in fs.RULES:
        v['cases'][key],table = one(root,key,ref['cases'][key])
        saved.extend(table)
    return finish(out,validate(v),{'margins.csv':saved})


if __name__=='__main__':
    c = argparse.ArgumentParser()
    for name in ('root','out'):
        c.add_argument('--'+name,type=Path,required=True)
    c.add_argument('--publish',action='store_true')
    a = c.parse_args()
    v = run(a.root,a.out)
    if a.publish:
        write_json(OUT,v)
