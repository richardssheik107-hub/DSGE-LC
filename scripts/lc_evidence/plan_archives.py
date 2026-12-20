"""Match nonlinear, audited R7 path observations to the exact same local shocks and dates."""
import argparse
from pathlib import Path

import numpy as np

from . import plan_innovations as pi, reserved_risk as rr
from .record import (VERIFY,check_hashes,close,fingerprints,finish,private_directory,read,
                     require,rows,write_json)

FILES = list(dict.fromkeys([*pi.FILES,pi.OUT,*rr.FILES,rr.OUT,rr.base.OUT,Path(__file__).resolve()]))
OUT = VERIFY/'lc_evidence_plan_archives_20261220.json'
PLAN = {'B9':['anchor','other1'],'R26':['anchor','initial_1']}


def ledger(base,key):
    if key=='B9':
        v = rr.base.validate(read(rr.base.OUT))
        folder,name,field = '分批冻结验证','paths.csv','group'
    else:
        v = rr.validate(read(rr.OUT)['support'])
        folder,name,field = '备货敏感性验证','observations.csv','tag'
    db = base/'合同与生产_20261220'/folder
    require(read(db/'audit.json')==v,'Wrong validation run')
    table = rows(db/name,v['local_sha256'][name])
    for group in PLAN[key]:
        data = sorted([r for r in table if r[field]==group],key=lambda r:(int(r['path']),int(r['t'])))
        require([(int(r['path']),int(r['t'])) for r in data]==[
            (j,h) for j in range(8) for h in range(69)],'All dates and histories needed')
        require(all(0<float(r['floor']) and float(r['peak'])<=1e-8 and float(r['settlement'])<=1e-12
                    and r.get('valid','True')=='True' for r in data),'Do not select successful dates')
        values = np.array([[float(r[k]) for k in ('spot','q','planned')] for r in data]).reshape(8,69,3)
        ids = np.array([int(r['sign']) for r in data]).reshape(8,69)
        yield group,np.log(values),ids


def tangent(ir,eps):
    y = np.zeros((*eps.shape[:2],3))
    for t in range(y.shape[1]):
        y[:,t:] += np.einsum('bs,hsj->bhj',eps[:,t],ir[:len(ir)-t])
    return y


def times(u):
    p,q,s = u.transpose(2,0,1)
    t = np.arange(pi.START,pi.END)
    return p[:,t]-p[:,t-1],p[:,t-1]-p[:,t-2],q[:,t]-q[:,t-1],s[:,t-1]-q[:,t-1]


def metrics(data):
    p,l,q,g = (a-a.mean(axis=1,keepdims=True) for a in data)
    norm = np.linalg.norm
    def joint(x):
        scale = norm(x)*norm(q)
        return [float(np.sum(x*y)/scale) for y in (q,g,q-g)]
    return dict(now=joint(p),lag=joint(l),tracking=float(np.sum(q*g)/norm(q)/norm(g)),
                ratio=float(norm(p)/norm(q)),error=float(norm(q-g)/norm(q)))


def validate(v):
    check_hashes(v,FILES)
    require(v['plan']==PLAN and v['market']==pi.target(),'Scope')
    require(list(v['scenarios'])==list(PLAN),'No dropped policy')
    for name,sets in v['scenarios'].items():
        require(list(sets)==PLAN[name]+['pooled'],'Groups')
        for k,t in sets.items():
            require(t['n']==(16 if k=='pooled' else 8),'History count')
            for fit in ('local','R7'):
                result = t[fit]
                for direction in ('now','lag'):
                    a,b,c = result[direction]
                    close(a,b+c)
                    require(abs(a)<=1+1e-12,'Correlation')
                require(abs(result['tracking'])<=1+1e-12 and result['ratio']>0,'Scales')
    return v


def run(base,out):
    folder = private_directory(out)
    sig = fingerprints(FILES)
    eps = pi.db.rg.rv.Reserved(**pi.db.rg.SCOPE['chosen']).eps
    loads = {k:h for k,_,h in pi.loading_sets(base) if k in PLAN}
    scenarios,detail = {},[]
    for name in PLAN:
        model = {}
        both = []
        for group,y,ids in ledger(base,name):
            linear = tangent(loads[name],eps[ids])
            actual = times(y)
            local = times(linear)
            x,l,q,s,_ = pi.expose(loads[name])[0]
            for a,z in zip(local,(x,l,q,s),strict=True):
                np.testing.assert_allclose(a,np.einsum('hts,bts->bh',z,eps[ids[:,:pi.END],:3]),atol=1e-12)
            both.append((y,linear))
            model[group] = dict(n=8,local=metrics(local),R7=metrics(actual))
            for i in range(len(y)):
                for k,v in [('R7',actual),('local',local)]:
                    r = metrics([a[i:i+1] for a in v])
                    detail.append(dict(scenario=name,group=group,path=i,rule=k,**r))
        y,linear = [np.vstack(t) for t in zip(*both,strict=True)]
        model['pooled'] = dict(n=16,local=metrics(times(linear)),R7=metrics(times(y)))
        scenarios[name] = model
    v = validate(dict(plan=PLAN,market=pi.target(),sha256_lf=sig,scenarios=scenarios))
    return finish(folder,v,{'paths.csv':detail})


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--base',type=Path)
    cli.add_argument('--out',type=Path)
    cli.add_argument('--publish',action='store_true')
    opt = cli.parse_args()
    if opt.base or opt.out:
        require(opt.base and opt.out,'Both directories required')
        v = run(opt.base,opt.out)
        if opt.publish:
            write_json(OUT,v)
    else:
        require(not opt.publish,'Full rerun required')
        v = validate(read(OUT))
    for k,t in v['scenarios'].items():
        print(k,t['pooled'])
