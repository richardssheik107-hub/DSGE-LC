"""Check the h=60 splice, report extended responses and locate neutral directions.

The spectral projection is computed at the zero-risk anchor. It does not
turn the stochastic finite-horizon results into a long-run distribution.
"""
import argparse
from pathlib import Path

import numpy as np

from . import response_tail as sim, operating_crosscheck as direct
from .record import (VERIFY,check_hashes,close,digest,fingerprints,finish,private_directory,
                     read,require,write_json)

ir = sim.ir
OUT = VERIFY/'lc_evidence_tail_audit_20261220.json'
FILES = list(dict.fromkeys([*sim.FILES,*direct.FILES,Path(__file__).resolve()]))
PLAN = dict(extension=sim.PLAN,dates=[0,1,12,24,60,120,180],basis=['bond0','bond1','bond2'],
            singular=1.e-9,states=21,linear=['spot','forward','q','c','inv','physical','capacity','j'],
            origin='T6 zero-risk physical-state derivative, levels. 3 independent financial balances. '
                   'Report h=180 stochastic differences and deterministic tangent limits separately.')


def projection(a,count):
    n = len(a)
    u,s,vh = np.linalg.svd(a-np.eye(n))
    require(s[-count]<PLAN['singular']<s[-count-1],'Neutral rank')
    l,r = u[:,-count:],vh[-count:].T
    cross = l.T@r
    require(np.linalg.svd(cross,compute_uv=False).min()>1.e-8,'Defective root')
    pi = r@np.linalg.solve(cross,l.T)
    radius = float(np.max(abs(np.linalg.eigvals(a-pi))))
    err = float(max(abs(a@pi-pi).max(),abs(pi@a-pi).max(),abs(pi@pi-pi).max()))
    power = float(abs(np.linalg.matrix_power(a,180)-pi).max())
    require(radius<1 and err<1.e-9 and power<1.e-7,'Stationary complement')
    return pi,r,dict(count=count,neutral_error=float(s[-count]),next_singular=float(s[-count-1]),
                     radius=radius,check=err,power=power)


def tangent(m,e,name):
    file = e/'建设安排'/('load114.npy' if name=='O114' else 'load116.npy')
    record = read(file.with_name(file.name.replace('load','case').replace('.npy','.json')))
    require(record['pulse']==digest(file) and m.ns==PLAN['states'],'First-order archive')
    link = float(abs(direct.derivatives(m,69)-np.load(file,allow_pickle=False)).max())
    require(link<1.e-10,'Tangent mismatch')
    dx = np.eye(m.ns)
    h = 1.e-23
    x = m.base+1j*h*dx
    z = direct.wrapper(m,'linear')(x)
    a = m.successors(x,z).imag.mean(axis=1).T/h
    b = np.eye(m.ns,4)*m.p.shock_scales
    c = np.stack([z[k].imag/h for k in PLAN['linear']])
    pi,r,report = projection(a,3)
    # Express right neutral directions in the units of the three independent
    # bonds, without setting any balance to zero in the decision rule.
    wealth = r[11:14]
    mapping = float(np.linalg.svd(wealth,compute_uv=False).min())
    require(mapping>1.e-6,'Neutral directions cannot be indexed by balances')
    bond_load = np.linalg.solve(wealth.T,r.T).T
    limit = pi@b
    gap = float(abs(limit-bond_load@limit[11:14]).max())
    require(gap<1.e-11 and np.max(abs(limit[:4]))<1.e-10,'Wealth coordinates')
    report.update(loading_floor=mapping,link=link,reconstruction=gap,
                  persistent=(c@limit).tolist(),assets=limit[11:14].tolist(),
                  shocks=list(m.p.shock_scales),impact=(c@b).tolist(),
                  archived=record['pulse'],state_order=['0:4 shocks','11:14 bonds'])
    return report


def check(e,name,m,f,i,r,signs):
    head = '产线响应' if name=='O114' else '改排响应'
    first = e/head/f'packet0_{i:02}.npz'
    last = e/('延长'+name)/f'next{i:02}.npz'
    require(digest(first)==r['prefix'] and digest(last)==r['digest'],'Payload')
    with np.load(first,allow_pickle=False) as a,np.load(last,allow_pickle=False) as b:
        states = np.concatenate([a['states'],b['states']])
        levels = np.concatenate([a['levels'],b['levels']])
        raw = b['residuals']
        require(raw.shape==(120,16,len(b['keys'])) and np.isfinite(raw).all() and
                states.shape==(181,16,21) and levels.shape==(181,16,len(ir.NAMES)) and
                np.isfinite(states).all() and np.isfinite(levels).all(),'Finite sequence')
        close(float(abs(raw).max()),r['peak'],1.e-14)
        close(float(b['slack'].min()),r['floor'],1.e-14)
        close(float(abs(raw[:,:,list(b['keys']).index('settlement')]).max()),r['settlement'],1.e-14)
    # Prefix 0..60 has already been checked. Re-evaluate h=60 and all subsequent dates.
    a,b = sim.prior.checkpoint(m,f,states[60:],levels[60:],signs)
    for key in ['inv','physical','variance']:
        require(levels[:,:,ir.NAMES.index(key)].min()>0,'Support')
    def at(k):
        return levels[:,:,ir.NAMES.index(k)]
    for err in [at('inv')+at('earmarked')+at('client')-at('physical'),
                at('expected')-at('risk')-at('forward'),at('own')+at('toll')-at('q')]:
        require(abs(err).max()<1.e-12,'Identity')
    return np.concatenate([levels,states[:,:,11:14]],axis=2),max(a,b)


def contrast(data,m,model,old,lin,table):
    fields = ir.NAMES+PLAN['basis']
    results = {}
    for j,label in enumerate(ir.PLAN['columns']):
        plus,minus,mean,se = ir.integrate(data,m.eps,j)
        close(float(abs(mean-np.mean(data*m.eps[None,None,:,j,None],axis=(0,2))).max()),0.,1.e-12)
        brief = {}
        for k,key in enumerate(fields):
            if key in ir.NAMES:
                prev = old['response'][label][key]
                close(prev['impact'],mean[0,k],1.e-13)
                close(prev['end'],mean[60,k],1.e-13)
            extra = {}
            if key in PLAN['linear']:
                extra['tangent_limit'] = lin['persistent'][PLAN['linear'].index(key)][j]
            if key in PLAN['basis']:
                extra['tangent_limit'] = lin['assets'][PLAN['basis'].index(key)][j]
            if extra or key in ['risk','basis','active','run','intensity','toll','own']:
                brief[key] = dict(levels=[float(mean[i,k]) for i in PLAN['dates']],
                                  extreme=float(abs(mean[:,k]).max()),mc_end=float(se[-1,k]),
                                  post120=float(abs(mean[120:,k]-mean[120,k]).max()),**extra)
            for t in range(len(mean)):
                table.append(dict(model=model,target=label,h=t,variable=key,plus=plus[t,k],
                                  minus=minus[t,k],base=(plus[t,k]+minus[t,k])*.5,
                                  response=mean[t,k],mc_se=se[t,k]))
        results[label] = brief
    return results

def validate(v):
    check_hashes(v,FILES)
    require(v['plan']==PLAN and list(v['cases'])==sim.PLAN['models'],'Scope')
    for k,r in v['cases'].items():
        a = sim.validate(r['archive'])
        require(a['case']==k and ('outcomes' in r)==a['passed'],'Completeness')
        m = r['projection']
        require(m['count']==3 and m['radius']<1. and m['power']<1.e-7 and
                m['check']<1.e-9 and m['link']<1.e-10 and m['loading_floor']>1.e-6,'Neutral block')
        if a['passed']:
            require(r['replay']<=1.e-11,'Reconstruction')
            for j,label in enumerate(ir.PLAN['columns']):
                z = r['outcomes'][label]
                for i,key in enumerate(PLAN['linear']):
                    close(z[key]['tangent_limit'],m['persistent'][i][j],1.e-14)
                    require(len(z[key]['levels'])==len(PLAN['dates']) and
                            z[key]['extreme']>=max(map(abs,z[key]['levels'])),'Contrast')
    return v


def run(base,e,out):
    private_directory(out)
    cases,table = {},[]
    old = sim.prior.validate(read(ir.OUT))
    for name in sim.PLAN['models']:
        src = e/('延长'+name)
        v = sim.validate(read(src/'audit.json'))
        file = ir.core.files(base,e)[ir.core.PLAN['cases'].index(name)]
        require(v['policy']==digest(file) and v['case']==name,'Weights')
        m,f,mod = ir.core.policy(file,name)
        a = tangent(m,e,name)
        data = dict(archive=v,projection=a)
        if v['passed']:
            checked = [check(e,name,m,f,i,r,sim.draws()[i]) for i,r in enumerate(v['blocks'])]
            data.update(replay=max(z[1] for z in checked),
                        outcomes=contrast(np.stack([z[0] for z in checked]),m,name,
                                          old['reports'][name]['states'][0],a,table))
        cases[name] = data
        print(name,v['passed'],a['radius'],flush=True)
    report = dict(plan=PLAN,sha256_lf=fingerprints(FILES),cases=cases)
    return finish(out,validate(report),{'long.csv':table} if table else {})


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    for k in ('base','e','out'):
        cli.add_argument('--'+k,type=Path,required=True)
    cli.add_argument('--publish',action='store_true')
    args = cli.parse_args()
    result = run(args.base,args.e,args.out)
    if args.publish:
        write_json(OUT,result)
