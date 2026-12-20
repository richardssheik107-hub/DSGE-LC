"""Frozen operating-policy responses. Exact integration at impact, common random continuations."""
import argparse
import json
from pathlib import Path

import numpy as np

from . import common_operations as core
from .record import (VERIFY,check_hashes,fingerprints,digest,private_directory,close,
                     write_json,write_csv,read,rows,require,finish)

FILES = [*core.FILES,core.OUT,Path(__file__).resolve()]
OUT = VERIFY/'lc_evidence_operating_response_20261220.json'
PLAN = dict(order=6,models=['R116','O114'],initial={'R116':[1.,0.,1.5],'O114':[1.]},
            dates=61,blocks=16,at=[4,8,16],seed=202612205901,kernel=16,limit=1e-8,
            settlement=1e-12,columns=['demand','material'],checkpoints=[0,1,2,3,4,5,6,12,24,36,48,60],
            note='All current signs crossed with independent future tapes shared by both shocks '
                 'and all initial stocks. Impact is after the shock. Level differences only. '
                 'A failed full sample has no accepted conditional means.')
NAMES = [*core.rr.FIELDS,'active','line_expense','R','S','delta_R','execution','ratio','run',
         'intensity','expected','variance','risk','basis','producer','service','wallet']


def tapes():
    return np.random.default_rng(PLAN['seed']).integers(16,size=(PLAN['blocks'],PLAN['dates']-1))


class Log:
    def __init__(self,f):
        self.f = f
        self.last = None

    def __call__(self,x):
        y = self.f(x)
        self.last = (x,y)
        return y


def step(m,f,mod,x):
    captured = Log(f)
    z,checks = mod.evaluate(m,captured,x)
    y = m.successors(x,z)
    n = len(x)
    if np.array_equal(captured.last[0],y.reshape(-1,m.ns)):
        nxt = captured.last[1]
    else:
        nxt = f(y.reshape(-1,m.ns))
    p1 = nxt['spot'].reshape(n,16)
    expected = p1@m.prob
    var = ((p1-expected[:,None])**2)@m.prob
    R = z.get('revision',x[:,17])
    z.update(R=R,S=x[:,17],delta_R=R-x[:,17],execution=z['q']-R,ratio=z['q']/z['capacity'],
             run=z['active']/z['capacity'],intensity=z['q']/z['active'],
             expected=expected,variance=var,risk=expected-z['forward'],basis=z['forward']-z['spot'],
             producer=z['h'][:,0],service=z['h'][:,1],wallet=z['h'][:,2])
    outcomes = np.column_stack([z[k] for k in NAMES])
    require(outcomes.shape==(n,len(NAMES)) and np.isfinite(outcomes).all(),'Output')
    info = []
    for k,r in enumerate(checks):
        label = str(r['raw'].get('message',''))
        reason = label or ('feasibility' if r['floor']<=0 else 'settlement' if
                 r['settlement']>PLAN['settlement'] else r['binding'] if r['peak']>PLAN['limit'] else '')
        info.append(dict(component=r['binding'],reason=reason,stop=bool(label),
                         values=r['raw'],peak=r['peak'],floor=r['floor'],settlement=r['settlement']))
    return outcomes,y,info


def packet(m,f,mod,initial,tape):
    x = np.tile(m.base,(16,1))
    x[:,18] *= initial
    x[:,:4] += m.eps*np.asarray(m.p.shock_scales)
    states,outputs,errors = [],[],[]
    for t in range(PLAN['dates']):
        z,y,diagnostics = step(m,f,mod,x)
        states.append(x)
        outputs.append(z)
        errors.append(diagnostics)
        if any(r['stop'] for r in diagnostics):
            break
        if t<PLAN['dates']-1:
            x = y[:,tape[t]]
    return np.stack(states),np.stack(outputs),errors


def save(dest,states,outputs,errors):
    reasons = [dict(h=t,sign=k,**r) for t,a in enumerate(errors) for k,r in enumerate(a) if r['reason']]
    fields = sorted({k for a in errors for r in a if not r['stop'] for k in r['values']})
    raw = np.array([[[r['values'].get(k,np.nan) for k in fields] for r in a] for a in errors])
    numeric = [r for group in errors for r in group if not r['stop']]
    with dest.open('xb') as h:
        np.savez_compressed(h,states=states,levels=outputs,residuals=raw,fields=fields,
                            slack=np.array([[r['floor'] if not r['stop'] else np.nan for r in g] for g in errors]))
    item = dict(failed=reasons,requested=16*PLAN['dates'],attempted=16*len(states),
                peak=max((r['peak'] for r in numeric),default=None),
                floor=min((r['floor'] for r in numeric),default=None),
                settlement=max((r['settlement'] for r in numeric),default=None),
                numerical=len(numeric),digest=digest(dest))
    write_json(dest.with_suffix('.json'),item)


def integrate(values,eps,j):
    require(values.ndim==4 and values.shape[2]==16 and np.array_equal(
        np.unique(eps[:,j],return_counts=True)[1],[8,8]),'Kernel')
    a = values[:,:,eps[:,j]>0,:].mean(2)
    b = values[:,:,eps[:,j]<0,:].mean(2)
    r = .5*(a-b)
    require(float(np.max(abs(r[:,0]-r[0,0])))<1.e-12,'Repeated impact')
    se = r.std(axis=0,ddof=1)/len(r)**.5
    return a.mean(0),b.mean(0),r.mean(0),se


def reduce(blocks,m,state,table):
    ok = all(not r['failed'] and r['attempted']==r['requested'] for _,r in blocks)
    res = dict(complete=ok,packets=[r['digest'] for _,r in blocks],initial=state,
               attempted=sum(r['attempted'] for _,r in blocks),requested=sum(r['requested'] for _,r in blocks),
               failed=sum(len(r['failed']) for _,r in blocks),
               peak=max((r['peak'] for _,r in blocks if r['peak'] is not None),default=None),
               minimum=min((r['floor'] for _,r in blocks if r['floor'] is not None),default=None),
               settlement=max((r['settlement'] for _,r in blocks if r['settlement'] is not None),default=None))
    if not ok:
        return res
    values = []
    for path,r in blocks:
        with np.load(path,allow_pickle=False) as data:
            x = data['levels']
            require(x.shape==(PLAN['dates'],16,len(NAMES)) and np.isfinite(x).all(),'Dimensions')
            close(float(abs(data['residuals']).max()),r['peak'],1.e-14)
            close(float(data['slack'].min()),r['floor'],1.e-14)
            values.append(x)
    z = np.stack(values)
    def col(k):
        return z[:,:,:,NAMES.index(k)]
    for gap in (col('physical')-col('inv')-col('earmarked')-col('client'),
                col('own')+col('toll')-col('q'),col('risk')+col('forward')-col('expected'),
                col('basis')-col('forward')+col('spot'),col('ratio')-col('run')*col('intensity'),
                col('S')+col('delta_R')+col('execution')-col('q'),
                col('producer')+col('service')+col('wallet')):
        close(float(abs(gap).max()),0.,1.e-12)
    res['minimum_variance'] = float(col('variance').min())
    res['response'] = {}
    for j,name in enumerate(PLAN['columns']):
        signs = m.eps[:,j]
        a,b,r,se = integrate(z,m.eps,j)
        # Independent form: E[eps_j * outcome], under equiprobable signs.
        close(float(abs(r-np.mean(z*signs[None,None,:,None],axis=(0,2))).max()),0.,1.e-12)
        short = {}
        for n in PLAN['at'][:-1]:
            short[n] = integrate(z[:n],m.eps,j)[2]
        series = {}
        for i,label in enumerate(NAMES):
            peak = int(np.argmax(abs(r[:,i])))
            series[label] = dict(impact=float(r[0,i]),peak=peak,extreme=float(r[peak,i]),
                         end=float(r[-1,i]),max_se=float(max(se[:,i])),
                         se_end=float(se[-1,i]),half_gap=float(max(abs(r[:,i]-short[8][:,i]))))
            for t in range(len(r)):
                table.append(dict(initial=state,target=name,h=t,variable=label,plus=a[t,i],
                            minus=b[t,i],base=(a[t,i]+b[t,i])*.5,response=r[t,i],mc_se=se[t,i],
                            first_four=short[4][t,i],first_eight=short[8][t,i]))
        res['response'][name] = series
    return res


def validate(v):
    check_hashes(v,FILES)
    name = v['case']
    require(v['design']==PLAN and v['fields']==NAMES and name in PLAN['models'] and
            v['weights']==read(core.OUT)['cases'][name]['policy'],'Version')
    require([z['initial'] for z in v['states']]==PLAN['initial'][name],'Stocks')
    for z in v['states']:
        require(z['requested']==PLAN['blocks']*16*PLAN['dates'] and
                z['complete']==(z['failed']==0 and z['requested']==z['attempted']) and
                len(z['packets'])==PLAN['blocks'] and ('response' in z)==z['complete'],'Exposure')
        if z['complete']:
            require(z['peak']<=PLAN['limit'] and z['settlement']<=PLAN['settlement'] and
                    min(z['minimum'],z['minimum_variance'])>0,'Domain')
            for u in PLAN['columns']:
                r = z['response'][u]
                require(set(r)==set(NAMES),'Fields')
                for k in ('impact','end'):
                    close(r['spot'][k]+r['basis'][k],r['forward'][k],1e-12)
                    close(r['expected'][k]-r['risk'][k],r['forward'][k],1e-12)
    return v


def run(base,e,out,name,resume):
    key = core.PLAN['cases'].index(name)
    file = core.files(base,e)[key]
    m,f,mod = core.policy(file,name)
    ref = core.validate(read(core.OUT))['cases'][name]
    require(ref['checks']['passed']==2208 and ref['policy']==digest(file),'Same policy')
    require(np.array_equal(m.prob,np.ones(16)/16) and len(np.unique(m.eps,axis=0))==16,'Signs')
    header = dict(design=PLAN,case=name,weights=digest(file),sha256_lf=fingerprints(FILES),fields=NAMES)
    if resume:
        require(read(out/'start.json')==header and not (out/'audit.json').exists(),'Resume identity')
    else:
        private_directory(out)
        write_json(out/'start.json',header)
        write_json(out/'signs.json',dict(at_zero=m.eps.tolist(),continuations=tapes().tolist()))
    require(read(out/'signs.json')==dict(at_zero=m.eps.tolist(),continuations=tapes().tolist()),'Sequence')
    summary,table = [],[]
    for i,initial in enumerate(PLAN['initial'][name]):
        blocks = []
        for j,tape in enumerate(tapes()):
            dest = out/f'packet{i}_{j:02}.npz'
            if not dest.exists():
                save(dest,*packet(m,f,mod,initial,tape))
            item = read(dest.with_suffix('.json'))
            require(item['digest']==digest(dest),'Archive integrity')
            blocks.append((dest,item))
            print(name,initial,j,item['peak'],len(item['failed']),flush=True)
        summary.append(reduce(blocks,m,initial,table))
    v = validate(dict(**header,states=summary,signals=digest(out/'signs.json')))
    return finish(out,v,{'girf.csv':table} if table else {})


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    for k in ('base','e','out'):
        cli.add_argument('--'+k,type=Path,required=True)
    cli.add_argument('--case',choices=PLAN['models'],required=True)
    cli.add_argument('--resume',action='store_true')
    opts = cli.parse_args()
    run(opts.base,opts.e,opts.out,opts.case,opts.resume)
