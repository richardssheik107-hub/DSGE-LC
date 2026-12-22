"""Frozen conditional responses. Compute all four paired contrasts in each history block."""
import argparse
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from . import plant_audit as pa, queued_audit as qa, queued_revision as qr, marginal_report as mr
from .record import (close,digest,fingerprints,private_directory,read,require,write_json)

FILES = list(dict.fromkeys([*pa.FILES,*qr.FILES,*mr.FILES,mr.OUT,Path(__file__).resolve()]))
CASES = dict(common=['m','same_all'],buffer=['m','214_buffer'],
             active_common=['p','same_all'],active_buffer=['p','214_buffer'],
             front=['q','same_all_front_1'],early_update=['r','same_all_front_all_sum'],
             energy=['r','same_all_front_locked_energy'],energy_update=['r','same_all_front_all_energy'],
             equal=['q','214_buffer_equal_1'],flexible=['q','214_buffer_equal_0'],
             rigid=['q','214_buffer_equal_4'])
FOLDERS = dict(m=['曲率政策','曲率验证'],p=['各线决策','各线冻结'],
               q=['分期政策','分期冻结'],r=['修订政策','修订冻结'])
FIELDS = ['spot','forward','premium','basis','forecast','q','planned','revised','c','due','due_next',
          'ds','physical_delivery','active','capacity','j','q_sc','q_mica','q_salt',
          'toll','committed_own','unassigned','inv','earmarked','client','physical',
          'point_price','advance_price','a_sc','a_mica','a_salt','material','announcement','effective']
PLAN = dict(cases=CASES,h=36,blocks=8,seed=202612230411,generator='PCG64',
            tape='Enumerate 16 impact signs and 16 h=1 signs. For each h=1 sign and each block '
                 'one independent tail is shared across the 16 impact histories. Exact h=0,1. '
                 'No survivors-only aggregation. No reference to realized historical news.',
            pairs=1024,limit=qa.PLAN['limit'],settlement=qa.PLAN['settlement'],fields=FIELDS)


def frozen(root,label):
    engine,name = CASES[label]
    src,out = [root/folder for folder in FOLDERS[engine]]
    mod = dict(m=mr.ma.driver,p=pa.driver,q=qa.driver,r=qr.driver)[engine]()
    info = mod.validate(read(out/name/'audit.json'))
    require(info['accepted'],'Ordinary paths failed: do not use this policy')
    m,path,sha = mod.frozen(name,src,None)
    require(sha==info['policy']==digest(path),'Wrong policy')
    return m,mod.oi.op.au.rat.Frozen(m,False),mod.au.replay(),path,sha,digest(out/name/'audit.json')


def tapes():
    p = PLAN
    rng = np.random.Generator(np.random.PCG64(p['seed']))
    v = rng.integers(16,size=(p['blocks'],16,p['h']-1),dtype=np.int16)
    return np.concatenate([np.tile(np.arange(16,dtype=np.int16)[None,:,None],(len(v),1,1)),v],axis=2)


def vector(m,x,z,checks):
    s = dict(z)
    s['revised'] = (z['q']+x[:,17])/2 if getattr(m,'info','locked')=='all' else x[:,17]
    s['effective'] = x[:,0]
    s['announcement'] = (x[:,0]-x[:,21])/m.now if hasattr(m,'now') else None
    s['material'] = z['m']
    for key in ['a_sc','a_mica','a_salt']:
        if key not in z:
            s[key] = z['active']
    for key in ['basis','premium','forecast']:
        s[key] = np.array([r[key] for r in checks])
    # For non-queued designs the innovation coordinate is recovered from the actual tape below.
    s['announcement'] = s['announcement'] if hasattr(m,'now') else np.zeros(len(x))
    return np.column_stack([s[k] for k in FIELDS])


def decision(m,f,check,x,draw):
    z,rec = check.evaluate(m,f,x)
    valid = np.array([r['peak'] is not None and r['floor']>0 and r['peak']<=PLAN['limit'] and
                      r['settlement']<=PLAN['settlement'] for r in rec])
    if not valid.all():
        return None,[dict(index=int(i),state=x[i].tolist(),diagnostic=rec[i])
                     for i in np.flatnonzero(~valid)]
    a = vector(m,x,z,rec)
    sign = m.eps[draw,0]*m.risk_scale
    if hasattr(m,'now'):
        close(abs(sign-a[:,-2]).max(),0.,1.e-13)
    else:
        a[:,-2] = sign
    err = np.array([[r[k] for k in ('peak','settlement','floor')] for r in rec])
    require(np.isfinite(a).all(),'Invalid observables')
    return (a,err,z),[]


def keep(folder,tag,**fields):
    dest = folder/(tag+'.npz')
    with dest.open('xb') as f:
        np.savez_compressed(f,**fields)
    return digest(dest)


def run(root,label,out):
    m,f,checker,path,sha,prior = frozen(root,label)
    private_directory(out)
    tape = tapes()
    v = dict(plan=PLAN,sha256_lf=fingerprints(FILES),name=label,source=prior,policy=sha,
             signs=m.eps.tolist(),files={},complete=False,failures=[])
    v['files']['draws'] = keep(out,'draws',tape=tape)
    def fail(i,t,bad,states,series):
        # Stop at the first failing date; retain whole batch to reconstruct the prefix.
        v['failures'] = bad
        v['failure_date'],v['failure_block'] = t,i
        v['files']['failure'] = keep(out,'failure',states=states,series=series)
        write_json(out/'audit.json',v)
        raise ValueError(f'{label} failed at {i}/{t}')
    initial = np.arange(16)
    x0 = np.tile(m.base,(16,1))
    x0[:,:4] += m.eps*np.array(m.p.shock_scales)
    o,bad = decision(m,f,checker,x0,initial)
    if bad:
        fail(-1,0,bad,x0,np.empty(0))
    a,err,z = o
    x1 = m.successors(x0,z).transpose(1,0,2).reshape(-1,m.ns)
    o,bad = decision(m,f,checker,x1,np.repeat(initial,16))
    if bad:
        fail(-1,1,bad,x1,a)
    b,er,z = o
    start = m.successors(x1,z)
    v['files']['initial'] = keep(out,'initial',x0=x0,x1=x1,a=a,b=b,err0=err,err1=er)
    direct = checker.au.two_step(m,x0,f)
    v['direct'] = float(abs(direct).max())
    require(v['direct']<=PLAN['limit'],'Two-step shadow')
    v['profiles'] = []
    print(label,'initial',v['direct'],flush=True)
    for i,draws in enumerate(tape):
        y = start
        states,series,errors = [],[],[]
        for h in range(2,PLAN['h']+1):
            draws_h = np.repeat(draws[:,h-1],16)
            x = y[np.arange(256),draws_h]
            states.append(x)
            o,bad = decision(m,f,checker,x,draws_h)
            if bad:
                fail(i,h,bad,np.asarray(states),np.asarray(series))
            row,err,z = o
            series.append(row)
            errors.append(err)
            if h<PLAN['h']:
                y = m.successors(x,z)
        name = 'block'+str(i)
        errors = np.asarray(errors)
        v['files'][name] = keep(out,name,states=np.asarray(states),data=np.asarray(series),errors=errors)
        v['profiles'].append([float(errors[:,:,0].max()),float(errors[:,:,1].max()),
                              float(errors[:,:,2].min())])
        print(label,name,v['profiles'][-1],flush=True)
    require(sha==digest(path),'Policy changed during simulation')
    v['complete'] = True
    write_json(out/'audit.json',v)
    return v


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    for k in ('root','out'):
        cli.add_argument('--'+k,type=Path,required=True)
    cli.add_argument('--label',choices=CASES,required=True)
    args = cli.parse_args()
    run(args.root,args.label,args.out)
