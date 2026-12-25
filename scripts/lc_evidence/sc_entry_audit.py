"""Replay every mark without solving any equations or altering a control."""
import argparse
from pathlib import Path

import numpy as np

from . import sc_entry_ledger as ledger
from .record import (digest,fingerprints,private_directory,read,require,write_json)

se,a = ledger.se,ledger.a
FILES = [*ledger.FILES,Path(__file__).resolve()]
NORMAL = (0.,None)
FIELDS = ('spot forward q inv planned q_sc toll_sc q_mica q_salt a_sc physical earmarked client '
          'ds j c capacity raw_cost').split()


def approved(peak,margin,cash):
    return (peak<=1.e-8)&(margin>0.)&(cash<=1.e-12)


def evaluate(m,x,z,y,w,now,later):
    cur = ledger.detail(m,x,z,now)
    aft = ledger.detail(m,y.reshape(-1,27),w,later)
    reports = list(a.branches(m,x,z,y,w,cur,aft))
    names = list(reports[0]['raw'])
    require(len(reports)==len(x) and all(list(r['raw'])==names for r in reports),'All nodes')
    raw = np.array([list(r['raw'].values()) for r in reports])
    peak = abs(raw).max(1)
    np.testing.assert_array_equal(peak,[r['peak'] for r in reports])
    pos = np.unravel_index(abs(raw).argmax(),raw.shape)
    stats = {k:np.array([r[k] for r in reports])
             for k in ('premium','forecast','basis','floor','settlement')}
    flags = ~approved(peak,stats['floor'],stats['settlement'])
    vals = {k:z[k] for k in FIELDS}
    vals.update({k:z[v][:,0] for k,v in [('arrivals','raw_buy'),('use','raw_use'),
                                         ('before','raw_start'),('reserve','raw_end')]})
    vals.update(own_sc=z['q_sc']-z['toll_sc'],
                dual=np.maximum(0.,z['raw_rho'][:,0]-m.kR*(vals['arrivals']-1.)),
                **stats)
    require(all(np.isfinite(v).all() for v in [raw,*vals.values()]),'Finite outputs and residuals')
    np.testing.assert_allclose(vals['forecast'],vals['premium']+vals['forward'],rtol=0.,atol=1.e-13)
    summary = dict(n=len(x),failed=int(flags.sum()),peak=float(peak.max()),binding=names[pos[1]],
                   cash=float(stats['settlement'].max()),floor=float(stats['floor'].min()),
                   hits=int((vals['dual']>1.e-12).sum()),
                   mean={k:float(v.mean()) for k,v in vals.items() if k not in ('floor','settlement')})
    return summary,dict(state=x,raw=raw,flags=flags,names=np.array(names),**vals)


def replay(m,f,sign,case,now,late):
    # Keep all collateral states. Only reuse decision calls on states proven
    # identical on every non-collateral coordinate. Every budget is rebuilt.
    x = np.vstack([se.state(m,i) for i in (sign,sign+1)])
    data,summary = {},[]
    events = case+[NORMAL,NORMAL]
    z = se.operation(m,case,0,x,np.repeat(now,2,axis=0))
    idx = np.zeros(2,dtype=int)
    for t in range(3):
        y = m.successors(x,z)
        ids = (idx[:,None]*8+np.arange(16)[None,:]//2).ravel()
        if t==0:
            w = se.operation(m,case,1,y.reshape(-1,27),late[ids])
        else:
            w = se.ot.old.repeat_controls(m,f,y,ids)
        r,d = evaluate(m,x,z,y,w,events[t],events[t+1])
        summary.append(r)
        data.update({'t'+str(t)+'_'+k:v for k,v in d.items()})
        x,z,idx = y.reshape(-1,27),w,ids
    return summary,data


def run(base,old,root,bank,source,out,sign,resume):
    dest = out/str(sign)
    if not resume or not dest.exists():
        private_directory(dest)
    require(not (dest/'audit.json').exists(),'Already audited')
    m,f,info = se.rule(base,old,root,bank)
    folder = source/str(sign)
    sol = read(folder/'solve.json')
    ref = dict(plan=se.PLAN,sha256_lf=fingerprints(se.FILES),sign=sign,**info)
    require(sol['meta']==ref and list(sol['records'])==list(se.PLAN['calendars']),'Original solve')
    meta = dict(sha256_lf=fingerprints(FILES),solution=digest(folder/'solve.json'),input=ref)
    reports = {}
    for name,case in se.PLAN['calendars'].items():
        file = folder/(name+'.npz')
        record = file.with_suffix('.json')
        r = read(record)
        require(digest(record)==sol['records'][name] and r['sha']==digest(file)
                and r['tag']==name and r['meta']==ref,'Frozen controls')
        path = dest/(name+'.npz')
        if not (resume and path.with_suffix('.json').exists()):
            with np.load(file,allow_pickle=False) as u:
                result,data = replay(m,f,sign,case,u['now'],u['next_month'])
            with path.open('xb') as h:
                np.savez_compressed(h,**data)
            write_json(path.with_suffix('.json'),dict(meta=meta,case=name,sha=digest(path),result=result))
        z = read(path.with_suffix('.json'))
        require(z['meta']==meta and z['case']==name and digest(path)==z['sha'],'Replay')
        reports[name] = dict(sha=z['sha'],result=z['result'])
        print(sign,name,[(t['n'],t['failed'],t['peak']) for t in z['result']],flush=True)
    write_json(dest/'audit.json',dict(meta=meta,cases=reports))


if __name__=='__main__':
    p = argparse.ArgumentParser()
    for k in ('base','old','root','bank','source','out'):
        p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--sign',type=int,required=True,choices=se.PLAN['controls'])
    p.add_argument('--resume',action='store_true')
    run(**vars(p.parse_args()))
