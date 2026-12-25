"""Same t=1 opportunity, two information sets. No news in the t=0 expectation of a surprise."""
import argparse
from pathlib import Path

import numpy as np

from . import sc_entry_read as er
from .record import (ROOT,check_hashes,digest,fingerprints,private_directory,read,require,write_json)

se,rep = er.se,er.replay
DOC = ROOT/'references/lc_evidence_sc_notice_20261225.json'
PLAN = read(DOC)
FILES = [*er.FILES,er.OUT,DOC,Path(__file__).resolve()]


def news(tag):
    path = se.PLAN['calendars'][PLAN['cases'][tag]]
    require(path[0]==[0,None],'No physical event before date 1')
    return path[1:]


def origin(m,sign,source,archive):
    solver = source/str(sign)
    rec = read(solver/'solve.json')
    ref = er.validate(read(er.OUT))
    p = archive/str(sign)
    d = p/'audit.json'
    require(digest(d)==ref['hashes'][se.PLAN['controls'].index(sign)] and
            read(d)['meta']['solution']==digest(solver/'solve.json'),'Validated baseline')
    check_hashes(rec['meta'],se.FILES)
    require(all(c['failed']==0 for c in ref['audit']['base']),'Baseline not certified')
    def controls(tag):
        u = solver/(tag+'.npz')
        require(digest(u.with_suffix('.json'))==rec['records'][tag]
                and read(u.with_suffix('.json'))['sha']==digest(u),'Archived decision')
        with np.load(u,allow_pickle=False) as z:
            return z['now'],z['next_month']
    h,baseline = controls('base')
    x = np.vstack([se.state(m,i) for i in (sign,sign+1)])
    z = se.operation(m,se.PLAN['calendars']['base'],0,x,np.repeat(h,2,axis=0))
    y = m.successors(x,z).reshape(-1,27)
    data = p/'base.npz'
    require(digest(data)==read(d)['cases']['base']['sha'],'Baseline states')
    with np.load(data,allow_pickle=False) as b:
        np.testing.assert_array_equal(y,b['t1_state'])
    mask = np.arange(m.ns)!=3
    ids = np.tile(np.arange(16)//2,2)
    np.testing.assert_array_equal(y[:,mask],y[:16:2][ids][:,mask])
    return y,ids,baseline,controls,digest(d)


def solve(base,old,root,bank,source,archive,out,sign,resume):
    dest = out/str(sign)
    if not resume or not dest.exists():
        private_directory(dest)
    require(not (dest/'solve.json').exists(),'Complete')
    m,f,info = se.rule(base,old,root,bank)
    e = se.engine()
    states,_,baseline,warm,sha = origin(m,sign,source,archive)
    x = states[:16:2]
    jets = f.adjusted.__globals__['jets']
    poly = se.sp.rp.fp.a.prior.pa.qp.frozen_class(jets)(m,False)
    cheap,guess = [se.ot.rule(m,se.ot.c.tangent_policy(m,poly,degree=k)) for k in (3,2)]
    tail = se.ot.rule(m,f)
    meta = dict(plan=PLAN,sha256_lf=fingerprints(FILES),sign=sign,source=sha,**info)
    log = {}
    for tag,announced in PLAN['cases'].items():
        path = dest/(tag+'.npz')
        if not (resume and path.with_suffix('.json').exists()):
            u = warm(announced)[1]
            case = news(tag)
            v,prep = e.improve(m,cheap,guess,x,case,[u],PLAN['iterations'][0])
            v,trace = e.improve(m,tail,guess,x,case,v,PLAN['iterations'][1],1.e-10,1.e-8)
            with path.open('xb') as h:
                np.savez(h,decision=v[0],origin=x)
            write_json(path.with_suffix('.json'),dict(meta=meta,tag=tag,sha=digest(path),
                       prep=prep,trace=trace,max_delta=float(abs(v[0]-baseline).max())))
        r = read(path.with_suffix('.json'))
        require(r['meta']==meta and r['tag']==tag and r['sha']==digest(path),'Archive')
        log[tag] = digest(path.with_suffix('.json'))
        print(sign,tag,max(r['trace'][-1]['raw']),r['max_delta'],flush=True)
    write_json(dest/'solve.json',dict(meta=meta,records=log))


def replay(m,f,states,ids,tag,y):
    case = news(tag)
    first = se.operation(m,case,0,states,y[ids])
    children = m.successors(states,first)
    ii = (ids[:,None]*8+np.arange(16)[None,:]//2).ravel()
    usual = se.ot.old.repeat_controls(m,f,children,ii)
    s,b = rep.evaluate(m,states,first,children,usual,case[0],rep.NORMAL)
    st = children.reshape(-1,m.ns)
    end = m.successors(st,usual)
    kk = (ii[:,None]*8+np.arange(16)[None,:]//2).ravel()
    latter = se.ot.old.repeat_controls(m,f,end,kk)
    r,d = rep.evaluate(m,st,usual,end,latter,rep.NORMAL,rep.NORMAL)
    return [s,r],{f't{j}_{k}':v for j,block in [(1,b),(2,d)] for k,v in block.items()}


def audit(base,old,root,bank,source,archive,out,sign,resume):
    dest = out/str(sign)
    require(not (dest/'audit.json').exists(),'Complete')
    m,f,info = se.rule(base,old,root,bank)
    states,ids,_,_,sha = origin(m,sign,source,archive)
    sol = read(dest/'solve.json')
    meta = dict(plan=PLAN,sha256_lf=fingerprints(FILES),sign=sign,source=sha,**info)
    require(sol['meta']==meta,'Decision')
    reports = {}
    for tag in PLAN['cases']:
        file = dest/(tag+'.npz')
        key = digest(file.with_suffix('.json'))
        require(key==sol['records'][tag] and digest(file)==read(file.with_suffix('.json'))['sha'],
                'Checkpoint')
        target = dest/(tag+'_check.npz')
        if not (resume and target.with_suffix('.json').exists()):
            with np.load(file,allow_pickle=False) as z:
                np.testing.assert_array_equal(states[:16:2],z['origin'])
                result,data = replay(m,f,states,ids,tag,z['decision'])
            with target.open('xb') as h:
                np.savez_compressed(h,**data)
            write_json(target.with_suffix('.json'),dict(tag=tag,input=key,meta=meta,
                       sha=digest(target),result=result))
        chk = read(target.with_suffix('.json'))
        require(chk['tag']==tag and chk['input']==key and chk['meta']==meta
                and chk['sha']==digest(target),'Audit')
        reports[tag] = digest(target.with_suffix('.json'))
        print(sign,tag,[s['failed'] for s in chk['result']],flush=True)
    write_json(dest/'audit.json',dict(meta=meta,records=reports))


if __name__=='__main__':
    p = argparse.ArgumentParser()
    for k in ('base','old','root','bank','source','archive','out'):
        p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--sign',type=int,required=True,choices=se.PLAN['controls'])
    p.add_argument('--resume',action='store_true')
    p.add_argument('--audit',action='store_true')
    cfg = vars(p.parse_args())
    (audit if cfg.pop('audit') else solve)(**cfg)
