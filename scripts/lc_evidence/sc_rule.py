"""Single synthetic projection per SC design. No previous policy or market path in fit."""
import argparse
from pathlib import Path
from types import FunctionType, SimpleNamespace

import numpy as np

from . import sc_supply as ss, sc_paths as sp, joint_audit as audit
from .record import (digest, fingerprints, private_directory, read, require, write_json)

rp,ws = sp.rp,sp.ws
fp,gp = rp.fp,rp.gp
FILES = list(dict.fromkeys([*ss.FILES,*sp.FILES,Path(__file__).resolve()]))
PLAN = dict(cases=ss.CASES,control=ss.FIXED,series=rp.PLAN,augmented=ws.aug.PLAN,
            training_order='now,after,errors use vstack(states[512:],added), not raw states',
            scale=ws.PLAN,order=6,rows=[5632,256,256],columns=442)


def series(root,l):
    e = ss.engine(l)
    file = root/'series'/l/'order6.npz'
    m = e.load(file)
    rec = read(file.with_suffix('.json'))
    require([r['degree'] for r in rec['history']]==list(range(2,7)) and rec['order']==6
            and (m.line,m.ore)==tuple(ss.CASES[l]),'Six orders')
    ss.ja.sr.check(m,4)
    return e,m,rp.ft.make_rule(e,m),digest(file)


def train(root,l):
    out = root/'rules'/l
    private_directory(out)
    e,m,f,sha = series(root,l)
    table = rp.ft.tables(f)
    tape = fp.tapes()
    n,T = tape.shape
    require([n,T]==[64,96] and rp.jp.PLAN['excluded']==8,'Common design')
    x = np.tile(m.base,(n,1))
    x[:,:4] += m.eps[tape[:,0]]*m.p.shock_scales
    items = []
    for t in range(T):
        nxt,u,v,r = fp.draw(m,f,x,e.KEEP)
        items.append((x.copy(),u,v,r))
        if t<T-1:
            x = nxt[np.arange(n),tape[:,t+1]]
        if (t+1)%12==0:
            print(l,t+1,float(abs(r).max()),flush=True)
    states,u,v,r = [np.vstack(a) for a in zip(*items,strict=True)]
    P = gp.directions(u[512:],m.real[0])
    # Match the original directions and the two training extensions in 283 and 285.
    stock = states.reshape(T,n,27)[ws.aug.PLAN['month']]
    augmented = np.vstack([ws.aug.moves(m,t)[1:].reshape(-1,27)
                           for t in (stock,ws.spread(states[-64:],m.base))])
    extra = [fp.draw(m,f,augmented[j:j+32],e.KEEP)[1:] for j in range(0,len(augmented),32)]
    u,v,r = [np.vstack(a) for a in zip((u[512:],v[512:],r[512:]),*extra,strict=True)]
    file = out/'training.npz'
    with file.open('xb') as h:
        np.savez_compressed(h,states=states,tape=tape,added=augmented,now=u,after=v,errors=r)
    obj = e.Jets()
    np.testing.assert_array_equal(m.real[0],obj.policy.real[0])
    A = gp.basis(u@P)
    B = sum(gp.basis(v[:,i]@P)/8. for i in range(8))
    beta,stats = gp.correction(A,B,r[:,fp.KEEP],obj.b,obj.d)
    require(rp.ft.tables(f)==table and v.shape==(6144,8,23) and A.shape==(6144,442)
            and beta.shape==(442,24) and np.isfinite(beta).all(),'Training')
    dst = out/'rule.npz'
    with dst.open('xb') as h:
        np.savez_compressed(h,proj=P,beta=beta)
    write_json(out/'metadata.json',dict(plan=PLAN,sha256_lf=fingerprints(FILES),s=4,label=l,
               policy=sha,ratio=table,conversion=f.meta,correction=digest(dst),
               sample=digest(file),metrics=stats))
    print(l,stats,flush=True)


def frozen(root,l):
    scope = dict(rp.load.__globals__,series=lambda b,o,r,s,k:series(r,k),
                 location=lambda r,s,k:r/'rules'/k,PLAN=PLAN,FILES=FILES)
    return FunctionType(rp.load.__code__,scope)(None,None,root,4,l)


def detail(m,x,z):
    # Reprice the direct procurement ledger from quantities alone, after
    # rebuilding all costs at the new rate slopes. No log controls here.
    v = audit.detail(m,x,z)
    err = v['errors']
    gap = z['raw_buy'][:,0]-1.
    charge = .5*m.kR*(m.ore-1.)*v['unit'][0]*gap**2
    err['arrival_foc_sc'] = z['raw_rho'][:,0]-m.ore*m.kR*gap
    for k in ('raw_cost','cq','line_expense','dispatch_cost'):
        err['ledger_'+k] -= charge
    err['bond_ledger'] += charge
    err['E33.budget_I'] += charge
    err['E38.final_resources_redundant_audit'] -= charge
    v['error'] = np.maximum.reduce([abs(t) for k,t in err.items() if not k.startswith(('E33','E38'))])
    v['peak'] = np.maximum.reduce([abs(t) for t in err.values()])
    require(np.isfinite(v['peak']).all(),'SC allocation')
    return v


check = FunctionType(audit.check.__code__,dict(audit.check.__globals__,detail=detail))
evaluate = FunctionType(audit.evaluate.__code__,dict(audit.evaluate.__globals__,check=check))


def location(root,s,label,design):
    require(s==4 and label in ss.CASES and design in sp.PLAN['designs'],'Design')
    return root/'histories'/label/design


def driver():
    e = sp.driver()
    e.audit = SimpleNamespace(evaluate=evaluate)
    e.ja = SimpleNamespace(LABELS={k:0. for k in ss.CASES})
    e.jp = SimpleNamespace(PLAN=e.jp.PLAN,load=lambda b,o,r,s,l:frozen(r,l))
    e.PLAN = dict(sp.PLAN,labels=list(ss.CASES),solver=PLAN,factors=[4],
                  alternatives={k:0. for k in ss.CASES},training=PLAN,
                  scope='Each scenario reuses the 48 paths in section 256. No failed node excluded.')
    e.FILES,e.location = FILES,location
    return e


def unpack(root,l,d):
    original = sp.jc.paths
    labels = SimpleNamespace(LABELS={k:0. for k in ss.CASES})
    paths = SimpleNamespace(PLAN=original.PLAN,ja=labels)
    reader = FunctionType(sp.jc.unpack.__code__,dict(sp.jc.unpack.__globals__,paths=paths,
                          ratio=SimpleNamespace(driver=driver)))
    return reader(root,4,l,d,'supply')


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--case',choices=ss.CASES,required=True)
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--step',choices=['train','first','long'],required=True)
    p.add_argument('--resume',action='store_true')
    a = p.parse_args()
    if a.step=='train':
        train(a.root,a.case)
    else:
        driver().run(None,None,a.root,4,a.case,a.step,a.resume)
