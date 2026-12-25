"""A single alternative synthetic projection to diagnose late bond Euler errors."""
import argparse
from pathlib import Path
from types import FunctionType, SimpleNamespace

import numpy as np

from . import sc_rule as rule
from .record import ROOT,check_hashes,digest,fingerprints,private_directory,read,require,write_json

DOC = ROOT/'references/lc_evidence_sc_tail_20261225.json'
PLAN = read(DOC)
FILES = [*rule.FILES,DOC,Path(__file__).resolve()]
DESIGNS = {k:PLAN[k] for k in ('first','long','independent')}
LABELS = dict.fromkeys(PLAN['labels'],0.)
rp = rule.rp


def spread(states,base):
    w = states.reshape(96,64,27)
    extra = []
    for j in PLAN['times']:
        for sign in (1.,-1.):
            y = w[j].copy()
            y[:,11:14] = base[11:14]+sign*np.sqrt(PLAN['months']/(j+1))*(y[:,11:14]-base[11:14])
            extra.append(y)
    return np.vstack(extra)


def location(out,s,l):
    require(s==4 and l in LABELS,'Cases')
    return out/'rules'/l


def fit(supply,out,l):
    d = location(out,4,l)
    private_directory(d)
    src = location(supply,4,l)
    rec = read(src/'metadata.json')
    check_hashes(rec,rule.FILES)
    e,m,f,sha = rule.series(supply,l)
    require(rec['policy']==sha and rec['sample']==digest(src/'training.npz')
            and rec['correction']==digest(src/'rule.npz'),'Original')
    with np.load(src/'training.npz',allow_pickle=False) as z,np.load(src/'rule.npz',allow_pickle=False) as old:
        np.testing.assert_array_equal(z['tape'],rule.fp.tapes())
        x = spread(z['states'],m.base)
        P = old['proj']
        parts = [[z[k] for k in ('now','after','errors')]]
    for i in range(0,512,32):
        parts.append(rule.fp.draw(m,f,x[i:i+32],e.KEEP)[1:])
        print(l,i+32,flush=True)
    u,v,r = [np.vstack(a) for a in zip(*parts,strict=True)]
    require(u.shape==(6656,23) and v.shape==(6656,8,23) and r.shape==(6656,26),'Rows')
    obj = e.Jets()
    np.testing.assert_array_equal(obj.policy.real[0],m.real[0])
    A = rule.gp.basis(u@P)
    B = sum(rule.gp.basis(v[:,i]@P)/8. for i in range(8))
    beta,stats = rule.gp.correction(A,B,r[:,rule.fp.KEEP],obj.b,obj.d)
    require(beta.shape==(442,24) and np.isfinite(beta).all(),'Coefficients')
    sample = d/'training.npz'
    file = d/'rule.npz'
    with sample.open('xb') as h:
        np.savez_compressed(h,added=x,now=u,after=v,errors=r)
    with file.open('xb') as h:
        np.savez_compressed(h,proj=P,beta=beta)
    write_json(d/'metadata.json',dict(sha256_lf=fingerprints(FILES),plan=PLAN,policy=sha,
               previous=rec['correction'],prior=rec['sample'],correction=digest(file),s=4,label=l,
               sample=digest(sample),ratio=rp.ft.tables(f),metrics=stats))
    print(l,stats,flush=True)


def frozen(supply,out,l):
    env = dict(rp.load.__globals__,series=lambda b,o,r,s,k:rule.series(supply,k),
               location=location,PLAN=PLAN,FILES=FILES)
    return FunctionType(rp.load.__code__,env)(None,None,out,4,l)


def driver(supply=None):
    e = rule.driver()
    e.ja = SimpleNamespace(LABELS=LABELS)
    e.jp = SimpleNamespace(PLAN=e.jp.PLAN,load=lambda b,o,r,s,l:frozen(supply,r,l))
    e.PLAN = dict(e.PLAN,designs=DESIGNS,labels=list(LABELS),alternatives=LABELS,training=PLAN,
                  scope=PLAN['checks'],starts={})
    e.FILES,e.DESIGNS = FILES,DESIGNS
    e.location = lambda root,s,l,d:root/'histories'/l/d
    for d in ('first','long'):
        np.testing.assert_array_equal(e.tape(d),rule.sp.jc.paths.tape(d))
    return e


def unpack(out,l,d):
    jc = rule.sp.jc
    paths = SimpleNamespace(PLAN=jc.paths.PLAN,ja=SimpleNamespace(LABELS=LABELS))
    env = dict(jc.unpack.__globals__,paths=paths,ratio=SimpleNamespace(driver=driver))
    return FunctionType(jc.unpack.__code__,env)(out,4,l,d,'tail')


def common(supply,out,l,resume):
    m,f,info = frozen(supply,out,l)
    root = out/'common'/l
    for d in ('first','long'):
        folder = root/d
        if not resume or not folder.exists():
            private_directory(folder)
        h,z,_ = rule.unpack(supply,l,d)
        require(h['correction']==info['previous'],'Same prior')
        for t in range(0,z['state'].shape[1],12):
            dst = folder/f't{t}.npz'
            key = dict(archive=h['archive'],correction=info['correction'],start=t)
            if resume and dst.with_suffix('.json').exists():
                require(read(dst.with_suffix('.json'))==dict(**key,file=digest(dst)),'Resume')
                continue
            rows = []
            for j in range(t,t+12):
                rows.append(rule.evaluate(m,f,z['state'][:,j])[2])
            labels = list(rows[0][0]['raw'])
            require(all(list(u['raw'])==labels for r in rows for u in r),'Rows')
            raw = np.array([[list(u['raw'].values()) for u in r] for r in rows])
            with dst.open('xb') as file:
                np.savez_compressed(file,raw=raw,labels=labels,
                      **{k:np.array([[u[k] for u in r] for r in rows]) for k in ('peak','floor','settlement')})
            write_json(dst.with_suffix('.json'),dict(**key,file=digest(dst)))
            print(l,d,t+12,float(abs(raw).max()),flush=True)


if __name__=='__main__':
    p = argparse.ArgumentParser()
    for k in ('supply','out'):
        p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--case',choices=LABELS,required=True)
    p.add_argument('--step',choices=['fit','common',*DESIGNS],required=True)
    p.add_argument('--resume',action='store_true')
    a = p.parse_args()
    if a.step=='fit':
        fit(a.supply,a.out,a.case)
    elif a.step=='common':
        common(a.supply,a.out,a.case,a.resume)
    else:
        driver(a.supply).run(None,None,a.out,4,a.case,a.step,a.resume)
