"""Numerical challenger for the separate reference. One enriched synthetic projection."""
import argparse
from itertools import combinations_with_replacement
from pathlib import Path
from types import FunctionType, SimpleNamespace

import numpy as np

from . import sc_paired as pair, sc_fresh as fresh
from .record import ROOT,check_hashes,digest,fingerprints,private_directory,read,require,write_json

sp = fresh.sp
rp = sp.rp
DOC = ROOT/'references/lc_evidence_sc_rich_20261225.json'
FILES = list(dict.fromkeys([*pair.FILES,*fresh.FILES,DOC,Path(__file__).resolve()]))
PLAN = read(DOC)
LABEL = PLAN['label']
TAPES = PLAN['tapes']
POWERS = [np.array(list(combinations_with_replacement(PLAN['directions'],i))) for i in PLAN['powers']]


def basis(z):
    blocks = [rp.gp.basis(z)]
    for indices in POWERS:
        x = z[:,indices[:,0]]
        for j in range(1,indices.shape[1]):
            x *= z[:,indices[:,j]]
        blocks.append(x)
    require([a.shape[1] for a in blocks]==PLAN['columns'],'Basis')
    return np.hstack(blocks)


def sources(night):
    src = rp.location(night/'交互A',4,LABEL)
    first = night/'扩区拟合A'/LABEL
    last = night/'资产存量A'/LABEL
    a,b,c = [read(p/f) for p,f in ((src,'metadata.json'),(first,'fit.json'),(last,'fit.json'))]
    paths = [src/'training.npz',first/'candidate.npz',last/'rule.npz']
    approved = next(x for x in sp.ws.validate(read(sp.ws.OUT))['cases'] if x['label']==LABEL)
    for info,files in zip((a,b,c),(rp.FILES,sp.ws.aug.FILES,sp.ws.FILES),strict=True):
        check_hashes(info,files)
    hashes = list(map(digest,paths))
    require(hashes==[a['sample'],b['candidate'],c['file']]==[b['sample'],c['prior'],approved['file']]
            and a['policy']==b['policy']==c['policy']==approved['policy'] and approved['prior']==hashes[1],
            'Training ancestry')
    return paths,hashes,approved


def fit(base,old,night,d):
    private_directory(d)
    paths,hashes,approved = sources(night)
    e,m,f,sha = rp.series(base,old,night/'交互A',4,LABEL)
    require(sha==approved['policy'] and PLAN['times']==pair.t.PLAN['times'],'Original series')
    with np.load(paths[0],allow_pickle=False) as a,np.load(paths[1],allow_pickle=False) as b,             np.load(paths[2],allow_pickle=False) as c:
        np.testing.assert_array_equal(a['tape'],rp.fp.tapes())
        P = c['proj']
        np.testing.assert_array_equal(P,b['proj'])
        rows = [[z[k][i:] for k in ('now','after','errors')] for z,i in ((a,512),(b,0),(c,0))]
        states = pair.t.spread(a['states'],m.base)
    require([len(v[0]) for v in rows]+[len(states)]==PLAN['rows'],'Support')
    for i in range(0,len(states),32):
        rows.append(rp.fp.draw(m,f,states[i:i+32],e.KEEP)[1:])
        print(i+32,flush=True)
    u,v,r = [np.vstack(x) for x in zip(*rows,strict=True)]
    require(u.shape==(6656,23) and v.shape==(6656,8,23) and r.shape==(6656,26),'Rows')
    with rp.jp.ja.sr.design(4):
        obj = e.Jets()
    np.testing.assert_array_equal(obj.policy.real[0],m.real[0])
    A = basis(u@P)
    B = sum(basis(v[:,i]@P)/8. for i in range(8))
    beta,stats = rp.gp.correction(A,B,r[:,rp.fp.KEEP],obj.b,obj.d)
    require(np.isfinite(beta).all() and beta.shape==(646,24),'Correction')
    file = d/'rule.npz'
    sample = d/'training.npz'
    with file.open('xb') as h:
        np.savez_compressed(h,proj=P,beta=beta)
    with sample.open('xb') as h:
        np.savez_compressed(h,added=states,now=u,after=v,errors=r)
    rec = dict(s=4,label=LABEL,sha256_lf=fingerprints(FILES),plan=PLAN,prior=hashes,policy=sha,
               ratio=rp.ft.tables(f),sample=digest(sample),correction=digest(file),metrics=stats)
    write_json(d/'metadata.json',rec)
    print(stats,flush=True)


def frozen(base,old,night,out,cache=True):
    f = rp.load
    env = dict(f.__globals__,series=lambda b,o,r,s,l:rp.series(b,o,night/'交互A',s,l),
               location=lambda r,s,l:r,PLAN=PLAN,FILES=FILES,gp=SimpleNamespace(basis=basis))
    m,policy,c = FunctionType(f.__code__,env)(base,old,out,4,LABEL)
    require(c['prior']==sources(night)[1],'Ancestry')
    return m,pair.memoize(policy) if cache else policy,c


def driver(night=None):
    e = sp.driver()
    e.DESIGNS = TAPES
    e.FILES = FILES
    e.jp = SimpleNamespace(PLAN=e.jp.PLAN,load=lambda b,o,r,s,l:frozen(b,o,night,r))
    e.location = lambda r,s,l,d:r/'runs'/d
    e.PLAN = dict(sp.PLAN,designs=TAPES,labels=[LABEL],factors=[4],alternatives={LABEL:0.},starts={},
                  solver=PLAN,scope=PLAN['test'],training=PLAN)
    np.testing.assert_array_equal(e.tape('replay'),fresh.driver(LABEL).tape('extended'))
    require(not np.array_equal(e.tape('replay')[:16],e.tape('holdout')),'Independent')
    return e


def unpack(out,design):
    x = sp.jc.unpack
    return FunctionType(x.__code__,dict(x.__globals__,ratio=SimpleNamespace(driver=driver)))(
        out,4,LABEL,design,'enriched')


if __name__=='__main__':
    p = argparse.ArgumentParser()
    for k in ('base','old','night','out'):
        p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--step',choices=['fit',*TAPES],required=True)
    p.add_argument('--resume',action='store_true')
    a = p.parse_args()
    if a.step=='fit':
        fit(a.base,a.old,a.night,a.out)
    else:
        driver(a.night).run(a.base,a.old,a.out,4,LABEL,a.step,a.resume)
