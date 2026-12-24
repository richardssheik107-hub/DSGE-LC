"""One synthetic augmentation of the R6 projection design, followed by frozen replays."""
import argparse
from pathlib import Path

import numpy as np

from . import stock_transfer as st
from .record import (ROOT,VERIFY,check_hashes,digest,fingerprints,private_directory,read,
                     require,write_json)

DOC = ROOT/'references/lc_evidence_augmented_stock_20261225.json'
OUT = VERIFY/'lc_evidence_augmented_stock_20261225.json'
FILES = [*st.FILES,st.OUT,DOC,Path(__file__).resolve()]
PLAN = read(DOC)
fr,rp,ii = st.fr,st.fr.rp,st.ir.ii


def moves(m,x):
    return np.stack([ii.move(x,float(m.c0.q),float(m.c0.spot),*a) for a in PLAN['arms']])


def train(base,old,root,out,label):
    dest = out/label
    private_directory(dest)
    args = base,old,root,4,label
    e,m,f,sha = rp.series(*args)
    loc = rp.location(root,4,label)
    rec = read(loc/'metadata.json')
    check_hashes(rec,rp.FILES)
    require(rec['policy']==sha and rec['ratio']==rp.ft.tables(f) and rec['plan']==rp.PLAN
            and rec['sample']==digest(loc/'training.npz') and rec['correction']==digest(loc/'rule.npz')
            and rec['s']==4 and rec['label']==label,'Original design')
    with np.load(loc/'training.npz',allow_pickle=False) as z,np.load(loc/'rule.npz',allow_pickle=False) as d:
        np.testing.assert_array_equal(z['tape'],rp.fp.tapes())
        P = d['proj']
        x = moves(m,z['states'].reshape(96,64,27)[PLAN['month']])[1:].reshape(-1,27)
        b = rp.jp.PLAN['excluded']*64
        parts = [[z[k][b:] for k in ['now','after','errors']]]
    for j in range(0,len(x),32):
        parts.append(rp.fp.draw(m,f,x[j:j+32],e.KEEP)[1:])
        print(label,'training',j+32,flush=True)
    u,v,r = [np.concatenate(k) for k in zip(*parts,strict=True)]
    require(u.shape==(5888,23) and v.shape==(5888,8,23),'Expanded design')
    with rp.jp.ja.sr.design(4):
        obj = e.Jets()
    np.testing.assert_array_equal(m.real[0],obj.policy.real[0])
    A = rp.gp.basis(u@P)
    B = sum(rp.gp.basis(v[:,i]@P)/8. for i in range(8))
    coef,stats = rp.gp.correction(A,B,r[:,rp.fp.KEEP],obj.b,obj.d)
    require(coef.shape==(442,24) and np.isfinite(coef).all() and rp.ft.tables(f)==rec['ratio'],'Fit')
    with (dest/'candidate.npz').open('xb') as stream:
        np.savez_compressed(stream,proj=P,beta=coef,added=x,now=u[-256:],after=v[-256:],errors=r[-256:])
    write_json(dest/'fit.json',dict(sha256_lf=fingerprints(FILES),label=label,policy=sha,
               sample=rec['sample'],ratio=rec['ratio'],old=rec['correction'],metrics=stats,
               candidate=digest(dest/'candidate.npz')))
    print(label,stats,flush=True)


def frozen(base,old,root,d,label):
    _,m,f,sha = rp.series(base,old,root,4,label)
    rec = read(d/'fit.json')
    check_hashes(rec,FILES)
    require(rec['candidate']==digest(d/'candidate.npz') and rec['policy']==sha and rec['label']==label
            and rp.ft.tables(f)==rec['ratio'] and np.array_equal(m.prob,np.full(16,1./16)),'Frozen')
    with np.load(d/'candidate.npz',allow_pickle=False) as z:
        P,beta = z['proj'],z['beta']
    P.setflags(write=False)
    beta.setflags(write=False)

    class Frozen(type(f)):
        def __init__(self):
            self.__dict__.update(vars(f))

        def evaluate(self,z,only_price=False):
            v = super().evaluate(z,only_price)
            a = rp.gp.basis(z[:,:-1]@P)
            if only_price:
                v += a@beta[:,4:5]
            else:
                v[:,:m.npositive] += a@beta
            return v
    return m,Frozen(),rec


def assess(m,f,x,d,name):
    blocks = []
    for i,a in enumerate(x):
        cols,z = fr.evaluate(m,f,a.reshape(-1,27))
        if blocks:
            require(cols==prior,'Raw conditions')
        prior = cols
        blocks.append(z)
        print(d.name,name,i,int(ii.flags(z).sum()),float(z['peak'].max()),flush=True)
    v = {k:np.stack([a[k] for a in blocks]) for k in blocks[0]}
    require(all(np.isfinite(a).all() for a in v.values()),'Finite')
    dest = d/(name+'.npz')
    with dest.open('xb') as stream:
        np.savez_compressed(stream,columns=cols,state=x,**v)
    return dict(file=digest(dest),count=v['peak'].shape[1],failed=ii.flags(v).sum(1).tolist(),
                peak=v['peak'].max(1).tolist(),cash=float(v['settlement'].max()),floor=float(v['floor'].min()))


def replay(base,old,root,source,out,label):
    d = out/label
    m,f,rec = frozen(base,old,root,d,label)
    c = next(c for c in st.validate(read(st.OUT))['cases'] if c['label']==label)
    file = source/label/'transfer.npz'
    require(digest(file)==c['file'] and rec['old']==c['correction'],'Same states')
    with np.load(file,allow_pickle=False) as z:
        transfer = z['state']
    report = dict(transfer=assess(m,f,transfer,d,'transfer'))
    tape = np.random.default_rng(PLAN['seed']).integers(0,16,size=(9,16))
    tape[0] = np.arange(16)
    x = np.tile(m.base,(16,1))
    x[:,:4] += m.eps[tape[0]]*m.p.shock_scales
    states = [x]
    for eps in tape[1:]:
        x = m.successors(x,f(x))[np.arange(16),eps]
        states.append(x)
    states = np.stack(states)
    report['history'] = assess(m,f,states[None],d,'history')
    report['fresh'] = assess(m,f,moves(m,states[PLAN['times']]),d,'fresh')
    require(digest(d/'candidate.npz')==rec['candidate'],'No refit')
    write_json(d/'audit.json',dict(**rec,**report))


def validate(v):
    check_hashes(v,FILES)
    original = st.validate(read(st.OUT))['cases']
    require(v['plan']==PLAN and PLAN['arms']==st.PLAN['arms'] and PLAN['limits']==ii.TOL,'Design')
    for c,r,l in zip(v['cases'],original,PLAN['labels'],strict=True):
        check_hashes(c,FILES)
        require(c['label']==r['label']==l and c['old']==r['correction'] and c['policy']==r['policy']
                and c['ratio']==r['ratio'] and c['metrics']['width']==442,'Shared anchor')
        for k,h,n in [('transfer',5,160),('history',1,144),('fresh',5,32)]:
            a = c[k]
            require(a['count']==n and len(a['failed'])==len(a['peak'])==h
                    and all(0<=j<=n for j in a['failed']),'Panel')
    return v


if __name__=='__main__':
    p = argparse.ArgumentParser()
    for k in ('base','old','root','source','out'):
        p.add_argument('--'+k,required=True,type=Path)
    p.add_argument('--label',choices=PLAN['labels'])
    p.add_argument('--train',action='store_true')
    p.add_argument('--publish',action='store_true')
    a = p.parse_args()
    if a.train:
        train(a.base,a.old,a.root,a.out,a.label)
    elif a.label:
        replay(a.base,a.old,a.root,a.source,a.out,a.label)
    else:
        v = validate(dict(plan=PLAN,sha256_lf=fingerprints(FILES),
                     cases=[read(a.out/l/'audit.json') for l in PLAN['labels']]))
        write_json(a.out/'audit.json',v)
        if a.publish:
            write_json(OUT,v)
