"""#812. Attribute the loss from dependence without changing any equilibrium."""
import argparse
from itertools import permutations
import hashlib
from pathlib import Path

import numpy as np
from scipy.spatial.distance import cdist

from . import dispatch_dependence as old, dispatch_clock_path as clock
from .record import ROOT, require, read, fingerprints


REG = ROOT/'references/lc_evidence_dispatch_dependence_shocks_20261229.json'
PUBLIC = ROOT/'docs/validation'/REG.name
FILES = list(dict.fromkeys([*old.FILES,old.PUBLIC,*clock.FILES,REG,Path(__file__).resolve()]))
law, seq, EPS = old.law, old.seq, old.EPS
BITS = (4,2,1)
AXES = ('z_omega','z_m','z_pj')
PATTERN = np.arange(8)
WEIGHTS = ((PATTERN[:,None]&PATTERN)==0).astype(float)
WEIGHTS /= WEIGHTS.sum(1,keepdims=True)


def allclose(a,b):
    require(np.shape(a)==np.shape(b) and np.max(abs(a-b))<=EPS,'Exact energy attribution')


def identify(base,root,edition):
    """Authenticate the signs from the two transitions, not from price responses."""
    solve = seq.market.solve
    stream = solve.s.inputs.generate(base,root,solve.s.RULE,edition,0,1)
    signs = ((PATTERN[:,None]&BITS)>0).astype(int)*2-1
    for i,d in enumerate(old.DAYS):
        for k in range(8):
            day,idx,j,t,(x,v),_ = next(stream)
            require((day,idx)==(d,k),'Calendar openings')
            if i not in seq.pairs():
                continue
            with solve.s.model.model.installed(t,'both'):
                m = t.m
                require(tuple(m.p.shock_names)==(*AXES,'z_kappa') and np.all(m.eps[1::2,:3]==signs),
                        'Target axes and original addresses')
                s,r = np.asarray(m.p.shock_scales),np.asarray(m.p.shock_persistence)
                require(min(s)>0,'Positive primitive magnitudes')
                for z in (j-1,j):
                    clock._transition(t,x[z],t.allocation(x[z],v[z]),x[z+1],s,r)
    require(next(stream,None) is None,'Exactly 22 times eight openings')


def components(x,y):
    """For each possible mismatch pattern, mix complete draws across parents."""
    n,d = x.shape[0],x.shape[-1]
    require(x.shape==(n,8,8,2,d) and n>0 and d in (1,2,4) and y.shape==(2,d)
            and np.isfinite(x).all() and np.isfinite(y).all()
            and (x[:,:,:,0]==x[:,:,:1,0]).all(),'Two unchanged date laws')
    # A fixed XOR permutation preserves the uniform first sign conditional on parent.
    draws = np.empty((8,n,8,8,2,d))
    for mask in PATTERN:
        draws[mask,:,:,:,0] = np.take(x[:,:,:,0],PATTERN^mask,axis=1)
        draws[mask,:,:,:,1] = x[:,:,:,1]
    return draws.reshape(8,n*64,2*d)


def by_pattern(x,y):
    z = components(x,y)
    n = z.shape[1]
    dist = np.linalg.norm(z-y.ravel(),axis=2).mean(1)
    half = np.empty((8,8))
    for i in range(8):
        for j in range(i+1):
            s = sum(cdist(z[i,a:a+400],z[j]).sum() for a in range(0,n,400))
            half[i,j]=half[j,i]=s/(2*n*n)
    return np.column_stack((WEIGHTS@dist, np.einsum('ij,jk,ik->i',WEIGHTS,half,WEIGHTS)))


def direct(x,y):
    """Sign masks, no permutation or precomputed distances."""
    letters = np.array([[i,j,k] for i in (-1,1) for j in (-1,1) for k in (-1,1)])
    terms = []
    for r in range(8):
        keep = letters[r]>0
        if r in (0,7):
            terms.append(old.check.verify_energy(x,y,r==0))
            continue
        a,b = np.nonzero(np.all(letters[:,None,keep]==letters[None,:,keep],axis=-1))
        part = np.stack((np.take(x[:,:,:,0],a,axis=1),np.take(x[:,:,:,1],b,axis=1)),
                        axis=-2).reshape(-1,2,len(y[0]))
        terms.append(law.energy(part,y))
    return np.array(terms)


def split(values):
    require(values.shape==(8,2) and np.isfinite(values).all(),'Distance and half dispersion')
    total = np.zeros((3,2))
    for order in permutations(range(3)):
        group = 0
        for i in order:
            after = group | BITS[i]
            total[i] += (values[after]-values[group])/6
            group = after
    alternate = []
    for b in BITS:
        alternate.append(sum((values[r|b]-values[r])/(6 if r.bit_count()==1 else 3)
                             for r in range(8) if not r&b))
    allclose(total,np.array(alternate))
    allclose(total.sum(0),values[7]-values[0])
    return total


def one(x,y,past,method):
    result = {}
    for name,col in law.BLOCKS.items():
        vals = method(x[...,list(col)],y[:,list(col)])
        a = past[name]
        ends = np.array([[a[k][f] for f in ('distance','half')] for k in ('product','tree')])
        allclose(vals[[0,7]],ends)
        effect = split(vals)
        result[name] = dict(values=vals.tolist(),parts=effect.tolist())
    return result


def aggregate(rows):
    out = {}
    for name in law.BLOCKS:
        x = np.array([a[name]['parts'] for a in rows])
        info = {}
        for j,axis in enumerate(AXES):
            a,b = x[:,j].T
            base = law.contrast(a-b,old.DAYS,seq.pairs(),old.previous)
            info[axis] = dict(distance=float(a.mean()),half=float(b.mean()),**base)
        out[name] = info
    return out


def verify(data):
    old.verify(read(old.PUBLIC))
    reg = read(REG)
    require(data['id']==reg['id']==812 and list(AXES)==reg['axes']
            and data['source']==old.canonical(fingerprints(FILES))
            and data['recheck']<=EPS and len(bytes.fromhex(data['archive']))==32
            and set(data['features'])==set(law.BLOCKS),'Signed score and exact comparison')
    for block,items in data['features'].items():
        require(tuple(items)==AXES,'Original ordering')
        original = read(old.PUBLIC)['summary'][block]
        for k in ('distance','half'):
            require(abs(sum(u[k] for u in items.values())-original['tree'][k]+original['product'][k])<=EPS,
                    'Exact full score difference')
        for r in items.values():
            require(abs(r['distance']-r['half']-r['difference'])<=EPS
                    and sum(r[k] for k in ('wins','ties','losses'))==20,'Complete window count')
    return [k for k in AXES if all(data['features'][b][k]['leave_month'][0]>law.TIE
                                   and data['features'][b][k]['difference']>law.TIE
                                   for b in ('stock','four'))]


def compute(lab,edition):
    sig = old.canonical(fingerprints(FILES))
    require(lab.is_dir() and not lab.is_relative_to(ROOT),'Private only')
    study = lab.parent.parent
    base,root = study/'交付与存量_20261226',study/'交付与货权_20261227'
    prior = read(lab/'dependence811'/(edition+'.json'))
    require(old.canonical(prior)==read(old.PUBLIC)['archive'],'Identical #811 private receipt')
    old.verify(read(old.PUBLIC))
    identify(base,root,edition)
    pairs = old.verified(base,root,edition)
    scores = []
    for i,((x,y),a) in enumerate(zip(pairs,prior['scores'],strict=True)):
        require(hashlib.sha256(x.astype('<f8').tobytes()+y.astype('<f8').tobytes()).hexdigest()
                ==prior['panels'][i],'No row or observation change')
        scores.append(one(x,y,a,by_pattern if edition=='A' else direct))
        print(edition,i+1,flush=True)
    path = lab/'shocks812'
    old.save(path/(edition+'.json'),scores)
    if edition=='A':
        return None
    first = read(path/'A.json')
    diff = max(float(np.max(abs(np.asarray(a[b][key])-c[b][key])))
               for a,c in zip(first,scores,strict=True) for b in law.BLOCKS for key in ('values','parts'))
    require(diff<=EPS and sig==old.canonical(fingerprints(FILES)),'Crossed and direct scores agree')
    return dict(id=812,source=sig,archive=old.canonical([first,scores]),recheck=diff,
                features=aggregate(first))


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--lab',type=lambda s:Path(s).resolve())
    cli.add_argument('--edition',choices=('A','B'))
    cli.add_argument('--publish',action='store_true')
    args = cli.parse_args()
    require((args.lab is None)==(args.edition is None) and (not args.publish or args.edition=='B'),
            'Need both signed replicas')
    result = compute(args.lab,args.edition) if args.lab else read(PUBLIC)
    if result:
        print(verify(result))
        if args.publish:
            old.save(PUBLIC,result)
