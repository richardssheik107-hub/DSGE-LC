"""Frozen D boundary gradients. One joint support, one month and one address at a time."""
import argparse
from pathlib import Path

import numpy as np

from . import dispatch_buffer_branch as pre, dispatch_dual_model as model
from .record import ROOT, digest, fingerprints, read, require, write_json

FILES = list(dict.fromkeys([*pre.FILES, pre.PUBLIC, *model.FILES, Path(__file__).resolve()]))
canonical = pre.legacy.buyer.canonical
TOL = 1.e-8


def terms(t, x, v, g0):
    """Back out both gradients from D marginal products, compare to the new system."""
    m, p = t.m, t.m.p
    d = model.Dual(t)
    X, V = model.extend(x), model.extend(v)
    old = [t.allocation(a,b) for a,b in zip(x,v,strict=True)]
    new = [d.allocation(a,b) for a,b in zip(X,V,strict=True)]
    err = np.zeros(6)
    panel = []
    for i in range(5):
        z, n = old[i], len(x[i])
        err[0] = max(err[0], *(float(np.max(abs(z[k]-new[i][k]))) for k in z))
        if i == 4:
            for s in (True,False):
                lhs = d.residual(X[i], V[i], scaled=s)
                rhs = t.residual(x[i], v[i], scaled=s)
                err[1] = max(err[1],abs(lhs[:, :32]-rhs).max(),abs(lhs[:,32:]).max())
            continue
        f = old[i+1]
        err[2] = max(err[2], abs(d.move(X[i],new[i]).reshape(-1,29)-X[i+1]).max())
        for s in (True,False):
            diff = (d.equations(X[i],new[i],new[i+1],s)[:, :32]
                    -t.equations(x[i],z,f,s))
            err[1] = max(err[1],abs(diff).max())
        def marginal(q):
            return (q['yb']*q['pb'])[:,None]*np.array([p.alpha_s,p.alpha_c])/np.c_[q['ds'],q['picked']]
        current = marginal(z)
        nxt = marginal(f).reshape(n,8,2)
        disc = p.beta*(f['consumption'][:,2].reshape(n,8)/z['consumption'][:,2,None])**(-p.gamma[2])
        carry = p.inventory_survival*(disc[:,:,None]*nxt).mean(1)
        gap = current+p.storage_linear-carry
        err[3] = max(err[3],abs(gap-d.raw_gap(new[i],new[i+1])).max())
        spread = current[:,1]-current[:,0]
        diff = carry[:,1]-carry[:,0]-spread
        err[4] = max(err[4], abs(diff-(gap[:,0]-gap[:,1])).max())
        panel.append(np.column_stack((gap, current, carry, nxt[:,:,1].max(1),
                                      (nxt[:,:,1]-nxt[:,:,0]).max(1), diff)))
    panel = np.vstack(panel)
    err[5] = abs(panel[:,0]-g0).max()
    require(panel.shape==(585,9) and np.isfinite(panel).all() and
            np.max(err)<=model.SPEC['identity'],'All D balances and boundary effects')
    return panel, err


def original(study, edition, lane=0, stride=1):
    return pre.legacy.inputs.stream(study/'交付与存量_20261226', study/'交付与货权_20261227',
                                    edition, lane, stride)


def group(A, mask):
    f,c = (A[:,:,:2] < -TOL).transpose(2,0,1)
    bind = A[:,:,3]>A[:,:,2]+TOL
    common = c & (A[:,:,8]>=-TOL)
    return dict(n=int(mask.sum()), flex=int((mask&f).sum()), contract=int((mask&c).sum()),
                either=int((mask&(f|c)).sum()), both=int((mask&f&c).sum()),
                trees=int((mask&c).any(1).sum()), expensive=int((mask&c&bind).sum()),
                expensive_carry=int((mask&common&bind).sum()))


def run(lab, edition):
    out = lab/'下游双库存_20261230'/'marginal'
    require(not out.resolve().is_relative_to(ROOT) and edition in ('A','B'),'Private signed study')
    out.mkdir(exist_ok=True, parents=True)
    source = canonical(fingerprints(FILES))
    pre.verify(read(pre.PUBLIC))
    path = lab/'buffer770'/f'nodes{edition}.npz'
    require(digest(path)==read(pre.PUBLIC)['private_sha'],'Signed boundary tree')
    with np.load(path,allow_pickle=False) as a:
        fields = {k:a[k] for k in ('day','pair','target_layer','input_seals','g')}
    rows, checks = [], []
    for i,(day,k,j,t,(x,v),seal,_,key) in enumerate(original(lab.parent.parent,edition)):
        require((day,k,j,canonical(seal))==tuple(fields[s][i] for s in
                ('day','pair','target_layer','input_seals')) and j==key['layer'],'Address in #770')
        with pre.legacy.model.installed(t,'both'):
            values, err = terms(t,x,v,fields['g'][i,:,0])
        rows.append(values)
        checks.append(err)
        if (i+1)%32==0:
            print(edition,i+1,flush=True)
    A = np.stack(rows)
    require(A.shape==(176,585,9) and source==canonical(fingerprints(FILES)), 'Complete evaluation')
    target = fields['target_layer'][:,None]
    layer = np.broadcast_to(pre.LAYER,A.shape[:2])
    masks = dict(all=layer>=0, parent=layer==target-1, target=layer==target,
                 **{f'layer{j}':layer==j for j in range(4)})
    f = out/f'detail{edition}.npy'
    if not f.exists():
        with f.open('xb') as handle:
            np.save(handle,A,allow_pickle=False)
    require(np.array_equal(A,np.load(f,allow_pickle=False)), 'No drift in signed local gradients')
    summary = dict(id=997, source=source, reference=digest(path), panel=digest(f),
                   errors=np.max(checks,axis=0).tolist(),minimum=A[:,:,:2].min((0,1)).tolist(),
                   groups={k:group(A,q) for k,q in masks.items()})
    file = out/f'check{edition}.json'
    if not file.exists():
        write_json(file,summary)
    require(summary==read(file),'No changes on replay')
    print(summary)


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--lab', type=lambda s:Path(s).resolve(), required=True)
    cli.add_argument('--edition', choices=('A','B'),required=True)
    run(**vars(cli.parse_args()))
