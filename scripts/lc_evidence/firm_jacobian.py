"""Full residual derivative for the R26 polynomial correction, including transfers and all dates."""
import argparse
import gc
from pathlib import Path
from time import monotonic

import numpy as np

from . import firm_nodes as nodes
from .record import (read,check_hashes,digest,fingerprints,private_directory,
                     require,write_json)

rat = nodes.rat
js = rat.js
K = 8
# A choice affects next period's Q-, C-, construction, plan, I-, due quantity and three bond coordinates.
# The two derivative columns for the settled wealth of I and D must come last.
DIMS = [3,4,7,13,14,15,10,11,12]
ACTUAL = [4,5,8,17,18,19,11,12,13]
FILES = [*nodes.FILES,Path(__file__).resolve()]


def slopes(f):
    """Derivatives of the homogeneous numerator tables with risk power 0, 2, 4, 6."""
    for n,a in zip((7,5,3,1),f.tables,strict=True):
        address = js.addresses(1,n-1)[DIMS]
        power = np.array([1+(js.indices(n-1)==j).sum(1) for j in DIMS])
        # Avoid a second copy of the largest derivative tensor.
        z = np.empty((a.shape[0],len(DIMS),address.shape[1]))
        for i in range(len(DIMS)):
            z[:,i] = a[:,address[i]]*power[i]
        yield z.reshape(len(a)*len(DIMS),-1)


def terms(f,x,diff):
    m = f.m
    z = np.ones((len(x),m.dim))
    z[:,:-1] = ((x-m.base)/m.widths)[:,rat.jets.KEEP]
    ke = x[:,6]+x[:,9:11]@m.p.ramp_weights
    z[:,5] = m.k0*(1-m.k0/ke)/m.widths[6]
    w = m.widths[12:14]
    seed = z[:,11:13]+m.base[m.hslice]*(m.base[m.findex]-x[:,m.findex,None])/w
    extra = (x[:,m.hslice]-m.base[m.hslice])/w
    z[:,11:13] = seed
    for _ in range(3):
        pr = m.c0.spot*(1+f.evaluate(z,True)[:,0])
        z[:,11:13] = seed+extra*(pr-x[:,m.findex])[:,None]
    for j,n in enumerate((7,5,3,1)):
        y = rat.evaluate_table(z,f.tables[j],n)
        g = (rat.evaluate_table(z,diff[j],n-1) if n>1 else
             np.broadcast_to(diff[j].T,(len(x),diff[j].shape[0]))).reshape(len(x),m.nu,-1)
        if not j:
            det = 1+y[:,rat.OWNERS]
            require(det.min()>0,'Denominator')
            d = det.prod(1,keepdims=True)
            ld = np.sum(g[:,rat.OWNERS]/det[:,:,None],axis=1)
            val,grad = y,g
        else:
            r = 2*j-1
            val += y/d**r
            grad += (g-r*y[:,:,None]*ld[:,None,:])/d[:,:,None]**r
    # Implicit derivative as a preconditioner. Actual evaluations always use 3 substitutions.
    a = (grad[:,:,-2:]@extra[:,:,None])[:,:,0]*m.c0.spot
    require(np.max(abs(a[:,4]))<.5,'Nonlocal price feedback')
    a /= 1-a[:,4:5]
    return val,z,det,grad+a[:,:,None]*grad[:,4:5,:],a


def parent(f,x,diff):
    pieces = [terms(f,x[i:i+12],diff) for i in range(0,len(x),12)]
    return tuple(np.vstack(v) for v in zip(*pieces,strict=True))


def recover(m,x,v):
    h = v[:,-2:]+m.base[m.hslice]
    return m.recover(x.astype(v.dtype,copy=False),m.positive_anchor*(1+v[:,:-2]),np.c_[h,-h.sum(axis=1)])


def raw(f,x):
    m = f.m
    a = f(x)
    nx = m.successors(x,a)
    y = f(nx.reshape(-1,m.ns))
    future = {j:t.reshape((len(x),16)+t.shape[1:]) for j,t in y.items()}
    return m.conditions(x,a,future,scaled=False).reshape(len(x),m.nu)


def kernel(f,x,diff):
    m = f.m
    require(m.nu==21 and m.ns==20 and m.interior and not m.notice and
            np.array_equal(np.array(rat.jets.KEEP)[DIMS],ACTUAL),'Unexpected layout')
    n = len(x)
    v,z,det,_,a = parent(f,x,diff)
    cur = recover(m,x,v)
    nxt = m.successors(x,cur)
    require(np.array_equal(nxt[:,::2,:3],nxt[:,1::2,:3]) and
            np.array_equal(nxt[:,::2,4:],nxt[:,1::2,4:]),'Collateral pairing')
    nx = nxt[:,::2].reshape(-1,m.ns)
    u,zp,dp,g,ap = parent(f,nx,diff)

    def equations(now,future):
        now = now.astype(np.result_type(now,future),copy=False)
        c = recover(m,x,v+now+a*now[:,4:5])
        new = m.successors(x.astype(now.dtype),c)[:,::2].reshape(-1,m.ns)
        delta = (new-nx)[:,ACTUAL]
        delta[:,-2:] += ((new[:,m.hslice]-nx[:,m.hslice])*
            (m.c0.spot*(1+u[:,4:5])-nx[:,m.findex,None])
            -nx[:,m.hslice]*(new[:,m.findex,None]-nx[:,m.findex,None]))
        delta /= m.widths[ACTUAL]
        dy = np.einsum('nuk,nk->nu',g,delta)
        ft = recover(m,new,u+dy+future+ap*future[:,4:5])
        ff = {j:t.reshape((n,K)+t.shape[1:]) for j,t in ft.items()}
        return m.conditions(x.astype(now.dtype),c,ff,scaled=False,probabilities=2*m.prob[::2]).reshape(n,m.nu)

    eps = 1e-22
    zero,empty = np.zeros_like(v),np.zeros_like(u)
    value = equations(zero,empty)
    d = np.zeros((n,m.nu,1+K,m.nu))
    for j,col in enumerate(np.eye(m.nu)*1j*eps):
        d[:,:,0,j] = equations(col[None],empty).imag/eps
        if j<m.npositive:
            for b in range(K):
                blank = empty.astype(complex)
                blank[b::K] = col
                d[:,:,b+1,j] = equations(zero,blank).imag/eps
    def pack(t,s):
        return np.concatenate((t[:,None],s.reshape(n,K,-1)),axis=1)
    return value,d,pack(z,zp),pack(det,dp)


def blocks(n):
    for start in range(0,n,144):
        yield start,f'block{start//144:03d}.npz'


def build(base,source,out,resume):
    tic = monotonic()
    x,_,v = nodes.inputs(base,source)
    key = dict(sha256_lf=fingerprints(FILES),design=digest(source/'design.json'))
    if resume:
        require(read(out/'start.json')==key and not (out/'index.json').exists(),'Resume identity')
    else:
        private_directory(out)
        write_json(out/'start.json',key)
    m,f = nodes.load(base)
    diff = list(slopes(f))
    gc.collect()
    hashes,peaks = {},[]
    print('derivatives',len(x),'seconds',round(monotonic()-tic,1),flush=True)
    for start,name in blocks(len(x)):
        file = out/name
        if resume and file.exists():
            require(read(file.with_suffix('.json'))['digest']==digest(file),'Incomplete block')
        else:
            end = min(len(x),start+144)
            values = [kernel(f,x[i:min(i+24,end)],diff) for i in range(start,end,24)]
            r,d,z,levels = [np.vstack(j) for j in zip(*values,strict=True)]
            require(all(np.isfinite(t).all() for t in (r,d,z,levels)),'Nonfinite derivative')
            check = float(abs(raw(f,x[start:start+1])-r[:1]).max())
            require(check<1e-12,'Conditional derivative point')
            with file.open('xb') as stream:
                np.savez(stream,r=r,d=d,z=z,levels=levels)
            write_json(file.with_suffix('.json'),dict(digest=digest(file),check=check,peak=float(abs(r).max())))
        hashes[name] = digest(file)
        peaks.append(read(file.with_suffix('.json'))['peak'])
        if len(hashes)%4==1:
            print(len(hashes),round(monotonic()-tic,1),max(peaks),flush=True)
    require(key['sha256_lf']==fingerprints(FILES),'Source changed')
    write_json(out/'index.json',dict(**key,blocks=hashes,n=len(x),peak=max(peaks)))


def verify(source,folder):
    v = read(folder/'index.json')
    check_hashes(v,FILES)
    require(v['design']==digest(source/'design.json') and
            list(v['blocks'])==[k for _,k in blocks(v['n'])],'Incomplete cache')
    for k,sha in v['blocks'].items():
        require(digest(folder/k)==sha,'Derivative integrity')
    return v


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ('base','source','out'):
        cli.add_argument('--'+name,type=Path,required=True)
    cli.add_argument('--resume',action='store_true')
    build(**vars(cli.parse_args()))
