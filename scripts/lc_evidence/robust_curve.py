"""Differentiate directional derivatives to avoid differencing nearly equal levels."""
from pathlib import Path
import numpy as np
from . import joint_read as jr
from .record import check_hashes,digest,fingerprints,private_directory,read,require,write_json

jc,cr,ot,wp,br,hs = jr.jc,jr.cr,jr.ot,jr.wp,jr.br,jr.hs
st = cr.st
KEEP,I,J,DIAG,hw = cr.KEEP,cr.I,cr.J,cr.DIAG,cr.hw
FILES = [*jr.FILES,Path(__file__).resolve()]
PLAN = dict(previous=jc.PLAN,step=1.e-5,imag=1.e-20,stop=cr.PLAN['stop'],
            method='Symmetric real difference of complex-step derivatives along the same tangent.',
            regimes=['baseline','joint3'],depth=3,check='Halve step at i3, all four groups.')


def jobs():
    for i in jc.PLAN['stocks']:
        for scenario in PLAN['regimes']:
            yield f'i{i}_{scenario}',i,scenario,1.
        if i==3:
            yield 'i3_half_step',i,'baseline',.5


def fit(m,ref,initial,other,step):
    # Coefficients are in normalized coordinates, not in tons or monetary units.
    def residual(x,u):
        z = wp.operating(m,x,u)
        y = m.successors(x,z).reshape(-1,m.ns)
        future = wp.operating(m,y,cr.dec(m,y,other))
        return st.c.equations(m,x,z,future,True)
    k = len(KEEP)
    E = np.eye(m.ns)[KEEP]*m.widths
    v = initial.copy()
    eps = PLAN['imag']
    states = ref+1j*eps*np.vstack([np.zeros((1+m.nu,m.ns)),E])
    guide = 1j*eps*np.eye(1+m.nu+k,m.nu,k=-1)
    for j in range(8):
        F = residual(states,v+guide)
        A = F[1:m.nu+1].imag.T/eps
        f = F[0].real
        if hw.peak(f)<1.e-11:
            break
        v -= np.linalg.solve(A,f)
    require(hw.peak(f)<1.e-11,'Reference solve')
    H = np.linalg.solve(A,-F[1+m.nu:].imag.T/eps)
    # The diagonal direction is one unit, mixed directions are e_i+e_j.
    D = np.eye(k)[I]+np.eye(k)[J]
    D[DIAG] *= .5
    def derivative(s):
        # The imaginary component gives the slope without subtracting levels.
        delta = (s+1j*eps)*D
        return residual(ref+delta@E,v+delta@H.T).imag/eps
    rhs = (derivative(step)-derivative(-step))/(4.*step)
    Q = np.linalg.solve(A,-rhs.T)
    diag = Q[:,DIAG]
    Q[:,~DIAG] -= diag[:,I[~DIAG]]+diag[:,J[~DIAG]]
    return (ref,v,H,Q),dict(peak=hw.peak(f),steps=j,correction=hw.peak(v-initial),
                             slope=hw.peak(H),curvature=hw.peak(Q))


def centres(m,graph,step):
    X,V,H = graph
    T = PLAN['stop']
    require(m.ns==27 and len(X)==T+1 and np.min(m.widths[KEEP])>0.,'State axes')
    target = (X[-1],V[-1],H[-1][:,KEEP]*m.widths[KEEP],np.zeros((m.nu,len(I))))
    saved = [target]
    logs = {}
    for t in range(T-1,2,-1):
        target,logs[str(t)] = fit(m,X[t],V[t],target,step)
        saved.append(target)
    # Store only dates 3,...,T. No fabricated coefficients for dates 0,1,2.
    return [np.stack(b) for b in zip(*saved[::-1],strict=True)],logs


def run(root,src,out,role,sign):
    key = f'{role}_{sign}'
    path,folder = src/key,out/key
    private_directory(folder)
    parent = read(path/'solve.json')
    check_hashes(parent,br.sb.FILES)
    require(parent['role']==role and parent['sign']==sign and parent['plan']==br.sb.PLAN and
            parent['policy']==digest(path/'centred.npz'),'Parent')
    m,_ = st.c.load(root,hs.PLAN['roles'][role])
    rec = dict(plan=PLAN,role=role,sign=sign,sha256_lf=fingerprints(FILES),
               parent=parent['policy'],source=digest(path/'solve.json'),cases={},curves={})
    store = {}
    with np.load(path/'centred.npz',allow_pickle=False) as d:
        h = PLAN['depth']
        for tag,i,scenario,factor in jobs():
            name = f'i{i}_t24_'
            graph = [d[name+k] for k in ('state','control','slope')]
            prefix = f'curve{i}_'+('half' if factor!=1. else 'main')
            cols = [prefix+'_'+k for k in ('state','value','slope','square')]
            if prefix not in rec['curves']:
                bank,log = centres(m,graph,PLAN['step']*factor)
                rec['curves'][prefix] = log
                store.update(dict(zip(cols,bank,strict=True)))
            bank = [store[k] for k in cols]
            seed = d[hs.tag(i,24,h,'price')]
            mat,trace = jc.solve(m,graph,bank,jc.case(scenario,h),seed)
            require(np.isfinite(mat).all(),'Finite')
            rec['cases'][tag] = dict(trace=trace,curve=cols)
            store[tag] = mat
            print(key,tag,len(trace),max(trace[-1]['raw']),flush=True)
    path = folder/'joint.npz'
    with path.open('xb') as stream:
        np.savez(stream,**store)
    rec['policy'] = digest(path)
    write_json(folder/'solve.json',rec)


if __name__=='__main__':
    a = hs.cli()
    run(a.root,a.src,a.out,a.role,a.sign)
