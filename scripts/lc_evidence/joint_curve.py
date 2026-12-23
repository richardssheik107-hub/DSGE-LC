"""Joint inventory, persistent outages and ore receipts, with dated second derivatives."""
from pathlib import Path
import numpy as np

from . import curvature as cr
from .record import check_hashes,digest,fingerprints,private_directory,read,require,write_json

br,ot,st,hr = cr.br,cr.ot,cr.st,cr.hr
hs,ds = hr.hs,hr.dr.ds
FILES = [*cr.FILES,Path(__file__).resolve()]
PLAN = dict(solve=br.sb.PLAN,fit=cr.PLAN,stocks=[0,2,3,4],events=['baseline','joint3'],
            extra=['reference_0','alternative_14'],extra_stock=3,
            other=['half_step','normal_four','joint_four'],
            note='Joint calendar as in section 193. Stored stock varies in units of opening anchor '
                 'monthly production. Include both terminal failures and branch errors.')


def jobs(key):
    for i in PLAN['stocks']:
        for scenario in PLAN['events']:
            yield f'i{i}_{scenario}',i,scenario,3,1.
        if key in PLAN['extra'] and i==PLAN['extra_stock']:
            yield f'i{i}_half_step',i,'baseline',3,.5
            yield f'i{i}_normal_four',i,'baseline',4,1.
            yield f'i{i}_joint_four',i,'joint3',4,1.


def case(scenario,h):
    return ds.calendar(scenario)+[(0.,None)]*(h-3)


def factors(m,path,stages,states,layers,tail):
    # The Hessian is used in the boundary rule, not in the nonlinear root solver.
    # Current Jacobians include the selected operating schedule at each date.
    A = []
    X,V,H = path
    step = 1.e-20
    for t,stage in enumerate(stages):
        u = np.r_[states[t].mean(0),layers[t].mean(0)]+1j*step*np.eye(m.ns+m.nu)
        x,v = u[:,:m.ns],u[:,m.ns:]
        z = ot.operating(m,x,v,*stage)
        y = m.successors(x,z)
        if t==len(stages)-1:
            child = tail(y,False)
        else:
            flat = y.reshape(-1,m.ns)
            pred = cr.wp.feedback(m,flat,X[t+1],V[t+1],H[t+1])
            child = ot.operating(m,flat,pred,*stages[t+1])
        J = (st.c.equations(m,x,z,child,True).imag/step).T
        B = np.linalg.inv(J[:,m.ns:])
        A.append((B,-B@J[:,:m.ns]))
    return A


def update(m,stages,layers,states,errors,gains):
    g,steps = None,[]
    for t in reversed(range(len(layers))):
        A = gains[t][0]
        rhs = errors[t]
        if g is not None:
            x = states[t].astype(complex)
            z = ot.operating(m,x,layers[t].astype(complex),*stages[t])
            y = m.successors(x,z)
            vs = np.repeat(layers[t+1]+1.e-20j*g,2,axis=0)
            cc = ot.operating(m,y.reshape(-1,m.ns),vs,*stages[t+1])
            rhs = rhs + st.c.equations(m,x,z,cc,True).imag/1.e-20
        g = -rhs@A.T
        steps.append(g)
    new = []
    x = states[0]
    for t,du in enumerate(reversed(steps)):
        v = layers[t]+du+(x-states[t])@gains[t][1].T
        new.append(v)
        if t+1<len(layers):
            x = ot.parent.next_x(m,x,ot.operating(m,x,v,*stages[t]))
    return new


def solve(m,graph,bank,stages,mat):
    h = len(stages)
    layers = np.split(mat,[(8**j-1)//7 for j in range(1,h)])
    _,tail = cr.rule(m,bank,h)
    trace = []
    for j in range(31):
        states,errors,norm = ot.evaluate(m,tail,graph[0][:1],stages,layers)
        trace.append(norm)
        require(np.isfinite(norm['scaled']).all(),'Solver')
        if (max(norm['raw'])<1.e-11 and max(norm['scaled'])<3.e-9) or j==30:
            break
        if j in (0,2,6,12):
            gains = factors(m,graph,stages,states,layers,tail)
        layers = update(m,stages,layers,states,errors,gains)
    return np.vstack(layers),trace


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
        for tag,i,scenario,h,factor in jobs(key):
            name = f'i{i}_t24_'
            graph = [d[name+k] for k in ('state','control','slope')]
            prefix = f'curve{i}_'+('half' if factor!=1. else 'main')
            cols = [prefix+'_'+k for k in ('state','value','slope','square')]
            if prefix not in rec['curves']:
                bank,log = cr.centres(m,graph,cr.PLAN['step']*factor)
                rec['curves'][prefix] = log
                store.update(dict(zip(cols,bank,strict=True)))
            bank = [store[k] for k in cols]
            seed = d[hs.tag(i,24,h,'price')]
            mat,trace = solve(m,graph,bank,case(scenario,h),seed)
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
