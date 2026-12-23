"""Three jointly endogenous decision dates followed by unmodified G6.

Solve the tree by backward block elimination. The cheap tangent continuation
only supplies a preconditioner. Every nonlinear residual calls the disk rule.
"""
import argparse
from pathlib import Path

import numpy as np

from . import contingent_read as old, notice_tree as tree
from .record import check_hashes, digest, fingerprints, private_directory, read, require, write_json

c, exp = old.c, old.experiment
FILES = list(dict.fromkeys([*old.FILES,*tree.FILES,Path(__file__).resolve()]))
PLAN = dict(cases=['both_known','hard25','base_known'],initial=tree.PLAN['initial'],
            roles=tree.PLAN['roles'],limits=tree.PLAN['limits'],layers=[1,8,64],rounds=4,
            scope='Three decision dates. Retain G6 from date three. No repeated event.')


def operation(m,case,t,x,v):
    name = ('both' if case=='both_known' and t==1 else
            'hard25' if case=='hard25' and t==0 else 'base')
    loss,slot = exp.GRID[name][:2]
    return c.recover(m,x,*c.control(m,v),[0.,loss,0.],slot*m.c0.q)


def next_x(m,x,z):
    return m.successors(x,z)[:,::2].reshape(-1,m.ns)


def seed(m,f,x,case,warm):
    layers = [warm[:1]]
    for t in (0,1):
        x = next_x(m,x,operation(m,case,t,x,layers[-1]))
        if t==0 and len(warm)==9:
            layers.append(warm[1:])
        else:
            y,h,_ = f.adjusted(x)
            layers.append(c.encode(m,y,h))
    return layers


def evaluate(m,f,x,case,layers):
    states,errors,raw = [],[],[]
    for t,v in enumerate(layers):
        states.append(x)
        z = operation(m,case,t,x,v)
        y = m.successors(x,z)
        if t<2:
            child = operation(m,case,t+1,y.reshape(-1,m.ns),np.repeat(layers[t+1],2,axis=0))
        else:
            child = old.repeat_controls(m,f,y,np.arange(len(x)*16)//2)
        errors.append(c.equations(m,x,z,child,True))
        raw.append(float(abs(c.equations(m,x,z,child,False)).max()))
        x = y[:,::2].reshape(-1,m.ns)
    return states,errors,dict(raw=raw,scaled=[float(abs(e).max()) for e in errors])


def eliminate(m,guess,case,t,x,v,residual,down):
    """Child response dv = g + H dx, including the shared parent state feedback."""
    step = 1.e-20
    n,ns = len(x),m.ns
    width = ns+26+1
    test = np.column_stack([x,v])[:,None,:]+1j*step*np.eye(width,width-1)
    xx,uv = np.split(test.reshape(n*width,-1),[ns],axis=1)
    z = operation(m,case,t,xx,uv)
    if down is None:
        _,child = c.forward(m,guess,xx,z)
    else:
        below,g,H = [np.repeat(a,2,axis=0).reshape(n,16,*a.shape[1:]) for a in down]
        y = m.successors(xx,z).reshape(n,width,16,ns)
        change = np.einsum('nkdj,ndij->nkdi',y.imag,H)
        change[:,-1] += step*g
        vc = (below[:,None]+1j*change).reshape(-1,26)
        child = operation(m,case,t+1,y.reshape(-1,ns),vc)
    jac = (c.equations(m,xx,z,child,True).imag/step).reshape(n,width,26).transpose(0,2,1)
    rhs = np.concatenate([(residual+jac[:,:,-1])[:,:,None],jac[:,:,:ns]],axis=2)
    coef = np.linalg.solve(jac[:,:,ns:-1],-rhs)
    return coef[:,:,0],coef[:,:,1:]


def update(m,guess,case,layers,states,errors):
    gains = [None]*3
    for t in (2,1,0):
        # Bound temporary memory at the deepest Jacobian blocks.
        pieces = []
        for start in range(0,len(states[t]),2):
            part = slice(start,start+2)
            child = slice(start*8,(start+2)*8)
            down = None if t==2 else [a[child] for a in (layers[t+1],*gains[t+1])]
            pieces.append(eliminate(m,guess,case,t,states[t][part],layers[t][part],errors[t][part],down))
        gains[t] = tuple(np.concatenate(seq) for seq in zip(*pieces,strict=True))
    x = states[0]
    new = []
    for t,(g,H) in enumerate(gains):
        v = layers[t]+g+np.einsum('nij,nj->ni',H,x-states[t])
        new.append(v)
        if t<2:
            x = next_x(m,x,operation(m,case,t,x,v))
    return new


def run(root,role,index,notice,dated,out):
    private_directory(out)
    info = read(notice/'solve.json')
    check_hashes(info,tree.FILES)
    require(info['tree']==digest(notice/'tree.npz') and info['plan']==tree.PLAN and
            info['index']==index and info['role']==role,'Notice input')
    rec,prior = old.read_frozen(dated,role)
    result = dict(plan=PLAN,role=role,index=index,notice=info['tree'],dated=rec['event_policy'],
                  sha256_lf=fingerprints(FILES),trace={})
    m,f = c.load(root,PLAN['roles'][role])
    guess = c.tangent_policy(m,f)
    x = exp.setup(m,'base',index)[0][None]
    saved = {}
    with np.load(notice/'tree.npz',allow_pickle=False) as data:
        for case in PLAN['cases']:
            cold = prior['hard25'][index//2][None] if case=='hard25' else data[case]
            layers = seed(m,f,x,case,cold)
            trace = []
            for step in range(PLAN['rounds']+1):
                states,errs,norm = evaluate(m,f,x,case,layers)
                trace.append(norm)
                print(role,index,case,step,norm,flush=True)
                if (max(norm['raw'])<5.e-12 and max(norm['scaled'])<1.e-8) or step==PLAN['rounds']:
                    break
                layers = update(m,guess,case,layers,states,errs)
            saved[case] = np.vstack(layers)
            result['trace'][case] = trace
    with (out/'receding.npz').open('xb') as stream:
        np.savez(stream,**saved)
    result['controls'] = digest(out/'receding.npz')
    write_json(out/'solve.json',result)


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    for name in ('root','notice','dated','out'):
        cli.add_argument('--'+name,type=Path,required=True)
    cli.add_argument('--role',choices=PLAN['roles'],required=True)
    cli.add_argument('--index',type=int,choices=PLAN['initial'],required=True)
    run(**vars(cli.parse_args()))
