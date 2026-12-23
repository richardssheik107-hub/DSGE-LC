"""One month's notice versus the identical surprise at the next decision date.

Solve 26 equations today and 26 on every economically distinct next node jointly.
All branches under the original shock kernel are subsequently audited.
"""
import argparse
from pathlib import Path

import numpy as np
from scipy.optimize import root

from . import contingent_solve as experiment
from .record import digest, fingerprints, private_directory, require, write_json

c = experiment.c
FILES = [*experiment.FILES,Path(__file__).resolve()]
PLAN = dict(roles=experiment.PLAN['roles'],treatments=experiment.PLAN['compare'],
            initial=[0,14],future=16,terminal=256,limits=experiment.PLAN['limits'],
            scope='One month of advance notice with uncertain demand and cost. '
                  'Whole tree on announcements. Surprise conditional on realized baseline states. '
                  'No repeated event or re-estimation.')


def dates(m,x,v,loss,slot):
    z = c.recover(m,x,*c.control(m,v[:,0]),np.zeros(3),0.)
    nxt = m.successors(x,z)
    # Distinct contingent controls for the eight triples, collateral is slack at both signs.
    controls = np.repeat(v[:,1:],2,axis=1).reshape(-1,26)
    flat = nxt.reshape(-1,m.ns)
    event = c.recover(m,flat,*c.control(m,controls),loss,slot)
    return z,nxt,event


def solve(m,f,guess,x,loss,slot,initial=None,known=True):
    """Triangular sparse differentiation for the 8 separate state contingencies."""
    if initial is None:
        top = c.encode(m,*guess.adjusted(x)[:2])
        first = m.recover(x,*c.control(m,top))
        bottom = c.encode(m,*guess.adjusted(m.successors(x,first)[0,::2])[:2])
        initial = np.vstack([top,bottom])
    log = []
    def evaluate(values,rule):
        v = values.reshape(-1,9,26)
        state = np.tile(x.astype(v.dtype),(len(v),1))
        z,y,w = dates(m,state,v,loss,slot)
        # If the event was not anticipated, the time-zero decisions are locked.
        if known:
            a = c.equations(m,state,z,w,True)
        else:
            a = v[:,0]-initial[0]
        slim = {k:t[::2] for k,t in w.items()}
        _,end = c.forward(m,rule,y[:,::2].reshape(-1,m.ns),slim)
        b = c.equations(m,y[:,::2].reshape(-1,m.ns),slim,end,True)
        return np.column_stack([a,b.reshape(len(v),-1)])

    def residual(u):
        r = evaluate(u,f)[0]
        log.append(float(np.max(abs(r))))
        return r

    def jac(u):
        step = 1.e-20
        mat = np.zeros((234,234))
        # Top columns change every branch. Each bottom block only affects
        # its own Euler conditions and the current conditional expectations.
        v = u.reshape(9,26)
        unit = np.eye(26)*1j*step
        top = np.tile(v.astype(complex),(26,1,1))
        top[:,0] += unit
        mat[:,:26] = (evaluate(top,guess).imag/step).T
        bottom = np.tile(v.astype(complex),(26,1,1))
        bottom[:,1:] += unit[:,None,:]
        b = evaluate(bottom,guess).imag/step
        for i in range(1,9):
            ix = slice(i*26,(i+1)*26)
            mat[ix,ix] = b[:,ix].T
        if known:
            inputs = np.tile(x.astype(complex),(208,1))
            vals = np.tile(v.astype(complex),(208,1,1))
            vals[:,1:] += (np.eye(208)*1j*step).reshape(208,8,26)
            z,_,w = dates(m,inputs,vals,loss,slot)
            mat[:26,26:] = (c.equations(m,inputs,z,w,True).imag/step).T
        return mat

    ans = root(residual,initial.ravel(),jac=jac,method='hybr',
               options=dict(factor=.2,xtol=5.e-11,maxfev=60))
    return ans.x.reshape(9,26),dict(ok=bool(ans.success),code=int(ans.status),
                calls=ans.nfev,jac=ans.njev,peak=float(np.max(abs(ans.fun))),trace=log)


def run(root,role,index,out):
    private_directory(out)
    m,f = c.load(root,PLAN['roles'][role])
    guess = c.tangent_policy(m,f)
    result = dict(plan=PLAN,sha256_lf=fingerprints(FILES),role=role,index=index,cases={})
    grids = {}
    for name in PLAN['treatments']:
        state,loss,slot = experiment.setup(m,name,index)
        for mode in (['known'] if name=='base' else ['known','surprise']):
            tag = name+'_'+mode
            values,trace = solve(m,f,guess,state[None],loss,slot,grids.get('base_known'),mode=='known')
            require(np.isfinite(values).all(),'Finite controls')
            grids[tag] = values
            result['cases'][tag] = trace
            print(role,index,tag,trace['peak'],trace['calls'],flush=True)
    file = out/'tree.npz'
    with file.open('xb') as stream:
        np.savez(stream,**grids)
    result['tree'] = digest(file)
    write_json(out/'solve.json',result)


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--root',type=Path,required=True)
    cli.add_argument('--role',choices=PLAN['roles'],required=True)
    cli.add_argument('--index',type=int,choices=PLAN['initial'],required=True)
    cli.add_argument('--out',type=Path,required=True)
    cfg = cli.parse_args()
    run(cfg.root,cfg.role,cfg.index,cfg.out)
