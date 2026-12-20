"""Upper envelopes under independent additive remainder, conditional on fixed response matrices.

This is a variance accounting restriction. A free positive remainder at the
two-date moment level need not be attainable by a causal structural model.
"""
import argparse
from pathlib import Path

import numpy as np
from scipy.linalg import eigh
from scipy.optimize import linprog

from . import operations_grid as grid
from .record import (VERIFY,check_hashes,close,fingerprints,read,require,write_json)

OUT = VERIFY/'lc_evidence_operations_share_20261220.json'
WINDOW = VERIFY/'lc_evidence_lead_test_20261219.json'
FILES = [*grid.FILES,grid.OUT,WINDOW,Path(__file__).resolve()]


def block(v):
    p,q,r,a,b,c,d = v
    return np.array([[p,r,a,c],[r,q,d,b],[a,d,p,r],[c,b,r,q]])


def cone(g):
    # Three independent innovations. The fourth innovation affects only slack.
    return np.array([block(col) for col in np.diagonal(g,axis1=1,axis2=2).T])


def evaluate_proof(A,G,v):
    w = np.array(v['weights'])
    upper = 0.
    value = np.zeros_like(w)
    obj = G.trace(axis1=2,axis2=3).mean(axis=0)/4
    require(w.min()>=0 and np.all(obj>0),'Nonnegative weights')
    for y,k,t in v['dual']:
        z = np.array(t)
        require(y>=0 and k in range(len(A)),'Dual direction')
        upper += y*(z@A[k]@z)
        value += y*(z@G[k]@z)
    require(np.min(value/obj)>=1-1e-10,'No dual support')
    close(upper,v['hi'],2e-9)
    close(obj@w,v['lo'],2e-9)
    gaps = A-np.einsum('wsij,s->wij',G,w)
    require(np.linalg.eigvalsh(gaps).min()>=-2e-10 and 0<=v['lo']<=upper+1e-9 and
            upper-v['lo']<2e-6 and upper<1.00001,'PSD witness')
    return gaps


def bounds(A,G):
    """LP on a growing set of directions. Return both inner and outer certificates."""
    norm = G.trace(axis1=2,axis2=3).mean(axis=0)/4
    h = G/norm[None,:,None,None]
    rows = [(j,e) for j in range(len(A)) for e in np.eye(4)]
    for it in range(128):
        l = np.array([e@h[j]@e for j,e in rows])
        b = np.array([e@A[j]@e for j,e in rows])
        r = linprog(-np.ones(len(norm)),A_ub=l,b_ub=b,method='highs',
                    options={'primal_feasibility_tolerance':1e-9,'dual_feasibility_tolerance':1e-9})
        require(r.success,'Supporting envelope')
        support = -r.ineqlin.marginals
        support = np.maximum(0.,support)
        support *= (1+2e-12)/min(l.T@support)
        hi = support@b
        more = []
        scale = 1.
        for j in range(len(A)):
            g = np.einsum('sij,s->ij',h[j],r.x)
            eig,x = eigh(g,A[j])
            scale = max(scale,eig[-1])
            more.append((j,x[:,-1]))
        w = r.x/(scale+1e-12)
        if hi-w.sum()<1e-6:
            v = dict(weights=(w/norm).tolist(),hi=float(hi),lo=float(w.sum()),iterations=it+1,
                     dual=[[float(y),j,e.tolist()] for y,(j,e) in zip(support,rows,strict=True) if y>0])
            evaluate_proof(A,G,v)
            return v
        rows.extend(more)
    raise ValueError('Envelope did not close')


def panel(t,bench):
    ir = t['coefficients']
    y = np.array([block(k['shape']) for k in bench])
    g = np.array([cone(np.array(z)) for z in ir])
    close(t['early'],g[0,:,0,1].sum()/np.sqrt(g[0,:,0,0].sum()*g[0,:,1,1].sum()))
    close(t['late'],g[1,:,0,1].sum()/np.sqrt(g[1,:,0,0].sum()*g[1,:,1,1].sum()))
    for key,ids in [('early',[0]),('late',[1]),('both',[0,1])]:
        for mode in ('equal','separate'):
            f = g[ids].sum(axis=1,keepdims=True) if mode=='equal' else g[ids]
            yield key+'_'+mode,y[ids],f


def validate(v):
    check_hashes(v,FILES)
    a = grid.validate(read(grid.OUT))
    bench = read(WINDOW)['summary']['empirical']
    require(v['benchmark']==bench and [k['id'] for k in v['cases']]==list(range(36)),'Reference')
    for t,s in zip(v['cases'],a['cases'],strict=True):
        close(t['late'],s['moments']['corr'])
        for name,y,h in panel(t,bench):
            evaluate_proof(y,h,t['results'][name])
    return v


def run():
    original = grid.validate(read(grid.OUT))
    bench = read(WINDOW)['summary']['empirical']
    cases = []
    for t in original['cases']:
        m,h,_ = grid.op.solve(t['design'])
        ir,_ = grid.loadings(m,h)
        require(abs(ir[:,3,:2]).max()<1e-10,'Collateral loading')
        w = dict(id=t['id'],coefficients=[],results={})
        for part,(l,r) in zip(bench,[(0,34),(34,69)],strict=True):
            a,b = grid.lag.g.loads(ir,l,r)
            require(len(a)==part['n'],'Window')
            p,q = part['sd']
            g = grid.lag.forms(a[:,:,:3]/p,b[:,:,:3]/q)
            z = g.trace(axis1=1,axis2=2)
            w[part['name']] = float(z[2]/np.sqrt(z[0]*z[1]))
            w['coefficients'].append(g.tolist())
        for key,y,f in panel(w,bench):
            w['results'][key] = bounds(y,f)
        cases.append(w)
    return validate(dict(sha256_lf=fingerprints(FILES),benchmark=bench,cases=cases))


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--publish',action='store_true')
    cli.add_argument('--solve',action='store_true')
    opt = cli.parse_args()
    require(not opt.publish or opt.solve,'Recompute first')
    a = run() if opt.solve else validate(read(OUT))
    if opt.publish:
        write_json(OUT,a)
    for k in a['cases'][0]['results']:
        print(k,max((t['results'][k]['hi'],t['id']) for t in a['cases']))
