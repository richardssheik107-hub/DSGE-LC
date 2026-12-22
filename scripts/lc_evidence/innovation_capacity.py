"""Price surprises compatible with symmetric operating support in the tangent solutions."""
import argparse
from pathlib import Path

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix, csr_matrix, eye, hstack, vstack

from . import lag_invoice as lag
from .record import (VERIFY, check_hashes, close, digest, fingerprints, finish, private_directory,
                     read, require, rows, write_json)

OUT = VERIFY/'lc_evidence_innovation_capacity_20261222.json'
FILES = [*lag.FILES,lag.OUT,Path(__file__).resolve()]
GROUPS = {'stock':[0], 'stock_start':[0,8], 'operation':list(range(9))}
PLAN = dict(groups=GROUPS,stationary=[12,20,69],errors=['real_close','nominal_close','real_settle'],
            dates=20,slack=1e-7,
            note='Relax the magnitude, mixing and number of signs, holding the real response '
                 'coefficients fixed. Symmetric support from the anchor, any constant offset. '
                 'Dated innovations are allowed to change direction and scale by month with '
                 'perfect hindsight. No structural refit or global bound.')


def program(L,h,obs=None):
    # L indexed by operating constraint, month of response, input shock.
    # The stationary problem maximizes one half-range. Dated problems minimize
    # the largest ratio of required support to the available anchor amount.
    m,n,k = L.shape
    fixed = obs is None
    if fixed:
        p = k
        M = csr_matrix(L.reshape(m*n,k))
        block = np.repeat(np.arange(m),n)
        cap = m
        c = np.r_[-h,np.zeros(m*n)]
        eq,rhs = None,None
    else:
        p = n*k+2
        s,t = np.tril_indices(n)
        length = len(s)
        block = (np.arange(m)[:,None]*n+s).ravel()
        numbers = L[:,s-t,:].ravel()
        cols = np.broadcast_to(t[:,None]*k+np.arange(k),(m,length,k)).ravel()
        M = coo_matrix((numbers,(np.repeat(np.arange(m*length),k),cols)),
                       shape=(m*length,p)).tocsr()
        cap = n*m
        eq = csr_matrix(np.column_stack([np.kron(np.eye(n),h),np.ones(n),
                                         np.zeros((n,1+len(block)))]))
        rhs = obs
        c = np.zeros(p+len(block))
        c[p-1] = 1.
    N = len(block)
    sum_rows = coo_matrix((np.ones(N),(block,np.arange(N))),shape=(cap,N))
    bound = np.full(cap,float(fixed))
    A0 = np.zeros((cap,p))
    if not fixed:
        A0[:,-1] = -1.
    A = vstack([hstack([M,-eye(N)]),hstack([-M,-eye(N)]),
                hstack([csr_matrix(A0),sum_rows])],format='csr')
    b = np.r_[np.zeros(2*N),bound]
    fit = linprog(c,A,b,eq,rhs,bounds=(None,None),method='highs',
                  options={'primal_feasibility_tolerance':1e-9,'dual_feasibility_tolerance':1e-9})
    require(fit.success,fit.message)
    # Independent primal checks from the response tensors and a numerical dual certificate.
    dual = fit.ineqlin.marginals
    diff = A.T@dual-c
    val = b@dual
    if fixed:
        path = fit.x[:p]
        peak = np.sum(abs(L@path),axis=1)
        close(max(peak),1.,1e-7)
        close(h@path,-fit.fun,1e-8)
        result = dict(width=float(-2*fit.fun))
    else:
        drift = fit.x[p-2]
        path = fit.x[:n*k].reshape(n,k)
        require(np.max(abs(path@h+drift-obs))<1.e-7,'Shock date')
        peak = np.array([np.sum(abs(np.einsum('ijk,jk->ij',L[:,:j+1],path[j::-1])),axis=1)
                         for j in range(n)]).max(axis=0)
        close(max(peak),fit.fun,1.e-7)
        diff += eq.T@fit.eqlin.marginals
        val += rhs@fit.eqlin.marginals
        result = dict(required=float(fit.fun),offset=float(drift))
    residual = float(max(abs(diff).max(),abs(fit.fun-val),max(dual),max(A@fit.x-b)))
    require(residual<PLAN['slack'],'Dual or primal accuracy')
    return dict(**result,residual=residual,peak=peak.tolist()),path


def constraints(r,a):
    # Physical responses only: no owner endowment or portfolio assumed available to spend.
    Z = a[:,8:17]
    require(np.max(abs(a[:,:17,3]))<1e-11,'Collateral has a physical effect')
    base = np.array(list(r['minimum'].values()))[:9]+abs(Z).sum(axis=(0,2))
    close(base[0],.008836190324682858,1e-11)
    close(base[8],.020640047715405608,1e-11)
    require(min(base)>0,'Operating anchor')
    return Z[:,:,:3].transpose(1,0,2)/base[:,None,None],a[0,0,:3]


def validate(v):
    check_hashes(v,FILES)
    require(v['plan']==PLAN and len(v['cases'])==21,'Cases')
    for case,ref in zip(v['cases'],read(lag.OUT)['results'],strict=True):
        require(case['id']==[ref['rule'],ref['adjust']] and case['sha']==ref['sha'],'Source')
        for k in ['fixed','dated']:
            for label,data in case[k].items():
                values = []
                for name,cols in GROUPS.items():
                    entry = data[name]
                    require(0<=entry['residual']<PLAN['slack'] and len(entry['peak'])==len(cols),
                            'Program')
                    if k=='fixed':
                        close(max(entry['peak']),1.,1e-7)
                        values.append(-entry['width'])
                    else:
                        close(max(entry['peak']),entry['required'],1e-7)
                        values.append(entry['required'])
                require(min(np.diff(values))>=-1e-7,'Constraint nesting')
        for group in GROUPS:
            widths = [case['fixed'][str(t)][group]['width'] for t in PLAN['stationary']]
            require(max(np.diff(widths))<=1.e-7,'Horizon')
    return v


def run(src,quotes,out):
    private_directory(out)
    ref = lag.validate(read(lag.OUT))
    ec = lag.cr.ec
    src_rows = rows(quotes/'levels.csv',read(ec.OUT)['local_sha256']['levels.csv'])
    obs = {}
    for name in PLAN['errors']:
        unit,price = name.split('_')
        p = ec.panel([r for r in src_rows if r['clock']=='tenth'][1:],unit,'log',price)
        e = p['forward']-p['premium']
        close(np.ptp(e),read(lag.cr.OUT)['market'][name]['range'],1e-11)
        obs[name] = e
    v = dict(plan=PLAN,sha256_lf=fingerprints(FILES),cases=[])
    detail = []
    for r in ref['results']:
        code = f"{r['rule']}_{r['adjust']}"
        path = src/(code+'.npy')
        require(digest(path)==r['sha'],'Stored response')
        L,h = constraints(r,np.load(path,allow_pickle=False))
        fixed,dated = {},{}
        for label,e in [*((str(t),None) for t in PLAN['stationary']),*obs.items()]:
            n = int(label) if e is None else len(e)
            table = {}
            for name,cols in GROUPS.items():
                table[name],solution = program(L[cols,:n],h,e)
                for j,point in enumerate(np.atleast_2d(solution)):
                    detail.append(dict(case=code,window=label,group=name,position=j,
                                       demand=point[0],material=point[1],capital=point[2]))
            (fixed if e is None else dated)[label] = table
        v['cases'].append(dict(id=[r['rule'],r['adjust']],sha=r['sha'],fixed=fixed,dated=dated))
        print(code,*[round(z['required'],3) for z in dated['real_close'].values()],flush=True)
    return finish(out,validate(v),{'witnesses.csv':detail})


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--source',type=Path,required=True)
    cli.add_argument('--quotes',type=Path,required=True)
    cli.add_argument('--out',type=Path,required=True)
    cli.add_argument('--publish',action='store_true')
    args = cli.parse_args()
    result = run(args.source,args.quotes,args.out)
    if args.publish:
        write_json(OUT,result)
