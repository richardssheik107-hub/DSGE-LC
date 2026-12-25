"""Local extensions of the empirically reweighted candidate, without changing the G6 rule.

Two routes can have distinct usable own slots and/or regular input receipts.
Each candidate has its own generalized-Schur solution and risky allocation.
"""
import argparse
from copy import copy
from itertools import product
from types import FunctionType, MethodType
from pathlib import Path

import numpy as np
from scipy.optimize import root

from model.dsge import linear_re as re
from . import emp_anchor as anchor
from .record import (ROOT,digest,fingerprints,private_directory,read,require,write_json)

DOC = ROOT/'references/lc_evidence_emp_supply_20261225.json'
PLAN = read(DOC)
FILES = list(dict.fromkeys([*anchor.FILES,DOC,Path(__file__).resolve(),Path(re.__file__)]))
CASES = [('common',0.,0.)]+list(product(list(PLAN['families'])[1:],PLAN['rho'],PLAN['sigma']))
OBS = ['sc','mica','salt','rest','q','spot','forward','free','main','gross','planned',
       'commitment','load_sc','load_mica','load_salt','buy_sc','buy_mica']
D = PLAN['base_state']


def _with_slot_derivatives():
    # The parent also works with polynomial objects and casts the weights
    # to Python floats. For numeric local differentiation the own-hour
    # multiplier is a variable. Preserve complex coefficients in this
    # factory alone, including its cost and activation terms.
    pd = anchor.ja.fj.pq.pd
    def weighted(w, v):
        return sum(a*b for a,b in zip(w,v,strict=True))
    def coefficient(x):
        return x.item() if isinstance(x,np.generic) else x
    numeric = FunctionType(pd.compute.__code__,
                           dict(pd.compute.__globals__,weighted=weighted,float=coefficient))
    return FunctionType(pd.Plants.recover.__code__,
                        dict(pd.Plants.recover.__globals__,compute=numeric))


_real_or_complex = _with_slot_derivatives()


def technology(m,x,y,h,d):
    """Derivative-safe real or complex perturbation of the own-production cells.

    d is one common condition for this batch of points. The arrival penalty
    moves its target, leaving the raw material cost and customer supply fixed.
    """
    p = object.__new__(type(m))
    p.__dict__.update(vars(m))
    line = p.base_model = copy(m.base_model)
    line.other = m.other*np.r_[1.+d[:2],1.]
    line.recover = MethodType(_real_or_complex,line)
    z = p.recover(x,y,h,np.broadcast_to(-d[2:],(len(x),2)))
    for j,k in enumerate(('sc','mica')):
        z['feed_'+k] = z['feed_'+k]+m.usable*m.other[j]*d[j]*z['a_'+k]
    return z


def observe(m,z):
    cap = z['capacity'][:,None]*m.shares
    production = np.column_stack([z['q_'+k] for k in ('sc','mica','salt')])
    return np.log(np.column_stack((production,production[:,1:].sum(1),z['q'],z['spot'],
                  z['forward'],z['inv'],.5*(z['inv']+z['physical']),z['physical'],
                  z['planned'],z['c'],production/cap,z['raw_buy'])))


class Local:
    """Append independent, symmetric AR(1) signals. The original four remain untouched."""
    def __init__(self,index):
        self.index = index
        family,self.rho,self.sigma = CASES[index]
        self.active = PLAN['families'][family]
        m = self.core = anchor.Empirical(anchor.spec('mix'))
        k = len(self.active)
        self.ns = D+k
        self.center = np.r_[m.center,np.zeros(k)]
        self.scale = np.r_[m.scale,np.full(k,.01)]
        self.extra = np.array(list(product([-1.,1.],repeat=k))).reshape(2**k,k)
        self.signs = np.column_stack((np.repeat(m.eps,2**k,axis=0),
                                      np.tile(self.extra,(len(m.eps),1))))
        self.prob = np.full(len(self.signs),1./len(self.signs))
        self.shock = np.zeros((self.ns,4+k))
        self.shock[:4,:4] = np.diag(m.p.shock_scales)
        self.shock[D:,4:] = np.eye(k)*self.sigma
        self.shock /= self.scale[:,None]
        require(self.sigma/(1-self.rho)<PLAN['limit'] and m.ns==D,'Bounded exogenous paths')

    def __getattr__(self,key):
        return getattr(self.core,key)

    def recover(self,x,y,h):
        # The linear solver always evaluates a single economic state.
        require(x.shape==(1,self.ns),'Local evaluation')
        d = np.zeros(4,dtype=x.dtype)
        d[self.active] = x[0,D:]
        return technology(self.core,x[:,:D],y,h,d)

    def conditions(self,x,z,f,scaled,probabilities=None):
        return self.core.conditions(x[:,:D],z,f,scaled,
                                    self.prob if probabilities is None else probabilities)

    def successors(self,x,z):
        pre = self.core.successors(x[:,:D],z)
        nxt = np.repeat(pre,len(self.extra),axis=1)
        news = self.rho*x[:,None,D:]+self.sigma*self.signs[None,:,4:]
        return np.concatenate([nxt,news],axis=2)

    def covariance(self,sol):
        load = sol['policy']@self.shock
        spot = self.c0.spot*load[4]
        sdf = -np.asarray(self.p.gamma)[:,None]*load[7:11]
        cov = sdf@spot
        diff = (cov[2:]-cov[1])/(self.risk_scale**2*self.c0.spot)
        return diff,spot,cov

    def select(self):
        def equations(h):
            return self.covariance(re.solve_linear(self,h))[0]
        r = root(equations,[-.10,.05],tol=1e-9)
        sol = re.solve_linear(self,r.x)
        diff,spot,cov = self.covariance(sol)
        slack = self.p.beta*self.c0.next_bonds[3]-self.p.collateral_bar*self.c0.spot*abs(r.x.sum())
        neutral = int((abs(abs(sol['closed_eigenvalues'])-1)<2.e-7).sum())
        info = dict(index=self.index,case=list(CASES[self.index]),branches=len(self.signs),
                    steady=self.core.stationary_check(sol),linear=sol['linear_equation_max_residual'],
                    portfolio_success=bool(r.success),portfolio_error=float(abs(diff).max()),
                    margin=float(slack),variance=float(spot@spot),holdings=sol['holdings'].tolist(),
                    neutral=neutral,condition=float(sol['graph_condition_number']))
        require(info['linear']<PLAN['linear_gate'] and info['steady']<PLAN['center_gate']
                and neutral==3 and info['portfolio_error']<PLAN['price_gate'] and slack>0.,
                'Local equilibrium gates '+str(info))
        return sol,info


def center(m,h):
    x = m.center.copy()
    x[m.hslice] = h[:2]
    return x


def evaluate(m,sol,x):
    h = sol['holdings']
    u = center(m,h)+m.scale*x
    y = m.positive_anchor*np.exp(sol['policy']@x)
    z = m.recover(u[None],y[None],h[None])
    return u[None],z


def screens(m,sol):
    """Re-evaluate every current state direction, including the financial FOCs."""
    step = 1.e-25
    fields,checks = [],[]
    for x in 1j*step*np.eye(m.ns):
        now,z = evaluate(m,sol,x)
        later,child = evaluate(m,sol,sol['transition']@x)
        f = {k:v[:,None] for k,v in child.items()}
        raw = m.conditions(now,z,f,False,np.ones(1))
        nxt = m.prob@m.successors(now,z)[0]
        checks.append(max(abs(raw.imag/step).max(),abs((nxt-later[0]).imag/step/m.scale).max()))
        fields.append(observe(m,z)[0].imag/step)
    g = np.array(fields).T
    x,z = evaluate(m,sol,np.zeros(m.ns))
    one = m.successors(x,z)[0]
    support = (one-center(m,sol['holdings']))/m.scale
    shock_error = float(abs(support-m.signs@m.shock.T).max())
    # Full discrete one-step covariance, independently of the diagonal formula.
    price = support@g[5]*m.c0.spot
    c = support@sol['policy'][7:11].T
    cov = -(m.prob*price)@c*np.array(m.p.gamma)
    err = float(abs(cov-m.covariance(sol)[2]).max())
    q = np.asarray(m.shares)@g[:3]
    fwd = g[5]@sol['transition']
    require(max(checks)<PLAN['linear_gate'] and shock_error<PLAN['branches_gate']
            and err<PLAN['mean_gate'] and np.max(abs(q-g[4]))<1.e-11
            and np.max(abs(fwd-g[6]))<1.e-10,'Transition, adding up and no first-order premium')
    return g,dict(original=float(max(checks)),support=shock_error,covariance=err)


def solve(index,out):
    m = Local(index)
    sol,info = m.select()
    g,tests = screens(m,sol)
    file = out/f'p{index:02}.npz'
    with file.open('xb') as f:
        np.savez_compressed(f,G=sol['policy'],T=sol['transition'],W=m.shock,M=g,h=sol['holdings'],
                            names=np.array(OBS),signs=m.signs)
    record = dict(**info,**tests,sha256_lf=fingerprints(FILES),artifact=digest(file))
    write_json(file.with_suffix('.json'),record)
    return record


def load(folder,index):
    file = folder/f'p{index:02}.npz'
    info = read(file.with_suffix('.json'))
    require(info['sha256_lf']==fingerprints(FILES) and info['artifact']==digest(file)
            and info['case']==list(CASES[index]) and info['index']==index,'Local artifact')
    with np.load(file,allow_pickle=False) as z:
        data = dict(z)
    require(list(data['names'])==OBS and all(np.isfinite(v).all() for k,v in data.items()
            if k!='names'),'Finite response')
    return info,data


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--resume',action='store_true')
    p.add_argument('--indices',type=int,nargs='+',choices=range(len(CASES)),default=range(len(CASES)))
    args = p.parse_args()
    if not args.resume:
        private_directory(args.out)
    for index in args.indices:
        if args.resume and (args.out/f'p{index:02}.json').is_file():
            rec,_ = load(args.out,index)
        else:
            rec = solve(index,args.out)
        print(index,rec['case'],rec['branches'],rec['linear'],rec['portfolio_error'],rec['original'],flush=True)

