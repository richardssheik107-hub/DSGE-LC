"""Paired steady ownership centers on a common financing direction, with no path inputs."""
import argparse
from copy import copy
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.optimize import least_squares

from model.dsge.steady_state import stationary_queues

from . import wealth_tail_center as prior
from .record import close, require

FILES = [*prior.FILES,Path(__file__).resolve()]
PLAN = dict(move=[2,-1,-1,0],fraction=.5,sides=dict(borrow=1,save=-1),
            versions=['split','pool'],order=6,
            purpose='Equal industrial and downstream principal against the worker. Both '
                    'directions leave the financial sector and total debt unchanged.')


def shift_vector(consumption,beta):
    require(0<beta<1 and min(consumption)>0,'Interior steady consumption')
    return PLAN['fraction']*consumption[1]/(1-beta)*np.asarray(PLAN['move'],dtype=float)


def stationary(m,target):
    """Re-solve wages, real controls and budgets. No primitives are recomputed."""
    p = m.p
    initial = m.positive_anchor.copy()
    initial[7:11] += (1-p.beta)*(target-m.s0.bonds)

    def trial(v,details=False):
        y = initial*np.exp(v)
        k,bld,ramp = stationary_queues(y[1],p)
        x = np.r_[np.zeros(4),y[0],y[2],k,bld,ramp,target[:3],0.,0.,y[4],
                  y[0],y[17]-m.qref,y[2],y[19]][None,:]
        z = m.recover(x,y[None],np.zeros((1,3)))
        if details:
            return x[0],y,{k:t[0] for k,t in z.items()}
        future = {k:t[:,None] for k,t in z.items()}
        eq = m.conditions(x,z,future,False,np.ones(1))
        return np.r_[eq,z['next_bonds'][0,:3]-target[:3]]

    fit = least_squares(trial,np.zeros(20),jac='cs',xtol=1.e-13,gtol=1.e-13,ftol=1.e-13)
    require(fit.success and np.max(abs(fit.fun))<1.e-11,'Steady equalities')
    x,y,z = trial(fit.x,True)
    close(y[18],m.pref,1.e-13)
    close(y[5],y[4],1.e-13)
    close(y[6],p.beta,1.e-13)
    require(min(y)>0 and min(z['hurry'],z['inv'],z['ds'],z['capacity']-z['active'])>0,
            'Regime')
    m.s0 = replace(m.s0,q_prev=x[4],commitment_prev=x[5],mature=x[6],construction=x[7:9],
                   ramp=x[9:11],bonds=target,old_forward=x[16],inventory_prev=x[18])
    m.c0 = replace(m.c0,q=y[0],investment=y[1],commitment=y[2],wage=y[3],spot=y[4],
                   forward=y[5],consumption=y[7:11],wm=y[11],wb=y[12:14],wz=y[14:16],
                   next_bonds=target.copy(),flexible=z['ds'],inventory=z['inv'],labor_w=z['nw'],
                   labor_d=z['nd'],labor_0=z['n0'],price_0=z['p0'],price_b=z['pb'],
                   output_0=z['y0'],output_b=z['yb'],output=z['output'])
    m.anchor = dict(m.anchor,state=m.s0,choice=m.c0)
    m.anchor_check = dict(peak=float(max(abs(fit.fun))),steady_spot=float(y[4]))
    m.center,m.positive_anchor,m.A,m.K = x,y,y[19],z['capacity']
    # The pool addon is normally zero at the original anchor. New steady
    # toll receipts need not vanish. Store the baseline cashflow difference.
    if 'seg_fee' in z:
        payment = z['toll']*z['seg_fee']
        m.offset = np.array([z['dispatch_cost']-payment,payment])
    return m


def reference(version,side):
    """Change the deterministic Taylor expansion point, never the inherited state."""
    require(version in PLAN['versions'] and side in PLAN['sides'],'Chart')
    m = prior.reference(version)
    move = PLAN['sides'][side]*shift_vector(m.c0.consumption,m.p.beta)
    target = m.s0.bonds+move
    close(float(sum(target)),0.,1.e-14)
    require(min(target[:3]-m.p.debt_floors)>0,'Interior ownership')
    return stationary(m,target)


def pool_terms(eng):
    """Center the base transition before adding the exact dedicated-line transfer.

    The inherited code checks zero constant terms *before* adding pool fees.
    Use temporary C_i + offset_i*(1+y_i) only inside that baseline accounting
    step and immediately add the same polynomial divided by the bond price
    back to the full budget. Relative consumption and SDF are unchanged.
    """
    previous = eng.state_terms
    def terms(m,n,price_only=False):
        a = copy(m)
        a.positive_anchor = m.positive_anchor.copy()
        a.positive_anchor[8:10] += m.offset
        ctx = previous(a,n)
        y = eng.coefs(m.real,n)
        discount = 1/(m.positive_anchor[6]*(1+y[6]))
        for i,c in enumerate(m.offset):
            amount = c*(1+y[8+i])*discount
            value = ctx['nxt'][11+i]+amount/m.widths[12+i]
            require(abs(value.v[0])<1.e-10,'Reassembled pool transition')
            value.v[0] = 0.
            ctx['nxt'][11+i] = value
            ctx['static'][2] += amount
        return ctx
    eng.state_terms = terms


def engine(version,side):
    runs = prior.runs
    eng = runs.dp.rd.engine(version) if version=='split' else runs.dr.pool.cp.engine()
    eng.sr = SimpleNamespace(Starts=lambda _:reference(version,side))
    eng.CASE = dict(eng.CASE,atlas=PLAN,side=side)
    if version=='pool':
        pool_terms(eng)
    eng.FILES = FILES
    return eng


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--name',choices=PLAN['versions'],required=True)
    cli.add_argument('--side',choices=PLAN['sides'],required=True)
    cli.add_argument('--out',type=Path,required=True)
    cli.add_argument('--resume',action='store_true')
    a = cli.parse_args()
    engine(a.name,a.side).solve(a.out,PLAN['order'],a.resume)
