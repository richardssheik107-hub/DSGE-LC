"""Finite self-financing deviation by I at the candidate posted prices."""
from dataclasses import replace
from pathlib import Path

import numpy as np

from model.dsge.economy import budgets
from model.dsge.state import Choice,State,next_state
from model.dsge.shocks import kernel
from .record import HERE,read,require

SCOPE=HERE/'depth_solve_witness_scope.json'
PLAN=read(SCOPE)
FILES=[SCOPE,Path(__file__).resolve()]


def reconstruct(cls,record):
    return cls(**{k:np.array(v) if isinstance(v,list) else v for k,v in record.items()})


def deviation(p,st,c,future,d):
    require(c.inventory==0. and st.inventory_prev>0 and 0<d<=p.inventory_survival*st.inventory_prev,
            'Divert a portion of available inventory')
    F=c.forward
    alpha=p.inventory_survival
    quantity=alpha*d
    q=1/c.gross_rate
    H=c.spot+p.storage_linear-alpha*q*F
    fee=p.storage_quadratic*d*d/2
    gain=-H*d-fee
    trial=replace(c,inventory=d,consumption=c.consumption.copy(),
                  next_bonds=c.next_bonds.copy(),positions=c.positions.copy())
    trial.consumption[1]+=gain
    trial.next_bonds[1]-=quantity*F
    trial.positions[0]-=quantity
    debt=trial.next_bonds[1]-p.debt_floors[1]
    require(debt>0 and trial.consumption[1]>0,'Financing or current consumption')
    current=abs(budgets(st,trial,p)[1]-budgets(st,c,p)[1])
    consume=trial.consumption[1]-c.consumption[1]
    payoff=second=0.
    require(len(future)==16,'All branches')
    for (_,eps),n in zip(kernel(p),future,strict=True):
        base=next_state(st,c,eps,p)
        alt=next_state(st,trial,eps,p)
        error=budgets(alt,n,p)[1]-budgets(base,n,p)[1]
        second=max(second,abs(error))
        cash=quantity*n.spot-quantity*(n.spot-F)-quantity*F
        payoff=max(payoff,abs(cash))
    require(max(current,second,payoff,abs(consume-gain))<PLAN['precision'],'Budget identity')
    return dict(quantity=d,locked=H,gain=gain,gain_fraction=gain/c.consumption[1],
                improves=bool(gain>PLAN['precision']),slack=debt,
                error_now=current,error_future=second,payoff=payoff)


def witness(record,p):
    h=record['current']
    st=reconstruct(State,h['state'])
    c=reconstruct(Choice,h['choice'])
    future=[reconstruct(Choice,record['first'][str(i)]['choice']) for i in range(16)]
    amount=PLAN['retain_fraction_of_available']*p.inventory_survival*st.inventory_prev
    case=deviation(p,st,c,future,amount)
    error=abs(h['E24']-case['locked']-p.inventory_survival*(c.forward*h['e35']-h['e22']))
    require(error<PLAN['precision'],'E22/E35')
    return {k:float(v) if k!='improves' else v for k,v in case.items()}
