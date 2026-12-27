"""#609. Seller's close-of-month cover for next month's own unpaid lot."""
from contextlib import contextmanager
from functools import partial
from pathlib import Path
from types import SimpleNamespace
import numpy as np

from . import (dispatch_model as model, dispatch_guard_leaf as edge, live_tree, delivery_leaf_check)
from .record import ROOT, read, require

REG = ROOT/'references/lc_evidence_dispatch_guard_20261227.json'
PLAN = read(REG)
FILES = list(dict.fromkeys([*model.FILES,*edge.FILES,*delivery_leaf_check.FILES,
                           REG,Path(__file__).resolve()]))


def cover(m, due):
    return m.guard_rho*(1.-m.tau)*(1.-m.e)*due/m.loss


def leaf_slack(m,x,v):
    inventory = m.positive_anchor[17]*np.exp(v[:,17])-m.qref
    order = m.positive_anchor[2]*np.exp(v[:,2])
    due = (1.-m.late)*order+m.late*x[:,5]
    return (inventory-cover(m,due))/m.qref


@contextmanager
def installed(t, arm, fraction=1.):
    require(arm in PLAN['arms'] and fraction in (1.,.5) and 'guard_rho' not in vars(t.m),
            'One registered seller rule')
    source,rho = PLAN['arms'][arm]
    m = t.m
    primary,terminal = t.equations,t.residual
    with model.installed(t,source):
        try:
            m.guard_rho = rho*fraction
            def guard_equations(x,z,future,scaled):
                # The existing floor returns min(I/qref,G/pref). Since B>0
                # its replacement is the minimum of this row and (I-B)/qref.
                # Both raw and normalized calls select on normalized units.
                response = primary(x,z,future,scaled)
                q = z['inv']-cover(m,z['due_next'])
                previous = response if scaled else primary(x,z,future,True)
                qty = q/m.qref
                response[:,19] = np.where(qty.real<previous[:,19].real,
                                          qty if scaled else q,response[:,19])
                return response
            def guard_residual(x,v,child=None,scaled=True):
                out = terminal(x,v,child,scaled)
                if child is None:
                    old,slack = out[:,t.place],leaf_slack(m,x,v)
                    out[:,t.place] = np.where(slack.real<old.real,slack,old)
                return out
            t.equations,t.residual = guard_equations,guard_residual
            yield t
        finally:
            t.equations,t.residual = primary,terminal
            vars(m).pop('guard_rho',None)


@contextmanager
def accelerated(t):
    require('block' not in vars(t) and type(t).block is live_tree.Tree.block,
            'Only canonical real and complex blocks')
    old = t.block
    fast = SimpleNamespace(ns=t.ns,nu=t.nu,residual=partial(edge.fast_leaf,t))
    counts = dict(parents=0,blocks=0,checked=0)
    def choose(x,v,child):
        if child is not None:
            counts['parents'] += 1
            return old(x,v,child)
        response = live_tree.Tree.block(fast,x,v,None)
        if counts['blocks']%128==0 or len(x)<84:
            delivery_leaf_check.same(response,old(x,v,None))
            counts['checked'] += 1
        counts['blocks'] += 1
        return response
    try:
        t.block = choose
        yield counts
    finally:
        del t.block
        require(t.block==old,'No fast path in final replay')
