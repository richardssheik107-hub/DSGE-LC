"""Independent #605 leaf replay with a floor on the seller's free-stock control."""
from pathlib import Path

import numpy as np

from . import delivery_leaf_fast as fast, dispatch_leaf as base
from .record import require


credit, production, accounts, peak = base.credit, base.production, base.accounts, base.peak
FILES = list(dict.fromkeys([*base.FILES, *fast.FILES, Path(__file__).resolve()]))
GUARD_CHECKS = ('leaf_inventory', 'leaf_target', 'leaf_fixed', 'leaf_raw', 'leaf_scaled', 'leaf_match')


def _holdings(m, x, v):
    """Reconstruct the stock and its safeguarded portion from the controls."""
    I = m.positive_anchor[17]*np.exp(v[:,17])-m.qref
    C = m.positive_anchor[2]*np.exp(v[:,2])
    due = (1.-m.late)*C+m.late*x[:,5]
    B = m.guard_rho*(1.-m.tau)*(1.-m.e)*due/m.loss
    return I, B


def _row(t):
    return 3+list(t.fixed).index(17)


def leaf(t, x, v, z):
    """Replay the original leaf rows with I-B as the stock complement."""
    m = t.m
    require(t.closure == 'worker' and m.npositive == 24 and t.nu == 32
            and np.array_equal(t.fixed,np.delete(np.arange(26),[3,4,7]))
            and 3+list(t.fixed).index(9) == 9, 'Worker control order')
    require(x.shape == (len(v),27) and v.shape == (len(x),32) and len(x) > 0
            and all(np.isrealobj(u) and np.isfinite(u).all() for u in (x,v))
            and np.isfinite(m.guard_rho) and m.guard_rho >= 0., 'Finite real guarded terminal controls')
    y = m.positive_anchor*np.exp(v[:,:24])
    dual = v[:,26:]*m.c0.spot
    h = production.target(t,x,y[:,4])
    q = y[:,0]
    target_q = m.positive_anchor[0]*np.exp(h[:,0])
    target_a = m.positive_anchor[19:22]*np.exp(h[:,19:22])
    actual = production.marginal(m,x,y,q,y[:,19:22],dual)
    goal = production.marginal(m,x,y,target_q,target_a,np.zeros_like(dual))
    curvature = m.k+m.p.adjustment_q*(1.+m.p.beta)
    qerr = (actual['mc']+actual['credit']+curvature*q)-(goal['mc']+goal['credit']+curvature*target_q)
    aerr = actual['entry']-goal['entry']
    desired = np.column_stack((h,np.broadcast_to(t.h[:2],(len(x),2))))
    delta = v[:,:26]-desired
    delta[:,0] = qerr/m.c0.spot
    delta[:,19:22] = aerr/m.marginal_scale
    delta[:,9],errors = credit.terminal(m,z,h[:,9],accounts.capacity(m,x,z))

    I, B = _holdings(m,x,v)
    room = I-B
    gap = delta[:,17].copy()
    delta[:,17] = np.minimum(gap,room/m.qref)
    edge,surplus = credit.stock.projected(h[:,17],m.positive_anchor[17],m.qref+B)

    # Rebuild the full report so every maximum containing this row uses
    # the guarded residual. The remaining physical and resource checks are #605's.
    raw = t.residual(x,v,scaled=False)
    scaled = t.residual(x,v,scaled=True)
    ledger = accounts.detail(t,x,z)
    clear,resource = base._static(m,x,y,z,ledger)
    units = np.array([1.,m.c0.wage,m.c0.output])
    slots = m.c0.q*np.r_[m.shares-m.ded*m.mix,m.ded*m.mix]
    cells = np.minimum(actual['gap']/slots,dual/m.c0.spot)
    fixed = delta[:,t.fixed]
    reported = np.column_stack((clear,fixed,cells))
    normalized = reported.copy()
    normalized[:,:3] /= units
    errors.update(leaf_inventory=peak(credit.stock.validity(room,gap),z['inv']-I),
                  leaf_target=peak(room-surplus,v[:,17]-np.maximum(h[:,17],edge)),
                  leaf_holdings=peak(z['h']-t.h),leaf_fixed=peak(fixed),
                  leaf_row=peak(raw[:,9]-delta[:,9],scaled[:,9]-delta[:,9]),
                  leaf_raw=peak(raw,reported),leaf_scaled=peak(scaled,normalized),
                  leaf_match=peak(raw-reported,scaled-normalized),
                  leaf_quantity=peak(qerr),leaf_quantity_scaled=peak(delta[:,0]),
                  leaf_activity=peak(aerr),leaf_activity_scaled=peak(delta[:,19:22]),
                  leaf_balance=peak(actual['bill'],goal['bill']),
                  leaf_fee=peak(z['fee']-actual['gross'],z['fee']-m.share*z['U']-actual['net']),
                  leaf_cells=credit.stock.validity(actual['gap'],dual),
                  leaf_resources=peak(resource,clear[:,2],ledger['acc']))
    return errors


def fast_leaf(t, x, v):
    """Apply the same guarded row to the old fast scaled leaf."""
    out = fast.leaf(t,x,v)
    I, B = _holdings(t.m,x,v)
    candidate = (I-B)/t.m.qref
    j = _row(t)
    old = out[:,j]
    out[:,j] = np.where(candidate.real < old.real,candidate,old)
    return out
