"""#509. Physical output and usable active slots on #441's three production routes."""
from pathlib import Path

import numpy as np

from . import live_arrival_report as arrival
from .record import read, require

FILES = list(dict.fromkeys([*arrival.FILES,arrival.s.OUT,Path(__file__).resolve()]))
ROUTES = ('sc','mica','salt')
EPS, STATE = 1.e-8, 1.e-11
BLOCK = 128


def check(actual,expected,what,tol=STATE):
    a,b = np.asarray(actual),np.asarray(expected)
    require(a.shape==b.shape and np.isfinite(a).all() and np.isfinite(b).all()
            and np.max(np.abs(a-b))<=tol,what)


def inputs(x,v):
    x,v = np.asarray(x),np.asarray(v)
    require(x.ndim==2 and x.shape[1]==27 and len(x)>0 and v.shape==(len(x),32)
            and np.isrealobj(x) and np.isrealobj(v) and np.isfinite(x).all() and np.isfinite(v).all(),
            'Nonempty real states (N,27) and controls (N,32)')
    return x,v


def extract(t,x,v):
    """Reconstruct toll lots and post-constraint own dispatch before checking model totals."""
    m,p = t.m,t.m.p
    require(not t.extra and m.link==0. and 0<m.e<1 and 0<m.tau<1 and 0<m.late<1
            and 0<p.inventory_survival<=1 and min(m.A,m.usable,m.c0.commitment,m.c0.q,m.kR)>0.,
            'Common three-route production technology')
    for k in ('shares','mix','slopes'):
        a = np.asarray(getattr(m,k))
        require(a.shape==(3,) and np.isfinite(a).all() and min(a)>0.,'Positive route parameters')
    check(m.shares.sum(),1.,'Total route shares')
    check(m.mix.sum(),1.,'Total toll mix')
    check(m.expo,np.ones(3),'Common material exposure')
    z = t.allocation(x,v)
    y = m.positive_anchor*np.exp(v[:,:24])
    Q,C,hours = y[:,0],y[:,2],y[:,19:22]
    K = x[:,6]+x[:,9:11]@p.ramp_weights
    require(min(Q.min(),C.min(),x[:,19].min(),hours.min(),(K[:,None]-hours).min())>0.,
            'Positive dated output, orders and sub-capacity hours')
    nu = p.inventory_survival
    due = (1.-m.late)*C+m.late*x[:,5]
    early,fresh = m.e*due/nu,(1.-m.e)*x[:,19]
    T = m.tau*(early+fresh)
    require(min(early.min(),fresh.min(),(Q-early-fresh).min())>0.,'Positive protected and unassigned lots')
    deduct = m.tau*m.c0.commitment*(1.-m.e+m.e/nu)/m.c0.q
    reserved = deduct*m.mix
    other = m.shares-reserved
    require(min(other)>0.,'Positive non-dedicated shares')
    check(m.ded,deduct,'Dedicated share uses protected survival')
    check(m.other,other,'Self-operated shares')
    slots = hours*other
    toll = T[:,None]*m.mix
    capacity = hours*m.shares*m.usable

    # Own tonnes solve common marginal pricing with only the two ore wedges
    # and the three own-cell multipliers. Toll rents do not enter these rates.
    dual = v[:,26:32]*m.c0.spot
    wedge = dual[:,:3].copy()
    wedge[:,:2] += m.kR*v[:,22:24]
    r0 = m.c0.q/m.A
    weights = slots/m.slopes
    common = (Q-T-r0*slots.sum(1)+(weights*wedge).sum(1))/weights.sum(1)
    rate = r0+(common[:,None]-wedge)/m.slopes
    owned = rate*slots
    q = owned+toll
    slack = np.column_stack((m.usable*slots-owned,m.usable*hours*reserved-toll))
    require(min(owned.min(),toll.min())>0. and slack.min()>=-EPS and dual.min()>=-EPS and
            np.max(abs(slack*dual))<=EPS and np.max(abs(np.minimum(slack,dual)))<=EPS,
            'Six separate production cell limits and complementary rents')

    def lines(name):
        return np.column_stack([z[name+'_'+k] for k in ROUTES])
    for name,value in [('q',Q),('c',C),('due_next',due),('batch_new',fresh+early),
                       ('client',m.tau*early),('earmarked',(1.-m.tau)*early),
                       ('toll',T),('own',Q-T),('active',hours@m.shares),
                       ('raw_rate',rate),('space',slack),('mult',dual)]:
        check(z[name],value,'Route ledger '+name)
    check(lines('a'),hours,'Enabled hours')
    check(lines('feed'),capacity,'Active usable route capacity')
    check(lines('toll'),toll,'Fixed toll allocation')
    check(lines('q'),q,'Own plus toll route output')
    check(q.sum(1),Q,'Physical production across all three routes')
    check(owned.sum(1),Q-T,'Total own production')
    check(toll.sum(1),T,'Total toll production')
    check(capacity.sum(1),m.usable*z['active'],'Usable activated capacity')
    check(capacity-q,slack[:,:3]+slack[:,3:],'Combined line headroom')
    return dict(q=q,capacity=capacity,owned=owned,toll=toll),z


def levels(t,x,v):
    """Four N by 3 arrays, in spodumene, mica, salt order. No annualization."""
    x,v = inputs(x,v)
    return extract(t,x,v)[0]


def changes(t,x_parent,u_parent,x_child,u_child):
    """N by 8 by 2. Child minus parent log(sc/mica) for total output and usable active slots."""
    x,v = inputs(x_parent,u_parent)
    y,u = inputs(x_child,u_child)
    require(len(y)==8*len(x),'Exactly eight ordered physical successors per parent')
    out = np.empty((len(x),8,2))
    for start in range(0,len(x),BLOCK):
        stop = min(start+BLOCK,len(x))
        descendants = slice(8*start,8*stop)
        origin,z = extract(t,x[start:stop],v[start:stop])
        expected = t.m.successors(x[start:stop],z)
        require(expected.shape==(stop-start,16,27),'Original collateral twins')
        check(y[descendants],expected[:,1::2].reshape(-1,27),'Saved #441 parent-child order')
        child = levels(t,y[descendants],u[descendants])
        for j,key in enumerate(('q','capacity')):
            before,after = origin[key],child[key]
            old = np.log(before[:,0])-np.log(before[:,1])
            new = np.log(after[:,0])-np.log(after[:,1])
            out[start:stop,:,j] = new.reshape(-1,8)-old[:,None]
    require(np.isfinite(out).all(),'Finite route changes')
    return out


def controls(study,version):
    """Read-only cross-check against published #441 depth-five witnesses, layers zero and one."""
    engine = arrival.s
    cert = arrival.validate(read(engine.OUT))
    maximum = 0.
    parents = 0
    for case in cert['cases']:
        if case['depth']!=5:
            continue
        ix,mode = case['ix'],case['mode']
        t = engine.system(study,ix,mode,version)
        folder = engine.folder(study/'实据校核_20261225'/'提前兑现A',ix,mode,5)
        note,x,u = engine.read_solution(t,folder,5)
        require(case['passed'] and note['artifact']==case['artifact'],'Certified five-period tree')
        # Compute output by the submitted per-route totals and capacity by the
        # activation control difference, where constant shares and usability cancel.
        def ratios(state,control):
            z = t.allocation(state,control)
            return np.column_stack([np.log(z['q_sc']/z['q_mica']),control[:,19]-control[:,20]])
        for j in (0,1):
            result = changes(t,x[j],u[j],x[j+1],u[j+1])
            reference = (ratios(x[j+1],u[j+1]).reshape(-1,8,2)
                         -ratios(x[j],u[j])[:,None,:])
            check(result,reference,'Independent route log changes')
            maximum = max(maximum,float(np.max(abs(result-reference))))
            parents += len(result)
    require(parents==36,'Four trees, nine parents each')
    return dict(parents=parents,branches=8*parents,max_error=maximum)
