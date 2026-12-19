"""Independent scalar evaluations, Euler and envelope arithmetic, finite support checks."""
from copy import copy
from decimal import Decimal, localcontext
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.spatial import ConvexHull

from model.dsge.state import next_state
from . import carry_suffix as ct
from .disk import frozen, margins
from .record import HERE, check_hashes, digest, read, require

SCOPE=HERE/'suffix_stress_scope.json'
PLAN=read(SCOPE)
au=ct.st.au
rp=au.rp
nodes=rp.policy.fit.nodes
rational=rp.policy.fit.rational
FILES=list(dict.fromkeys([*ct.FILES,au.OUT,SCOPE,Path(__file__).resolve()]))
COORDS=('omega','cost','start_price','Q_old','C_old','effective','build1','build2',
        'ramp1','ramp2','bond_W','settled_I','settled_D')
I_EULER=rp.E35[1]
ENV=('E14.mature_envelope','E14.ramp_envelope_0','E14.ramp_envelope_1',
     'E15.construction_envelope_0','E15.construction_envelope_1')


def dec(x):
    return Decimal.from_float(float(x))


def price_data(p,x,c,future):
    """Separate the E35.I mass discrepancy in each envelope by identity.

    The discrepancy d = L - E[M V] has two terms d = (q-EM) E[M V]/EM
    + L - q E[M V]/EM. Nothing is fed back to the policy.
    """
    require(len(future)==16 and c.capacity_multiplier==0 and c.debt_multipliers[1]==0 and
            p.nu_q==2 and p.gamma[1]==2 and len(c.wz)==len(c.wb)==2,'Interior branch')
    with localcontext() as context:
        context.prec=PLAN['digits']
        beta=dec(p.beta)
        q=1/dec(c.gross_rate)
        ci=dec(c.consumption[1])
        sdf=[beta*(ci/dec(z.consumption[1]))**2 for z in future]
        em=sum(sdf)/16
        k=dec(x.mature)+sum(dec(a)*dec(b) for a,b in zip(x.ramp,p.ramp_weights,strict=True))
        rent=dec(p.alpha_q)*2/3*(dec(c.q)/k)**3
        lhs=[dec(c.wm)-rent]+[dec(y)-dec(a)*rent for y,a in zip(c.wz,p.ramp_weights,strict=True)]
        lhs.extend(dec(y)+dec(p.congestion)*dec(c.investment) for y in c.wb)
        weighted=[]
        for z,m in zip(future,sdf,strict=True):
            cont=[(1-dec(p.depreciation))*dec(v) for v in (z.wm,z.wz[1],z.wm)]
            cont.extend((dec(z.wz[0]),dec(z.wb[0])))
            weighted.append([m*f for f in cont])
        terms=[]
        for key,left,values in zip(ENV,lhs,zip(*weighted),strict=True):
            val=sum(values)/16
            total=left-val
            mass=(q-em)*val/em
            rest=left-q*val/em
            require(abs(total-rest-mass)<Decimal('1e-52'),'Accounting identity')
            terms.append(dict(key=key,total=float(total),mass=float(mass),rest=float(rest)))
        return float(q-em),list(map(float,sdf)),terms


def scalar(m,state):
    """Use LocalProjection.audit, bypassing paired vector evaluation of collateral signs."""
    rule=copy(m)
    trace=[]
    coords=[]
    def evaluate(z,only_price=False):
        if not only_price:
            coords.append(z[0].copy())
        return m.evaluate(z,only_price)
    def controls(flat,states):
        x=np.atleast_2d(states)
        require(flat is None and x.shape==(1,17),'Single state required')
        levels,positions,error=rule.adjusted(x)
        data=rule.recover(x,levels,positions)
        trace.append((x[0].copy(),frozen.unpack(rule,data,0),float(np.max(abs(error)))))
        return data
    rule.evaluate=evaluate
    rule.controls=controls
    raw=rule.audit(None,state,PLAN['raw'])
    errors=raw['residuals']
    require(len(trace)==len(coords)==17 and not raw['domain_errors'] and
            len(errors)==431 and raw['branch_count']==16 and np.all(m.prob==1/16),'Scalar audit')
    current=trace[0][1]
    future=[r[1] for r in trace[1:]]
    err=max(e for _,_,e in trace)
    slack=margins(state,current,raw,m.p)
    passed=bool(raw['passed'] and min(slack.values())>0 and err<=PLAN['settlement'])
    z=np.array(coords)
    levels=1+rational.evaluate_table(z,m.tables[0],7)[:,rational.OWNERS]
    require(np.min(levels)>0,'Positive projection denominators')
    gap,sdf,terms=price_data(m.p,state,current,future)
    decimal=max([abs(errors[I_EULER]-gap)]+[abs(t['total']-errors[t['key']]) for t in terms])
    require(decimal<=PLAN['decimal_match'],'Decimal check')
    branch=[]
    for j,(x,c,e) in enumerate(trace):
        nxt=state if not j else next_state(state,current,m.eps[j-1],m.p)
        require(np.max(abs(x-m.pack_state(nxt)))<1e-13,'Branch order and next controls')
        net=nxt.bonds[3]+nxt.old_positions[2]*(c.spot-nxt.old_forward)
        available=nxt.mature+np.dot(nxt.ramp,m.p.ramp_weights)+m.p.inventory_survival*nxt.inventory_prev
        cap=available-m.p.inventory_survival*nxt.inventory_prev
        collateral=c.next_bonds[3]/c.gross_rate-m.p.collateral_bar*np.exp(nxt.z[3])*c.spot*abs(c.positions[2])
        vals=dict(capacity=cap-c.q,delivery=available-nxt.commitment_prev,wealth=net,
            debt=min(c.next_bonds[:3]-m.p.debt_floors),collateral=collateral,min_c=min(c.consumption),
            cI=c.consumption[1],denom_min=min(levels[j]),denom_prod=np.prod(levels[j]),J=c.investment)
        require(c.inventory==0 and min(vals.values())>0,'Branch inequality failure')
        branch.append(dict(child=j-1,sdf_I=sdf[j-1] if j else None,settlement=e,**vals))
    stats=dict(passed=passed,raw=raw['max_abs_residual'],worst=max(errors,key=lambda k:abs(errors[k])),
               e35=errors[I_EULER],decimal=gap,decimal_error=decimal,settlement=err,
               stock_gap=slack['inventory_gap'],cI=current.consumption[1],
               future_cI_min=min(b['cI']for b in branch[1:]),cI_rel=current.consumption[1]/m.c0.consumption[1],
               abs_euler_slope=2*np.mean(sdf)/current.consumption[1])
    return stats,errors,branch,terms,trace,z[:,:-1]


def development(base,root,info):
    """Coordinates actually used by the offline derivative operator. Skip pure probes."""
    cache=base/'结构检验与参数恢复/切换配点'
    prior=read(nodes.prev.RECEIPT)['freeze']['cache']
    data=[]
    for folder,expected,source in [(cache,prior,nodes.sn.FILES),(root/'开发网格',info['nodes'],nodes.FILES)]:
        require(digest(folder/'index.json')==expected,'Fitting cache index')
        meta=read(folder/'index.json')
        check_hashes(meta,source)
        for name,sha in meta['files'].items():
            require(digest(folder/name)==sha,'Fitting cache block')
            with np.load(folder/name,allow_pickle=False) as z:
                data.append(z['arr_3'])
    block=np.vstack(data)
    require(block.shape==(12840,9,14) and np.all(block[:,:,-1]==1.) and
            np.all(np.isfinite(block)),'Development coordinates')
    return block[:,:,:-1].copy()


def projection(nodes,points):
    """A positive projected half-space gap is sufficient for convex separation.

    Each normal is unit length in the policy's own reduced coordinates. Check
    the claimed maximizing support planes directly against the source array.
    """
    n,k=points.shape
    require(nodes.shape[1]==k and k>=2 and n>0,'Geometry dimensions')
    low,high=nodes.min(0),nodes.max(0)
    single=np.maximum(low-points,points-high)
    best=np.full(n,-np.inf)
    planes=np.zeros((n,k))
    pairs=np.zeros((n,2),dtype=int)
    for i,j in combinations(range(k),2):
        hull=ConvexHull(nodes[:,[i,j]])
        normals=hull.equations[:,:2]
        scores=points[:,i,None]*normals[:,0]+points[:,j,None]*normals[:,1]+hull.equations[:,2]
        row=np.argmax(scores,axis=1)
        cand=scores[np.arange(n),row]
        improve=cand>best
        best[improve]=cand[improve]
        planes[improve]=0.
        planes[improve,i]=normals[row[improve],0]
        planes[improve,j]=normals[row[improve],1]
        pairs[improve]=[i,j]
    unique,rev=np.unique(planes,axis=0,return_inverse=True)
    checked=np.array([np.max(nodes@plane)for plane in unique])
    direct=(points*planes).sum(1)-checked[rev.reshape(-1)]
    require(np.max(abs(best-direct))<1e-10 and np.max(abs(np.linalg.norm(planes,axis=1)-1))<1e-12,
            'Support witness')
    return [dict(axis_gap=float(single[h].max()),axis=int(single[h].argmax()),pair_gap=float(direct[h]),
                 pair1=int(i),pair2=int(j),a=float(planes[h,i]),b=float(planes[h,j]),
                 bound=float(checked[rev.reshape(-1)[h]]))for h,(i,j)in enumerate(pairs)]


def separator(nodes,pt):
    """Search for a separating plane on the reduced state space, recompute its support.

    The finite cutting-plane LP is only a search device. Failure to produce
    a strictly positive direct comparison does not certify membership.
    """
    import warnings
    from scipy.optimize import OptimizeWarning,linprog
    d=len(pt)
    rows=set()
    for method in (np.argmax,np.argmin):
        rows.update(method(nodes,axis=0))
    for _ in range(64):
        # min t with (z_i-x)'u <= t for all previously sampled i; |u_j|<=1.
        active=sorted(rows)
        with warnings.catch_warnings():
            warnings.filterwarnings('ignore',message=r'Unrecognized options detected.*threads.*',category=OptimizeWarning)
            result=linprog(np.r_[np.zeros(d),1.],
                A_ub=np.column_stack((nodes[active]-pt,-np.ones(len(active)))),
                b_ub=np.zeros(len(active)),bounds=[(-1.,1.)]*d+[(None,None)],
                method='highs-ds',options={'threads':1,'parallel':False})
        if not result.success or -result.fun<=PLAN['support_guard']:
            return None
        w=result.x[:-1]
        w=w/np.linalg.norm(w)
        z=nodes@w
        j=int(z.argmax())
        if pt@w-z[j]>PLAN['support_guard']:
            return w
        if j in rows:
            return None
        rows.add(j)
    return None


def screen(nodes,points):
    """Test every scalar current. Reuse verified planes on its 16 children."""
    require(points.ndim==3 and points.shape[1:]==(17,len(COORDS)),'Scalar batch')
    current=points[:,0,:]
    initial=projection(nodes,current)
    planes=[]
    limit=PLAN['support_guard']
    for x,p in zip(current,initial,strict=True):
        if p['pair_gap']>limit:
            w=np.zeros(len(x))
            w[p['pair1']]=p['a']
            w[p['pair2']]=p['b']
        else:
            w=separator(nodes,x)
        if w is not None:
            planes.append(w)
    if not planes:
        return [dict(**p,gap=None,children=0,throughout=False,ref=-1)for p in initial],[]
    W=np.unique(np.stack(planes),axis=0)
    top=np.array([np.max(nodes@w) for w in W])
    require(np.max(abs(np.linalg.norm(W,axis=1)-1))<1.e-12,'Unit normals')
    distances=points@W.T-top
    bounds=distances.max(axis=2)
    witnesses=[dict(ref=j,normal=w.tolist(),support=y)for j,(w,y)in enumerate(zip(W,top,strict=True))]
    scores=[]
    for i,p in enumerate(initial):
        above=bounds[i]>limit
        scores.append(dict(**p,gap=float(bounds[i,0]),children=int(above[1:].sum()),
                          throughout=bool(above.all()),ref=int(distances[i,0].argmax())))
    return scores,witnesses
