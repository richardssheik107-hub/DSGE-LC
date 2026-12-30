"""#997 derivative check. Read only a #772 parent and terminal, no equilibrium solves."""
import argparse
from pathlib import Path
import numpy as np

from . import dispatch_buffer_linear as ref, dispatch_dual_model as dual
from .record import ROOT, read, digest, require

TOL=1.e-8
ID=1.e-10
DAY,PAIR=ref.DAY,ref.PAIR
source,active=ref.source,ref.active


def check(*items, tol=ID):
    top=float(max(np.max(abs(np.asarray(r))) for r in items))
    require(np.isfinite(top) and top<=tol,f'Independent check {top:.5g} > {tol:.5g}')
    return top


def amounts(m,x,z):
    """Recover the two marginal values, buyer and worker cash, and physical accounts."""
    p=m.p
    J=z['buyer_stock']
    carried=m.loss*x[:,27:29]
    f=z['ds']
    prev=x[:,5]
    held=m.pickup_r*prev
    old=m.pickup_r*(x[:,19]-(1.-m.late)*prev)/m.late
    X=x[:,19]-held+m.loss*old
    d,xc=(np.column_stack((f,X))+carried-J).T
    q=z['bond_price']
    w=z['w']
    premium=np.maximum(0.,f-m.c0.flexible)
    pi=z['spot']+m.flex_k*premium
    R=pi*d/p.alpha_s
    nd=p.labor_share*R/w
    yb=p.ab*p.fixed_factor**p.phi*nd**p.labor_share*d**p.alpha_s*xc**p.alpha_c
    pb=R/yb
    Y=yb*pb**p.epsilon/z['omega']
    y0=(1.-z['omega'])*Y*(w/p.a0)**(-p.epsilon)
    nw=nd+y0/p.a0+z['q']/p.al
    order=(1.-m.late)*z['c']+m.late*prev
    invoice=(1.-m.e)*x[:,19]*z['point_price']+m.e/m.loss*order*z['advance_price']+z['spot']*f
    service=p.storage_linear*held+.5*m.flex_k*premium**2+.5*p.adjustment_c*(z['c']-prev)**2
    fee=p.storage_linear*J.sum(1)+.5*p.storage_quadratic*J.sum(1)**2
    buyer=x[:,13]+x[:,15]*(z['spot']-x[:,16])+R-invoice-w*nd-service-fee-z['consumption'][:,2]
    worker=x[:,11]+w*nw-z['consumption'][:,0]
    values=np.column_stack((p.alpha_s*R/d,p.alpha_c*R/xc))
    shadow=z['shadow_due']+p.beta*m.loss*m.pickup_r/m.late*values[:,1]
    err=check(f+X-z['gate_out'],X-z['picked'],J.sum(1)+d+xc-carried.sum(1)-f-X,
              z['buyer_open']-x[:,27:],z['buyer_use']-np.column_stack((d,xc)),
              z['buyer_fee']-fee,z['buyer_value']-values,z['queue_shadow']-shadow,
              Y-z['output'],yb-z['yb'],pb-z['pb'],nd-z['nd'],nw-z['nw'],y0-z['y0'],
              worker-q*z['next_bonds'][:,0],buyer-q*z['next_bonds'][:,2],z['next_bonds'].sum(1))
    return err,values,shadow


def orders(t,x,v,child):
    """Rebuild dynamic rows 5,20,32,33 using all sixteen primitive signs."""
    m=t.m
    p=m.p
    z=t.allocation(x,v)
    error,cur,R=amounts(m,x,z)
    y=t.native(x,z)
    error=max(error,check(y[:,:,27:]-z['buyer_stock'][:,None],y[:,:,11:14]-z['next_bonds'][:,None,:3]))
    Y=y.reshape(16,29)
    f=t.allocation(Y,child.repeat(2,axis=0))
    err,later,Rn=amounts(m,Y,f)
    weight=p.beta*m.prob*(z['consumption'][0,2]/f['consumption'][:,2])**p.gamma[2]
    gap=cur[0]+p.storage_linear+p.storage_quadratic*z['buyer_stock'].sum()-m.loss*(weight@later)
    hold=m.loss*m.pickup_r/m.late
    # Price delivery by its actual use, not the gross pickup or receipt.
    L=R[0]+m.e/m.loss*z['advance_price'][0]-weight@((1.+hold)*later[:,1]-(1.-m.e)*f['point_price'])
    C=p.adjustment_c*(z['c'][0]-x[0,5])-(1.-m.late)*R[0]-weight@(
        m.late*Rn+p.adjustment_c*(f['c']-z['c'][0])-(m.pickup_r+(1.-m.late)*hold)*later[:,1]-m.pickup_r*p.storage_linear)
    q=z['buyer_stock'][0]
    on=q/m.qref>=gap/m.pref
    error=max(error,err,check(gap-t.raw_gap(z,f)[0]))
    for scaled in (False,True):
        s=t.residual(x,v,child,scaled)[0]
        target=np.where(on,gap/m.pref,q/m.qref) if scaled else np.where(on,gap,q)
        error=max(error,check(s[[5,20]]-np.array([C,L])/(np.array([m.c0.spot,m.pref]) if scaled else 1.),s[32:]-target))
    return error,gap


def local(t,leaf,a):
    m=t.m
    n=len(a)
    x,v=a[:,:29],a[:,29:63]
    z=t.allocation(x,v)
    fields=['buyer_use','buyer_fee','next_bonds','buyer_value','queue_shadow','raw_bond_sum',
            'buyer_open','buyer_stock','gate_out','picked','ds','nd','nw','yb','pb','output','y0']
    out=[z[k] for k in fields]
    masks=[z['ds'].real>m.c0.flexible]
    child=None
    if leaf:
        equations=[t.residual(x,v,None,k) for k in (False,True)]
    else:
        y=t.move(x,z)
        u=a[:,63:].reshape(-1,34)
        child=t.allocation(y.reshape(-1,29),u)
        gap=t.raw_gap(z,child)
        masks.extend((child['ds'].real.reshape(n,8)>m.c0.flexible,
                      z['buyer_stock'].real/m.qref>=gap.real/m.pref))
        out.extend((y.reshape(n,-1),gap))
        equations=[t.equations(x,z,child,k) for k in (False,True)]
    old=active._layer(t.core,x[:,:27].real,v[:,:32].real,{k:w.real for k,w in z.items()},
                      None if leaf else {k:w.real for k,w in child.items()})
    masks.extend(old.values())
    return np.column_stack([*out,*equations]),np.column_stack(masks)


def probe(t,x,v,children,mask=None,debt=False):
    """Exact local quantity/value faces. Changes to children are derivative fixtures only."""
    x=x.copy()[None]
    v=v.copy()[None]
    m,p=t.m,t.m.p
    leaf=children is None
    if mask is not None or leaf:
        x[0,27:]=m.qref*np.array([.022,.018])
    if not leaf and mask is not None:
        v[0,32:]=np.asarray(mask)*[.018,.016]
    if debt:
        x[0,13]-=2.*m.c0.output
    z=t.allocation(x,v)
    err=amounts(m,x,z)[0]
    point=np.r_[x[0],v[0]]
    extra={}
    if leaf:
        for scaled in (False,True):
            res=t.residual(x,v,None,scaled)
            err=max(err,check(res[0,32:]))
        base=t.core.inner(x[:,:27],v[:,:32],None,True)
        slack=z['next_bonds'][0,2]-p.debt_floors[2]
        adj=-slack/m.c0.output
        require((adj>base[0,9])==debt,'Deliberate leaf credit face')
        err=max(err,check(max(base[0,9],adj)-t.residual(x,v)[0,9]))
    else:
        y=t.move(x,z)[0]
        u=children.copy()
        if mask is not None:
            anchor=t.allocation(y,u)
            cost=z['buyer_value'][0]+p.storage_linear+p.storage_quadratic*z['buyer_stock'].sum()
            goal=cost-(1-np.array(mask))*.045*m.pref
            # Common shift controls expected flex value. Joint child balances independently
            # control the ratio. All eight child-specific choices refer to this one parent.
            require(np.min(goal)>0.,'Positive target')
            disc=p.beta*t.prob*(z['consumption'][0,2]/anchor['consumption'][:,2])**p.gamma[2]
            u[:,9]+=np.log(m.loss*(disc@anchor['flex_price'])/goal[0])/p.gamma[2]
            ratio=p.alpha_s/p.alpha_c*goal[1]/goal[0]
            avail=anchor['buyer_use']
            use_x=np.linspace(.76,.91,8)*np.minimum(avail[:,1],avail[:,0]/ratio)
            u[:,32:]=(avail-np.column_stack((ratio*use_x,use_x)))/m.qref
            require(np.min(u[:,32:])>0.,'Positive off-solution balances')
        audit,gap=orders(t,x,v,u)
        err=max(err,audit)
        if mask is not None:
            err=max(err,check(gap-(1.-np.array(mask))*.045*m.pref))
        extra['value_face']=(v[0,32:]>=gap/m.pref).tolist()
        extra['gap']=gap.tolist()
        point=np.r_[point,u.ravel()]
    jac,info=ref.jacobian(lambda q:local(t,leaf,q),point)
    # Independent signs and units of inherited and chosen inventory, buyer wealth and the fee.
    slope=(1.-p.labor_share)*z['flex_price'][0]/p.alpha_s
    fee=p.storage_linear+p.storage_quadratic*z['buyer_stock'].sum()
    bond=z['bond_price'][0]
    j,d=jac[27:29],jac[61:63]
    analytic=check(j[:,:2]-m.loss*np.eye(2),d[:,:2]+m.qref*np.eye(2),j[:,2],d[:,2]-fee*m.qref,
                   j[:,5]-np.array([slope*m.loss/bond,0.]),
                   d[:,5]+np.array([slope+fee,fee])*m.qref/bond)
    for i in range(2):
        if leaf or not extra['value_face'][i]:
            analytic=max(analytic,check(d[:,-36+i]-np.eye(2)[:,i]*m.qref,d[:,-2+i]-np.eye(2)[:,i],
                                        j[:,-36+i],j[:,-2+i]))
        else:
            analytic=max(analytic,check(j[:,-36+i]-j[:,-2+i]*m.pref,d[:,-36+i]-d[:,-2+i]*m.pref))
    for k in (0,1):
        u=v.astype(complex)
        u[0,32+k]+=1.e-30j
        alt=t.allocation(x,u)
        dy=t.native(x,alt).imag/1.e-30
        analytic=max(analytic,check(dy[0,:,27:]-np.eye(2)[k]*m.qref,dy[0,:,11:14]-d[k,3:6]))
    return dict(**info,original=err,analytic=analytic,**extra)


def run(lab,edition):
    pri=read(source.PUBLIC)
    fn=lab/'buffer770'/f'nodes{edition}.npz'
    require(digest(fn)==pri['private_sha'],'Archived input panel')
    study=lab.parent.parent
    for day,lane,layer,core,(x,v),seal,*_ in source.legacy.inputs.stream(
            study/'交付与存量_20261226',study/'交付与货权_20261227',edition,PAIR,8):
        if day!=DAY:
            continue
        with np.load(fn,allow_pickle=False) as saved:
            idx,=np.flatnonzero((saved['day']==DAY)&(saved['pair']==PAIR))
            require(lane==PAIR and layer==1 and saved['input_seals'][idx]==ref.canonical(seal),'#772 root')
        old=core.s
        try:
            core.s=x[0][0].copy()
            with source.legacy.model.installed(core,'both'):
                t=dual.Dual(core)
                X,V=dual.extend(x),dual.extend(v)
                test={}
                for key,mask in [('native',None),('zero',(0,0)),('flex',(1,0)),('contract',(0,1)),('both',(1,1))]:
                    test[key]=probe(t,X[0][0],V[0][0],V[1],mask)
                for debt in (False,True):
                    test['leaf_cap' if debt else 'leaf']=probe(t,X[-1][0],V[-1][0],None,debt=debt)
        finally:
            core.s=old
        return dict(day=DAY,pair=PAIR,source=ref.canonical(seal),model=digest(Path(dual.__file__),True),tests=test)
    raise ValueError('Missing #772 root')


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('--lab',type=Path,required=True)
    cli.add_argument('--out',type=Path,required=True)
    cli.add_argument('--edition',choices=('A','B','both'),default='both')
    arg=cli.parse_args()
    require(not arg.out.resolve().is_relative_to(ROOT), 'Private folder')
    arg.out.mkdir(parents=True, exist_ok=True)
    for ed in ('AB' if arg.edition=='both' else arg.edition):
        body=run(arg.lab.resolve(),ed)
        fn=arg.out/f'linear997{ed}.json'
        if not fn.exists():
            ref.write_json(fn,body)
        require(read(fn)==body and (ed=='A' or read(arg.out/'linear997A.json')==body),'Same archived probes')
        print(ed,ref.canonical(body),body['tests'])
