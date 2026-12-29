"""#772. Add purchased-material inventory to an installed #607 BOTH tree."""
from pathlib import Path

import numpy as np

from . import dispatch_model, live_continuation, live_credit, live_tree
from .record import ROOT, require


REG = ROOT/'references/lc_evidence_dispatch_buffer_model_20261229.json'
FILES = list(dict.fromkeys([*dispatch_model.FILES,*live_continuation.FILES,*live_credit.FILES,
                            REG,Path(__file__).resolve()]))
DELTA = .99
K = live_tree.K


class Buffer:
    """Separate downstream receipt and use without changing the seller's gate."""

    ns, nu = 28, 33
    delta = DELTA
    block = live_tree.Tree.block
    eliminate = live_tree.Tree.eliminate
    trial = live_tree.Tree.trial
    measure = live_continuation.Continuation.measure

    def __init__(self,t):
        m = t.m
        require((t.ns,t.nu,m.ns,m.nu)==(27,32,27,26) and t.clock is m and not t.extra
                and (t.ix,t.mode,t.lam,t.closure,t.consumption)==(1,'near',1.,'worker',9)
                and m.loss==m.p.inventory_survival==DELTA and m.pickup_r==.09375
                and m.flex_k==m.u>0. and m.title_excluded==0.
                and np.array_equal(t.prob,np.full(K,1./K))
                and np.array_equal(m.prob,np.full(2*K,1./(2*K))),'Original installed D tree and kernel')
        require(t.s.shape==(27,) and np.isrealobj(t.s) and np.isfinite(t.s).all()
                and np.isfinite([m.qref,m.pref,m.p.storage_linear,m.p.storage_quadratic]).all()
                and min(m.qref,m.pref)>0. and min(m.p.storage_linear,m.p.storage_quadratic)>=0.,
                'Original opening and finite storage coefficients')
        self.core = self.t = t
        self.m = m
        self.s = np.r_[t.s,0.]
        self.adjust,self.id,self.lam,self.prob = t.adjust,t.id,t.lam,t.prob
        self.trace = []

    def allocation(self,x,v):
        """Use the original allocation as a baseline and change only buyer use."""
        n = len(x)
        require(n>0 and x.shape==(n,self.ns) and v.shape==(n,self.nu)
                and np.isfinite(x).all() and np.isfinite(v).all(),
                'One finite 28-state, 33-control row per node')
        # A perturbation only in the appended control must still use complex
        # arithmetic in every cash array populated by the original tree.
        dtype = np.result_type(x,v,float)
        z = self.core.allocation(x[:,:27].astype(dtype,copy=False),v[:,:32].astype(dtype,copy=False))
        m,p = self.m,self.m.p
        J,Jplus = x[:,27],m.qref*v[:,32]
        flex,price = z['ds'],z['flex_price']
        change = DELTA*J-Jplus
        used = flex+change
        require(all(np.isfinite(y).all() and (y.real>0.).all()
                    for y in (flex,used,price,z['w'],z['bond_price'],z['picked'])),
                'Positive purchased and used flexible material and interior static prices')
        fee = (p.storage_linear+.5*p.storage_quadratic*Jplus)*Jplus
        ratio = used/flex
        share = p.labor_share+p.alpha_s
        revenue_change = price*change/p.alpha_s
        nd_change = p.labor_share*revenue_change/z['w']
        output_ratio = ratio**(share+p.epsilon*(1.-share))
        n0 = z['n0']*output_ratio
        labor_change = nd_change+(n0-z['n0'])
        worker = z['w']*labor_change/z['bond_price']
        buyer = (revenue_change-z['w']*nd_change-fee)/z['bond_price']
        next_bonds = z['next_bonds'].copy()
        next_bonds[:,0] += worker
        next_bonds[:,2] += buyer
        next_bonds[:,3] -= worker+buyer
        shadow_change = p.beta*m.loss*m.pickup_r/m.late*p.alpha_c*revenue_change/z['picked']
        return dict(z,next_bonds=next_bonds,raw_bond_sum=z['raw_bond_sum']+worker+buyer,
                    nd=z['nd']+nd_change,n0=n0,nw=z['nw']+labor_change,
                    yb=z['yb']*ratio**share,pb=z['pb']*ratio**(1.-share),
                    output=z['output']*output_ratio,y0=z['y0']*output_ratio,
                    queue_shadow=z['queue_shadow']+shadow_change,
                    buyer_open=J,buyer_stock=Jplus,buyer_use=used,buyer_fee=fee)

    def move(self,x,z):
        """Append one noncontingent current stock to every native successor."""
        dtype = np.result_type(x,z['next_bonds'],z['buyer_stock'])
        original = self.core.move(x[:,:27].astype(dtype,copy=False),z)
        stock = np.broadcast_to(z['buyer_stock'][:,None,None],original[:,:,:1].shape)
        return np.concatenate((original,stock),axis=2)

    def raw_gap(self,z,future):
        """Price gap in original units, using all supplied native support rows."""
        price = np.asarray(z['flex_price'])
        n = len(price)
        later = np.asarray(future['flex_price'])
        cons = np.asarray(future['consumption'])
        require(n>0 and price.shape==(n,) and later.size in (n*K,n*2*K),
                'Eight retained or sixteen native pricing successors per parent')
        k = later.size//n
        require((later.shape,cons.shape) in (((n*k,),(n*k,4)),((n,k),(n,k,4))),
                'Aligned prices and consumption in native shock order')
        after = cons.reshape(n,k,4)[:,:,2]
        now = np.asarray(z['consumption'])[:,2]
        require(all(np.isfinite(y).all() and (y.real>0.).all() for y in (after,now,later,price)),
                'Positive D consumption and receipt price on the conditional support')
        p = self.m.p
        probability = self.prob if k==K else self.m.prob
        weight = p.beta*(now[:,None]/after)**p.gamma[2]*probability
        expected = (weight*later.reshape(n,k)).sum(1)
        return price+p.storage_linear+p.storage_quadratic*z['buyer_stock']-DELTA*expected

    def equations(self,x,z,future,scaled=True):
        native = self.core.equations(x[:,:27],z,future,scaled)
        stock,gap = z['buyer_stock'],self.raw_gap(z,future)
        quantity,value = stock/self.m.qref,gap/self.m.pref
        use_stock = quantity.real<value.real
        row = np.where(use_stock,quantity,value) if scaled else np.where(use_stock,stock,gap)
        return np.column_stack((native,row))

    def residual(self,x,v,child=None,scaled=True):
        z = self.allocation(x,v)
        if child is not None:
            y = self.move(x,z).reshape(-1,self.ns)
            future = self.allocation(y,child.reshape(-1,self.nu))
            return self.equations(x,z,future,scaled)
        # Recover the original target before the downstream debt projection;
        # applying the new projection to an already projected row is different.
        base = self.core.inner(x[:,:27],v[:,:32],None,scaled)
        m,p = self.m,self.m.p
        index = ((1.-z['omega'])*z['p0']**(1.-p.epsilon)
                 +z['omega']*z['pb']**(1.-p.epsilon)-1.)
        labor = z['w']-p.labor_weight*z['nw']**p.labor_elasticity_power*z['consumption'][:,0]**p.gamma[0]
        cash = z['raw_bond_sum']
        if scaled:
            labor = labor/m.c0.wage
            cash = cash/m.c0.output
        base = base.astype(np.result_type(base,index,labor,cash),copy=True)
        base[:,:3] = np.column_stack((index,labor,cash))
        slack = z['next_bonds'][:,2]-p.debt_floors[2]
        row = self.core.consumption
        base[:,row] = live_credit.cap(base[:,row],slack,m.c0.output)
        stock = z['buyer_stock']
        return np.column_stack((base,stock/m.qref if scaled else stock))

    def state(self,v):
        """Rebuild a warm start from the copied original root with zero buyer stock."""
        x = [self.s[None].copy()]
        for u in v[:-1]:
            x.append(self.move(x[-1],self.allocation(x[-1],u)).reshape(-1,self.ns))
        return x
