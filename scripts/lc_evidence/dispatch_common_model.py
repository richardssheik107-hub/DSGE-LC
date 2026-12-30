"""Full #803 mixing with one storage account and the original two invoices."""
from pathlib import Path

import numpy as np

from scripts.lc_evidence import (dispatch_buffer_model as storage, dispatch_pool_model,
                                 live_cap, live_credit, live_quota)
from scripts.lc_evidence.record import ROOT, read, require


INVENTORY_RULES = ROOT/'references/lc_evidence_dispatch_dual_model_20261230.json'
FILES = list(dict.fromkeys([*storage.FILES,*dispatch_pool_model.FILES,*live_cap.FILES,
                            *live_quota.FILES,INVENTORY_RULES,Path(__file__).resolve()]))
K = storage.K


def extend(layers):
    return [np.pad(a,((0,0),(0,1))) for a in layers]


class Common(storage.Buffer):
    """A common account after receipt; contract cohorts and prices stay separate."""

    ns, nu = 28, 33

    def __init__(self,core,level=1.):
        super().__init__(core)
        p, rule = self.m.p, read(INVENTORY_RULES)
        require(np.isfinite(level) and np.isrealobj(level) and 0.<=level<=1.
                and (p.inventory_survival,p.storage_linear,p.storage_quadratic)==(
                     rule['survival'],rule['linear'],rule['quadratic'])
                and rule['opening']==rule['terminal']==[0,0],
                'Identical #997 storage coefficients and continuation interval')
        self.level = float(level)
        self.pool = dispatch_pool_model.Pool(core,1.)
        self.ix,self.mode,self.closure,self.extra = core.ix,core.mode,core.closure,core.extra
        self.unit,self.volume = core.unit,core.volume

    def allocation(self,x,v):
        n = len(x)
        require(n>0 and x.shape==(n,self.ns) and v.shape==(n,self.nu)
                and np.isfinite(x).all() and np.isfinite(v).all(),
                'Finite original and common storage coordinates')
        dtype = np.result_type(x,v,float)
        z = self.pool.allocation(x[:,:27].astype(dtype,copy=False),v[:,:32].astype(dtype,copy=False))
        m,p = self.m,self.m.p
        opening,stock = x[:,27],m.qref*v[:,32]
        available = z['pool_use']
        change = self.delta*opening-stock
        use = available+change
        require(np.isfinite(use).all() and (use.real>0.).all(),'Positive total input after storage')
        material_share = p.alpha_s+p.alpha_c
        exponent = p.labor_share+material_share
        ratio = use/available
        volume = ratio**exponent
        relative_price = ratio**(1.-exponent)
        final = volume*relative_price**p.epsilon
        fee = (p.storage_linear+.5*p.storage_quadratic*stock)*stock
        sales_change = z['flex_price']*change/material_share
        direct = p.labor_share*sales_change/z['w']
        employment = direct+z['n0']*(final-1.)
        worker = z['w']*employment/z['bond_price']
        buyer = (sales_change-z['w']*direct-fee)/z['bond_price']
        debts = z['next_bonds'].copy()
        debts[:,0] += worker
        debts[:,2] += buyer
        debts[:,3] -= worker+buyer
        # At fixed receipts, both marginal uses still equal the marginal
        # flexible receipt price, so the #803 shadow coordinate is unchanged.
        return dict(z,nd=z['nd']+direct,nw=z['nw']+employment,n0=z['n0']*final,
                    yb=z['yb']*volume,pb=z['pb']*relative_price,y0=z['y0']*final,
                    output=z['output']*final,raw_bond_sum=z['raw_bond_sum']+worker+buyer,
                    next_bonds=debts,pool_use=use,buyer_open=opening,buyer_stock=stock,
                    buyer_use=use,buyer_fee=fee)

    def native(self,x,z):
        dtype = np.result_type(x,z['next_bonds'],z['buyer_stock'])
        old = self.m.successors(x[:,:27].astype(dtype,copy=False),z)
        require(old.shape==(len(x),2*K,27),'Original sixteen native successors')
        stock = np.broadcast_to(z['buyer_stock'][:,None,None],old[:,:,:1].shape)
        return np.concatenate((old,stock),axis=2)

    def move(self,x,z):
        return self.native(x,z)[:,1::2]

    @staticmethod
    def _future(future,n):
        cons = future['consumption']
        if cons.ndim==3:
            width = cons.shape[1]
            require(cons.shape==(n,width,4) and width in (K,2*K)
                    and all(a.shape[:2]==(n,width) for a in future.values()),
                    'One grouped native or retained support per parent')
            return {k:a.reshape(n*width,*a.shape[2:]) for k,a in future.items()},width
        require(cons.ndim==2 and len(cons) in (n*K,n*2*K)
                and cons.shape[1]==4 and all(len(a)==len(cons) for a in future.values()),
                'One flat native or retained support per parent')
        return future,len(cons)//n

    def order_rows(self,x,z,future,scaled=True):
        f,_ = self._future(future,len(x))
        return self.pool.order_rows(x[:,:27],z,f,scaled)

    def _native_equations(self,x,z,future,scaled):
        """Independent full-support counterpart to the retained Pool equations."""
        n,m,p = len(x),self.m,self.m.p
        f = {k:a.reshape(n,2*K,*a.shape[1:]) for k,a in future.items()}
        r = m.conditions(x[:,:27],z,f,scaled,m.prob).reshape(n,m.nu)
        r[:,5],r[:,20] = self.pool.order_rows(x[:,:27],z,future,scaled)
        slack = z['next_bonds'][:,2]-p.debt_floors[2]
        r[:,8] = live_credit.euler(slack,r[:,8],m.c0.output,p.beta,scaled)
        stock_price = r[:,19]
        owner_stock = z['inv']/m.qref
        normalized = stock_price if scaled else stock_price/m.pref
        r[:,19] = np.where(owner_stock.real<normalized.real,owner_stock if scaled else z['inv'],stock_price)
        quotes = live_quota.projected(z['h'],z['forward'],live_quota.values(m,z,future),
                                      self.volume,self.unit)
        if scaled:
            quotes /= np.array((m.c0.spot,m.c0.q,m.c0.q))
        r[:,10:13] = quotes
        return np.column_stack((r,live_cap.equations(z,m)))

    def equations(self,x,z,future,scaled=True):
        future,width = self._future(future,len(x))
        if width==K:
            rows = self.pool.equations(x[:,:27],z,future,scaled)
        else:
            rows = self._native_equations(x,z,future,scaled)
        stock = z['buyer_stock']
        quantity = stock/self.m.qref
        lhs = quantity if scaled else stock
        if self.level==0.:
            return np.column_stack((rows,lhs))
        gap = self.raw_gap(z,future)
        value = gap/self.m.pref
        price_face = quantity.real>=value.real
        if self.level==1.:
            rhs = value if scaled else gap
        else:
            mixed = (1.-self.level)*quantity+self.level*value
            rhs = mixed if scaled else mixed*self.m.pref
        return np.column_stack((rows,np.where(price_face,rhs,lhs)))

    def residual(self,x,v,child=None,scaled=True):
        if child is None:
            # The inherited worker target is formed before the D debt
            # projection. It consumes the surviving stock and clears J+.
            return super().residual(x,v,scaled=scaled)
        n = len(x)
        require(child.ndim in (2,3) and child.shape[-1]==self.nu
                and child.size in (n*K*self.nu,n*2*K*self.nu),
                'Full eight- or sixteen-way successor control block')
        z = self.allocation(x,v)
        y = self.move(x,z) if child.size==n*K*self.nu else self.native(x,z)
        return self.equations(x,z,self.allocation(y.reshape(-1,self.ns),child.reshape(-1,self.nu)),scaled)

    def measure(self,x,v):
        result = super().measure(x,v)
        raw = self.residual(x[-1],v[-1],scaled=False)
        require(np.isfinite(raw).all(),'Finite original-unit terminal conditions')
        result['raw'][-1] = float(np.max(abs(raw)))
        result['limit'] = max(*result['raw'],*result['score'])
        result['merit'] = max(result['merit'],result['limit'])
        return result
