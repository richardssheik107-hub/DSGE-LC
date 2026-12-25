"""Non-canonical working-stock candidate, nested locally in the empirical three-route family."""
import argparse
from itertools import product
from pathlib import Path
import numpy as np

from . import emp_supply as supply, emp_event_ledger as ledger
from .record import ROOT, read, require, fingerprints, private_directory, write_json, digest

DOC = ROOT/'references/lc_evidence_live_buffer_20261225.json'
PLAN = read(DOC)
FILES = list(dict.fromkeys([*supply.FILES,*ledger.FILES,DOC,Path(__file__).resolve()]))
CASES = list(product(PLAN['indices'],PLAN['scale'],PLAN['eta']))
OBS = supply.OBS + ['down','use','purchase','total_use','delivery','shadow']


class Buffer:
    """B is distinct from all prepaid and tolled stock. Same branch and state timing as #324."""
    def __init__(self, index, scale, cost):
        base = self.base = supply.Local(index)
        self.ns, self.nu, self.npositive = base.ns+1, base.nu+1, base.npositive+1
        self.B = PLAN['scale'][scale]*self.c0.q
        self.K = cost*self.c0.spot/self.c0.q
        self.kappa = (1-self.p.beta)*self.p.alpha_s*self.B/self.c0.flexible
        require(0 < self.kappa < self.p.phi and cost >= 0,'Factor share')
        self.center = np.r_[base.center,self.B]
        self.scale = np.r_[base.scale,self.B]
        self.positive_anchor = np.r_[base.positive_anchor,self.B]
        self.shock = np.vstack([base.shock,np.zeros(base.shock.shape[1])])

    def __getattr__(self,key):
        return getattr(self.base,key)

    @property
    def core(self):
        # Local.select calls core.stationary_check. Include the new state, FOC and control.
        return self

    covariance = supply.Local.covariance
    select = supply.Local.select
    stationary_check = supply.anchor.Empirical.stationary_check

    def recover(self,x,y,h):
        z = self.base.recover(x[:,:-1],y[:,:-1],h)
        p = self.p
        down = y[:,-1]
        change = down-x[:,-1]
        use = z['ds']-change
        require(min(use.real.min(),down.real.min(),z['ds'].real.min())>0,'Interior use, stock and receipts')
        ratio = use/z['ds']
        nd = z['nd']*ratio
        yb = z['yb']*ratio**(p.labor_share+p.alpha_s)*(down/self.B)**self.kappa
        pb = z['spot']*use/(p.alpha_s*yb)
        output = yb/(z['omega']*pb**(-p.epsilon))
        y0 = z['y0']*(output/z['output'])
        n0 = y0/p.a0
        labor = (nd-z['nd'])+(n0-z['n0'])
        fee = .5*self.K*change**2
        dw = z['w']*labor/z['bond_price']
        # Same receipts paid for. Revenue and wage bill respond to use, not purchases.
        dd = (-z['spot']*change/p.alpha_s-z['w']*(nd-z['nd'])-fee)/z['bond_price']
        z['next_bonds'][:,0] += dw
        z['next_bonds'][:,2] += dd
        z['next_bonds'][:,3] = -z['next_bonds'][:,:3].sum(1)
        z.update(raw_bond_sum=z['raw_bond_sum']+dw+dd,nd=nd,n0=n0,nw=z['nw']+labor,
                 yb=yb,y0=y0,output=output,pb=pb,down=down,use=use,handling=fee,
                 carry_price=z['spot']+self.K*change)
        return z

    def conditions(self,x,z,f,scaled=True,probabilities=None):
        pr = self.prob if probabilities is None else probabilities
        core = self.base.conditions(x[:,:-1],z,f,scaled,pr).reshape(len(x),-1)
        m = self.p.beta*(f['consumption'][:,:,2]/z['consumption'][:,None,2])**(-self.p.gamma[2])
        rent = self.kappa*z['pb']*z['yb']/z['down']
        gap = z['carry_price']-rent-(pr*m*f['carry_price']).sum(1)
        return np.column_stack([core,gap/(self.c0.spot if scaled else 1.)]).ravel()

    def successors(self,x,z):
        orig = self.base.successors(x[:,:-1],z)
        return np.concatenate([orig,np.broadcast_to(z['down'][:,None,None],orig[:,:,:1].shape)],axis=2)


def derivatives(m,sol):
    g,checks = supply.screens(m,sol)
    def extra(x):
        _,z = supply.evaluate(m,sol,x)
        return np.log(np.array([z['down'],z['use'],z['ds'],z['use']+z['due'],z['ds']+z['due']])[:,0])
    add = supply.re.complex_jacobian(extra,np.zeros(m.ns))
    # Expected next front quote at first order, not an extra traded asset.
    return np.vstack([g,add,g[6]@sol['transition']]),checks


def ledger_check(m,x,z):
    """Independent sector budgets and resources. Do not remove residual quadratic terms."""
    d = np.zeros(4)
    d[m.active] = x[0,supply.D:-1]
    detail = ledger.detail(m.base.core,x[:,:supply.D],z,d)
    errors = detail['errors']
    p = m.p
    b = z['down']
    flow = z['ds']+x[:,-1]-b
    fee = .5*m.K*(b-x[:,-1])**2
    errors['E33.budget_D'] += fee
    # The original independent ledger was formed before the new fee was paid.
    errors['bond_ledger'] += fee
    errors['E38.final_resources_redundant_audit'] -= fee
    errors['production'] = (z['yb']-p.ab*p.fixed_factor**p.phi*z['nd']**p.labor_share*
                            flow**p.alpha_s*x[:,19]**p.alpha_c*(b/m.B)**m.kappa)
    errors['labor'] = z['w']*z['nd']-p.labor_share*z['pb']*z['yb']
    errors['marginal'] = z['spot']*flow-p.alpha_s*z['pb']*z['yb']
    errors['chain'] = (z['q']+p.inventory_survival*x[:,18]+m.e*x[:,19]+x[:,-1]
                       -z['use']-x[:,19]-z['physical']-b)
    return np.column_stack(list(errors.values())), min(float(detail['floor'].min()),float(flow.min()),float(b.min()))


def directions(m,sol,g):
    def point(u):
        x,z = supply.evaluate(m,sol,u)
        errors,floor = ledger_check(m,x,z)
        later,n = supply.evaluate(m,sol,sol['transition']@u)
        f = {k:v[:,None] for k,v in n.items()}
        e = m.conditions(x,z,f,False,np.ones(1))
        return np.r_[errors[0],e,supply.observe(m,z)[0],np.log(z['down']),
                     np.log(z['use']),np.log(z['ds']),np.log(z['use']+z['due']),
                     np.log(z['ds']+z['due']),np.log(n['forward'])],floor
    origin,floor = point(np.zeros(m.ns))
    h = 2.e-6
    centered,levels,slack = [],[],[floor]
    for u in np.eye(m.ns):
        l,a = point(-h*u)
        r,b = point(h*u)
        centered.append((r-l)/(2*h))
        levels.extend((abs(l[:-len(g)]).max(),abs(r[:-len(g)]).max()))
        slack.extend((a,b))
    gap = np.asarray(centered).T
    ledger_gap = float(abs(gap[:-len(g)]).max())
    diff = float(abs(gap[-len(g):]-g).max())
    center = float(abs(origin[:-len(g)]).max())
    require(ledger_gap<1e-7 and diff<1e-6 and min(slack)>0 and center<1e-10,'Ledger and differences '+
            str((ledger_gap,diff,min(slack),center)))
    return dict(center=center,direction=ledger_gap,mapping=diff,minimum=min(slack),
                finite_peak=float(max(levels)))


def solve(folder,i):
    m = Buffer(*CASES[i])
    sol,info = m.select()
    g,checks = derivatives(m,sol)
    extra = directions(m,sol,g)
    file = folder/f'b{i:02}.npz'
    with file.open('xb') as f:
        np.savez_compressed(f,G=sol['policy'],T=sol['transition'],W=m.shock,M=g,h=sol['holdings'],
                            signs=m.signs,names=OBS)
    return dict(**info,**checks,**extra,service=m.kappa,artifact=digest(file),ok=True)


def load(folder,i):
    file = folder/f'b{i:02}.npz'
    rec = read(file.with_suffix('.json'))
    require(rec['version']==fingerprints(FILES) and rec['design']==list(CASES[i]),'Provenance')
    if not rec['ok']:
        return rec,None
    require(rec['artifact']==digest(file),'File checksum')
    with np.load(file,allow_pickle=False) as f:
        z = dict(f)
    require(list(z['names'])==OBS and all(np.isfinite(v).all() for k,v in z.items() if k!='names'),
            'Finite candidate')
    return rec,z


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--part',type=int,choices=range(4),required=True)
    args = p.parse_args()
    dest = private_directory(args.out/str(args.part))
    for i,case in enumerate(CASES):
        if case[0]!=PLAN['indices'][args.part]:
            continue
        try:
            result = solve(dest,i)
        except (ValueError,ArithmeticError,AssertionError,RuntimeError,np.linalg.LinAlgError) as err:
            result = dict(ok=False,exception=type(err).__name__,detail=str(err))
        write_json(dest/f'b{i:02}.json',dict(version=fingerprints(FILES),design=list(case),**result))
        record,_ = load(dest,i)
        print(i,case,record['ok'],record.get('direction'),record.get('detail','')[:150],flush=True)
