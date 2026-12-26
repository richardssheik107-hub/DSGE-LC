"""#504. Ancestor resource and demand restrictions at a common net spot price."""
import argparse
from collections import Counter
from math import log
from pathlib import Path

import numpy as np
from scipy.optimize import brentq

from . import delivery_production as production
from .record import ROOT, finish, fingerprints, private_directory, read, require

rev = production.rev
DOC = ROOT/'references/lc_evidence_delivery_prior_resource_20261226.json'
P = read(DOC)
EPS, STATE = P['tolerance'], P['state_tolerance']
FILES = list(dict.fromkeys([*production.FILES,*[ROOT/k for k in P['sources']],DOC,Path(__file__).resolve()]))
SIGNS = (('negative',-1),('positive',1),('initial',0))
ALTERNATIVES = (*SIGNS,('negative_open',-1),('positive_open',1))


def union(cases):
    """An exclusion requires every alternative to be contradicted."""
    if all(v=='contradicted' for v in cases):
        return 'contradicted'
    if 'compatible' in cases:
        return 'compatible'
    return 'ambiguous'


def adjusted_cost(Q,forcing,aq,k,maximum=None):
    """Bounds for positive earlier output and plan, optionally using earlier line capacity."""
    low,high = (forcing-k*Q)/aq,Q
    if maximum is not None:
        low = max(low,Q-maximum)
    def bill(delta):
        return .5*(aq*delta**2+(forcing-aq*delta)**2/k)
    closest = min(high,max(low,forcing/(aq+k)))
    return high-low,bill(closest),max(bill(low),bill(high))


def market(p,omega,Q,S,L,spot,cw):
    """Evaluate in log space to control the y -> 1 and S -> 0 boundaries."""
    ell = p.labor_share
    cost = p.ab*p.fixed_factor**p.phi
    revenue = spot*S/p.alpha_s
    rhs = ell*log(1.-omega)-log(omega)+(p.epsilon-1.)*(
        ell*log(p.a0)+(1.-ell)*log(spot/p.alpha_s)+(1.-ell-p.alpha_s)*log(S)
        -log(cost)-ell*log(ell)-p.alpha_c*log(L))
    # log(y-1) solves a strictly increasing equation with slope in [ell,1].
    def equation(v):
        return (1.-ell)*np.logaddexp(0.,v)+ell*v-rhs
    v = brentq(equation,min(rhs,rhs/ell)-2./ell,max(rhs,rhs/ell)+1.,xtol=1.e-14)
    lw = log(p.a0)+(log(1.-omega)+np.logaddexp(0.,-v))/(p.epsilon-1.)
    ln = np.logaddexp(log(Q/p.al),np.logaddexp(v,log(ell))+log(revenue)-lw)
    mismatch = log(p.labor_weight)+p.labor_elasticity_power*ln+p.gamma[0]*log(cw)-lw
    return float(mismatch),float(lw),float(log(revenue)+np.logaddexp(0.,v))


class Curve:
    def __init__(self,m,state,r,pr):
        self.m,self.p,self.state,self.r,self.pr = m,m.p,state,r,pr
        p = m.p
        self.Q,self.I,self.a = state[4],state[18],state[20:23]
        self.E = m.e*state[19]/p.inventory_survival
        self.O = m.other*self.a
        self.r0 = m.c0.q/m.A
        self.mu = p.alpha_q*self.r0**m.b
        self.st = self.mu*m.b/self.r0
        self.rho = np.array([pr['pressure_sc'],pr['pressure_mica'],0.])
        self.cap = m.usable*m.ded*min(self.a)
        self.total = m.usable*self.O.sum()
        self.start = max(0.,-m.kI*r['stock_raw_lower'])
        self.end = r['net_spot_upper']
        self.slope = self.st*(m.mix@(1./(self.a*m.ded)))+m.xi
        require(self.slope>0. and m.kI>m.share*m.u*(1.-m.share)*p.inventory_survival and
                0<m.share<1 and m.u>=0. and m.eta>1 and p.adjustment_q>0 and m.k>0,
                'Monotone price and operating cost domain')

    def rates(self,h):
        return np.minimum(self.m.usable,self.r0+(h-self.rho)/self.m.slopes)

    def point(self,n):
        m,p,r = self.m,self.p,self.r
        g = (r['advance_price']-p.storage_linear-n)/m.tau
        intercept = -self.st*self.r0-m.xi*m.theta*self.Q-g
        def residual(T):
            return T+self.O@self.rates(self.slope*T+intercept)-self.Q
        low = self.Q-self.total
        # If the toll ceiling binds, nonnegative processing rents complete own clearing.
        T = self.cap if residual(self.cap)<=0. else brentq(
            residual,low-STATE,self.cap,xtol=1.e-15)
        h0 = self.slope*T+intercept
        J = r['stock_raw_lower']+n/m.kI
        rush = max(0.,m.share*(self.Q-self.I-self.E)-(1.-m.share)*p.inventory_survival*J)
        P0 = n+m.share*m.u*rush
        S = self.Q+p.inventory_survival*J-self.I-T/m.tau
        L = (T/m.tau-self.E)/(1.-m.e)
        return dict(net=n,toll=T,h0=h0,prior_stock=J,rush=rush,spot=P0,sales=S,due=L)

    def dispatch(self,v):
        T,h0 = v['toll'],v['h0']
        m = self.m
        def error(h):
            return self.O@self.rates(h)+T-self.Q
        h = h0
        if T==self.cap and error(h0)<-STATE:
            ceiling = max(self.rho+m.slopes*(m.usable-self.r0))
            h = brentq(error,h0,ceiling+STATE,xtol=1.e-15)
        if abs(error(h))>STATE or h<h0-STATE:
            raise ArithmeticError('Unresolved aggregate rent')
        return h,self.rates(h),h-h0


def candidate(curve,omega,cw):
    """Labor excess demand rises strictly with n on the positive spot, sales and due domain."""
    def score(n):
        z = curve.point(n)
        if z['due']<=0.:
            return 1.
        if z['sales']<=0. or z['spot']<=0.:
            return -1.
        return market(curve.p,omega,curve.Q,z['sales'],z['due'],z['spot'],cw)[0]
    left,right = curve.start,curve.end
    if right-left<=EPS:
        return None,('ambiguous','narrow_price_interval')
    low,high = curve.point(left),curve.point(right)
    if low['due']<=EPS or high['sales']<=EPS:
        margin = min(low['due'],high['sales'])
        return None,('contradicted' if margin < -EPS else 'ambiguous','no_positive_volume')
    gl,gh = score(left),score(right)
    if gl>EPS or gh < -EPS:
        return None,('contradicted','labor_outside')
    if gl>=-EPS or gh<=EPS:
        return None,('ambiguous','near_labor_endpoint')
    n = brentq(score,left,right,xtol=1.e-15)
    z = curve.point(n)
    if min(z['sales'],z['due'],z['spot'],n-left,right-n)<=EPS:
        return None,('ambiguous','near_volume_or_price_boundary')
    gap,lw,ly = market(curve.p,omega,curve.Q,z['sales'],z['due'],z['spot'],cw)
    if abs(gap)>STATE:
        return None,('ambiguous','labor_precision')
    z.update(wage=np.exp(lw),output=np.exp(ly),labor_error=abs(gap))
    return z,None


def ramp_bounds(c,z,h,own,psi):
    """Enclose all old activities and their combined resource costs, allowing tied bottlenecks."""
    m,pr = c.m,c.pr
    toll = z['toll']/(c.a*m.ded)
    lam = np.maximum(0.,h-c.rho-m.slopes*(m.usable-c.r0))
    def entry(x,s):
        return -c.mu*c.r0*m.b/(1.+m.b)+.5*s*(c.r0**2-x**2)
    base = (m.other*(entry(own,m.slopes)-m.usable*lam)+m.ded*m.mix*entry(toll,c.st))/m.shares
    base -= np.array([pr['future_'+k] for k in production.ROUTES])
    # Allocate all rents to each possible bottleneck in turn for conservative component bounds.
    rent = (m.usable-toll<=EPS)*m.usable*m.ded*psi/m.shares
    grid = np.linspace(max(pr['capacity_floor'],max(c.a)),pr['capacity_ceiling'],P['subintervals']+1)
    lo,hi = grid[:-1,None],grid[1:,None]
    def slope(K):
        return m.cscale*(c.a/K)**(m.eta-1.)
    a,b = base-rent+slope(hi),base+slope(lo)
    small = np.maximum(0.,np.maximum(a,-b))
    large = np.maximum(abs(a),abs(b))
    lower = (c.a*slope(hi)/m.eta+lo*small**2/(2.*m.chi))@m.shares
    upper = (c.a*slope(lo)/m.eta+hi*large**2/(2.*m.chi))@m.shares
    old_upper = c.a+np.maximum(lo*b,hi*b)/m.chi
    return float(min(lower)),float(max(upper)),float(m.usable*max(old_upper@m.shares))


def audit(c,v,cc,plan,kappa,history):
    """Check simultaneous support, then bound the remaining two adjustment bills."""
    m,p,r,s = c.m,c.p,c.r,c.state
    Q,I,E,T = c.Q,c.I,c.E,v['toll']
    h,own,psi = c.dispatch(v)
    face = -s[11:14].sum()
    collateral = r['bond_price']*face-kappa*abs(s[14:16].sum())*v['spot']
    old_feed = s[25:27]-1.-c.rho[:2]/m.kR+c.O[:2]*own[:2]/m.feed0
    margin = dict(own=min(own),feed=min(1.+old_feed),unassigned=Q-T/m.tau,
                  residual=(1.-m.share)*(v['sales']+(1.-m.e)*v['due'])-m.tau*(1.-m.e)*v['due'],
                  prior_stock=v['prior_stock'],collateral=collateral)
    if history:
        margin.update(earlier_order=v['due']-(1.-m.late)*r['old_order'])
    def cell(x,cap,slope):
        return cap@(c.mu*c.r0/(1.+m.b)+c.mu*(x-c.r0)+.5*slope*(x-c.r0)**2)
    process = cell(own,c.O,m.slopes)+cell(T/(c.a*m.ded),c.a*m.ded*m.mix,c.st)
    ore = .5*(m.kB*s[25:27]**2+m.kR*(c.rho[:2]/m.kR)**2)@m.feed0
    build = s[8]*(r['pj_minus']+p.congestion*(s[9]+s[7])+.5*p.chi_j*s[8])+.5*m.change*(s[8]-s[7])**2
    stock = p.storage_linear*(I+E)+.5*p.storage_quadratic*I**2+.5*m.kI*(I-v['prior_stock'])**2
    extra = .5*(m.u*v['rush']**2+m.xi*(T-m.theta*Q)**2+p.adjustment_c*(s[5]-r['old_order'])**2)
    budget = v['output']-(cc.sum()+r['material_minus']*Q+process+ore+build+stock+extra)
    op_min,op_max,max_q = ramp_bounds(c,v,h,own,psi)
    mc = r['material_minus']+c.mu+h-m.theta*m.xi*(T-m.theta*Q)
    forcing = v['net']-v['wage']/p.al-mc+p.adjustment_q*r['bond_price']*(plan-Q)
    width,low,high = adjusted_cost(Q,forcing,p.adjustment_q,m.k,max_q if history else None)
    margin.update(old_output_plan=width,resource_shortfall=budget-op_min-low,
                  resource_surplus=op_max+high-budget)
    v.update(aggregate_toll_rent=psi,increment=h,collateral_gap=collateral,forcing=forcing,
             available=budget,cost_lower=op_min+low,cost_upper=op_max+high,
             minimum_margin=min(margin.values()))
    return production.screen(margin)

def independent(t,x,u,reverse_result=None):
    """Returns a nested record. Never collapse signed alternatives to a single assumed demand state."""
    r = rev.reconstruct(t,x,u)
    if reverse_result is not None:
        require(all(reverse_result[k]==r[k] for k in rev.FIELDS),'Consistent reverse parent input')
    m,p,s = t.m,t.m.p,x[0]
    def skip(reason,status='ineligible'):
        return dict(status=status,reason=reason,history_status=status,history_reason=reason,
                    registered_status=status,registered_reason=reason,branches={})
    if r['status']!='compatible':
        return skip('reverse_prerequisite')
    if r['stock_branch']!='interior':
        return skip('stock_corner')
    worker = rev.debt_branch(s[11],p.debt_floors[0])
    if worker!='interior':
        return skip('worker_'+worker,'ambiguous' if worker=='ambiguous' else 'ineligible')
    pr = production.independent(t,x,u,r)
    if pr['status']!='compatible':
        return skip('production_prerequisite')
    require(m.end==0 and m.now>0 and m.later>=0 and abs(m.now+m.later-1.)<STATE and
            p.shock_persistence[0]!=0 and p.shock_persistence[3]!=0 and 0<p.omega_bar<1 and
            0<p.labor_share<1.-p.alpha_s and p.alpha_s>0 and p.alpha_c>0 and p.epsilon>1. and
            min(*p.gamma,p.labor_weight,p.labor_elasticity_power,p.beta,p.collateral_bar)>0,
            'Positive timing, demand and Euler domains')
    rev.check(x[:,24],0.,STATE,'No second future announcement')
    rev.check(x[:,0]-s[23],m.eps[:,0]*m.now*m.primitive[0],STATE,'Inherited demand timing')
    lag = (x[:,3]-m.eps[:,3]*p.shock_scales[3])/p.shock_persistence[3]
    rev.check(lag,lag[0],STATE,'Inherited collateral state')
    kappa = p.collateral_bar*np.exp(lag[0])
    y = m.positive_anchor*np.exp(u[:,:24])
    gamma = np.asarray(p.gamma)
    mass = y[:,7:11]**(-gamma)
    cc = (r['bond_price']/(p.beta*mass.mean(0)))**(1./gamma)
    plan = mass[:,1]@y[:,0]/mass[:,1].sum()
    require(np.isfinite(np.r_[cc,plan,kappa]).all() and min(cc)>0,'Finite Euler consumption')
    curve = Curve(m,s,r,pr)
    out = {}
    for name,sign in ALTERNATIVES:
        demand = (s[23]-m.later*sign*m.primitive[0])/p.shock_persistence[0]
        omega = 1./(1.+(1.-p.omega_bar)/p.omega_bar*np.exp(-demand))
        trial = dict(omega=float(omega))
        try:
            with np.errstate(invalid='raise',over='raise',divide='raise'):
                v,stop = candidate(curve,omega,cc[0])
                if stop:
                    status,reason = stop
                else:
                    # A signed innovation alone imposes no transition before this parent.
                    status,reason = audit(curve,v,cc,plan,kappa,name in ('negative','positive'))
                    require(np.isfinite(list(v.values())).all(),'Finite candidate')
                    trial.update({k:float(val) for k,val in v.items()})
        except (ArithmeticError,ValueError,RuntimeError):
            status,reason = 'ambiguous','numeric_precision'
        out[name] = dict(trial,status=status,reason=reason)
    def summarize(values):
        status = union([v['status'] for v in values])
        reasons = {v['reason'] for v in values}
        return status,next(iter(reasons)) if len(reasons)==1 else 'alternative_news'
    status,reason = summarize([out[k] for k in ('negative_open','positive_open','initial')])
    original,original_reason = summarize([out[k] for k,_ in SIGNS])
    history,detail = summarize([out['negative'],out['positive']])
    return dict(status=status,reason=reason,history_status=history,history_reason=detail,
                registered_status=original,registered_reason=original_reason,
                consumption=cc.tolist(),branches=out)


def positive(t,x,u,current,choice):
    result = independent(t,x,u,rev.positive(t,x,u,current,choice))
    m,p = t.m,t.m.p
    z = t.allocation(current,choice)
    old = current[0]
    sign = (old[0]-old[23])/(m.now*m.primitive[0])
    name = next(k for k,i in SIGNS if abs(sign-i)<=STATE)
    v = result['branches'][name]
    require(result['status']==v['status']=='compatible','Known predecessor must survive '+v['reason'])
    if name!='initial':
        relaxed = result['branches'][name+'_open']
        require(relaxed['status']=='compatible' and relaxed['cost_lower']<=v['cost_lower']+EPS
                and relaxed['cost_upper']>=v['cost_upper']-EPS,'Signed initialization contains its history')
        for key in ('omega','net','wage','output','toll','available'):
            rev.check(relaxed[key],v[key],STATE,'Same economics before the earlier history checks')
    observed = dict(net=z['spot'][0]-m.share*z['U'][0],prior_stock=old[18],toll=z['toll'][0],
                    spot=z['spot'][0],due=old[19],sales=z['ds'][0],wage=z['w'][0],
                    omega=z['omega'][0],output=z['output'][0],rush=z['hurry'][0],
                    aggregate_toll_rent=m.mix@z['mult'][0,3:],
                    forcing=p.adjustment_q*(x[0,4]-old[4])+m.k*(x[0,4]-old[17]))
    cap = z['capacity'][0]
    bill = m.shares@(m.cscale*cap*(x[0,20:23]/cap)**m.eta/m.eta+
                     .5*m.chi*(x[0,20:23]-old[20:23])**2/cap)
    bill += .5*(p.adjustment_q*(x[0,4]-old[4])**2+m.k*(x[0,4]-old[17])**2)
    errors = [abs(v[key]-val) for key,val in observed.items()]
    errors.extend((max(abs(z['consumption'][0]-result['consumption'])),abs(v['available']-bill),
                   max(0.,v['cost_lower']-bill,bill-v['cost_upper'])))
    require(max(errors)<=EPS,'Known decision, Euler and budget replay')
    return dict(history_status=result['history_status'],branch=name,max_error=float(max(errors)),
                binding=bool(min(z['space'][0])<=EPS),**v)


def controls(study,version,ix,mode,cert):
    engine = rev.original.s
    t = engine.system(study,ix,mode,version)
    folder = engine.folder(study/'实据校核_20261225'/'提前兑现A',ix,mode,5)
    receipt,states,choices = engine.read_solution(t,folder,5)
    case = next(c for c in cert['cases'] if (c['ix'],c['mode'],c['depth'])==(ix,mode,5))
    require(case['passed'] and receipt['artifact']==case['artifact'],'Certified #441 tree')
    rows = []
    for layer in (0,1):
        for node in range(8**layer):
            current,choice = states[layer][[node]],choices[layer][[node]]
            descendants = slice(8*node,8*(node+1))
            z = t.allocation(current,choice)
            signed = rev.original.verify.timed.transition(t,current,z)[0]
            rev.check(signed[1::2],states[layer+1][descendants],STATE,'Saved #441 descendants')
            rev.check(signed,t.m.successors(current,z)[0],STATE,'Both collateral signs')
            u = np.repeat(choices[layer+1][descendants],2,axis=0)
            rows.append(dict(ix=ix,mode=mode,layer=layer,node=node,**positive(t,signed,u,current,choice)))
    return rows


def run(study,version,dest):
    cert = rev.original.validate(read(rev.original.s.OUT))
    rows = [row for ix,mode in rev.parent.r.keys() for row in controls(study,version,ix,mode,cert)]
    require(len(rows)==36,'All 36 predecessor positive controls')
    summary = dict(n=len(rows),status=dict(Counter(row['status'] for row in rows)),
                   branches=dict(Counter(row['branch'] for row in rows)),
                   binding_parents=sum(row['binding'] for row in rows),
                   max_error=max(row['max_error'] for row in rows))
    record = dict(id=P['id'],controls=summary,sha256_lf=fingerprints(FILES))
    return finish(private_directory(dest),record,{'controls.csv':rows})


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--study',required=True,type=Path)
    cli.add_argument('--version',required=True,choices=['A','B'])
    cli.add_argument('--dest',required=True,type=Path)
    print('Positive controls',run(**vars(cli.parse_args()))['controls'])
