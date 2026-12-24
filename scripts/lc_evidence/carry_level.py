"""221. Joint stationary re-solve and finite-window local diagnostics for the G6 carrying charge.

Keep the reference throughput units, processing curves, ore targets and inventory
adjustment coefficient. No frozen policy or measured monthly path enters the solve.
"""
import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

from model.dsge import linear_re as re
from model.dsge.steady_state import stationary_queues
from . import feed_audit as fa, long_market as lm, storage_scale as scale
from .record import (VERIFY, check_hashes, digest, fingerprints, private_directory,
                     read, require, write_json)

KEY='same_all_peak_4_joint_buffer'
OUT=VERIFY/'lc_evidence_carry_level_20261224.json'
FILES=list(dict.fromkeys([*scale.FILES, scale.OUT, Path(__file__).resolve()]))
PLAN=dict(key=KEY, cases=['reference', 'linear_quote', 'zero_linear', 'proportional'],
          groups=lm.PLAN['groups'], starts=lm.STARTS['early_fixed']+lm.STARTS['late_fixed'],
          measures=lm.mj.METRICS, shares=[0.,.5,1.], horizon=120,
          comparison='Separate deterministic steady states, 27-state tangent, same draws as 215. '
                     'No initial stock windfall. Level sensitivities, not a measured cost calibration.')
NAMES=['spot','q','inv','earmarked','client','physical','c','hurry','forward','basis','half']
TOL=1.e-8


def rates(name, m, share=None):
    source=read(scale.SRC)['case']
    theta=source['days']*source['daily']/source['spot']
    if name=='proportional':
        return .02*share,.05*share,theta
    return dict(reference=.02,linear_quote=m.c0.spot*theta,zero_linear=0.)[name],.05,theta


def change(m, g1, g2):
    # Both the prepaid customer's per-unit custody cost and the producer's
    # marginal carrying cost use g1. No modification to core parameters on disk.
    m.base_model.p=replace(m.p,storage_linear=g1,storage_quadratic=g2)
    m.base_model.charge_store=g1


def anchor(m, v):
    """Reduce the stationary system to 24 positive control coordinates."""
    p=m.p
    y=m.positive_anchor*np.exp(v)
    x=m.center.astype(y.dtype)
    x[4], x[5]=y[0], y[2]
    mature, build, ramp=stationary_queues(y[1],p)
    x[6:11]=np.r_[mature,build,ramp]
    x[14:16]=0.
    x[16:23]=np.r_[y[5],y[16],y[17]-m.qref,y[2],y[19:22]]
    # At stationarity, rho+kB*end=beta*rho. With this starting stock the
    # residual of the two reserve equations measures arrivals minus use.
    x[25:]=(p.beta-1)*m.kR*np.log(y[22:])/m.kB
    z=m.recover(x[None],y[None],np.zeros((1,3)))
    e=m.conditions(x[None],z,{k:u[:,None] for k,u in z.items()},False,np.ones(1))
    eq=e[np.r_[0:11,13:m.nu]]
    # Two redundant portfolio-price differences drop out at zero risk.
    # Replace three copies of the riskless Euler equation by stationary
    # budgets. Preserve bond clearing, the original asset distribution and F=P.
    eq[7:10]=z['next_bonds'][0,:3]-x[11:14]
    return x,y,z,eq


class PortfolioView:
    """Evaluate wealth constraints and price exposure at the new spot.

    The production factory's c0 still defines the physical units in feed_audit.
    Delegating recovery keeps all of those technology coefficients fixed.
    """
    def __init__(self,m):
        self.model=m
        y=m.positive_anchor
        self.c0=replace(m.c0,spot=y[4],forward=y[5],next_bonds=np.array(m.p.anchor_bonds))

    def __getattr__(self,key):
        return getattr(self.model,key)


def recenter(name):
    m=fa.fj.model(fa.fj.CASES[KEY])
    fa.check_model(m)
    require((m.p.storage_linear,m.p.storage_quadratic,m.charge_store)==(.02,.05,.02),
            'Common G6 starting point')
    proportional=name=='proportional'
    initial=np.zeros(m.npositive)
    if proportional:
        initial=np.r_[initial, np.log(.05)]

    def fn(v):
        g1,g2,target=rates(name,m,np.exp(v[-1]) if proportional else None)
        change(m,g1,g2)
        _,y,z,eq=anchor(m,v[:24])
        return np.r_[eq,(g1+g2*z['inv'][0])/y[4]-target] if proportional else eq

    # g1, g2 can vary in the last column of this Jacobian. The model uses
    # real-only parameter containers, so use symmetric differences here.
    root=least_squares(fn,initial,jac='3-point',xtol=1.e-13,ftol=1.e-13,gtol=1.e-13)
    norm=float(max(abs(fn(root.x))))
    require(root.success and norm<1.e-10,'Stationary system')
    prior=anchor(m,np.zeros(24))[-1]
    x,y,z,_=anchor(m,root.x[:24])
    m.center,m.positive_anchor=x,y
    m.hedge_scale=float(y[0])
    # c0 is the common technology reference. No construction-stage recentering.
    return m,dict(nfev=int(root.nfev), norm=norm, prior_error=float(max(abs(prior))),
                  old_inventory_error=float(prior[17]),old_prepaid_error=float(prior[18]))


def stock_levels(m,z):
    p=m.p
    def first(k):
        return float(z[k][0])
    P,Q,I,rush,C=map(first,['spot','q','inv','hurry','c'])
    paid=first('earmarked')+first('client')
    H=p.storage_linear+p.storage_quadratic*I
    service=m.u*rush*(m.share+p.beta*p.inventory_survival*(1.-m.share))
    require(abs(service-H-P*(1-p.beta*p.inventory_survival))<1.e-10,'Carry and rush identity')
    return dict(spot=P,q=Q,inv=I,prepaid=paid,orders=C,hurry=rush,physical=paid+I,
                rush_coefficient=float(m.u),rush_expense=float(.5*m.u*rush**2),
                point_price=first('point_price'),advance=first('advance_price'),
                free_months=I/Q,physical_months=(paid+I)/Q,hurry_rate=rush/Q,
                linear=float(p.storage_linear),quadratic=float(p.storage_quadratic),
                storage=first('storage'),custody=float(m.charge_store*paid),
                H_price=H/P,rush_value=service/P,forward=first('forward'),
                raw_buy=z['raw_buy'][0].tolist(),raw_end=z['raw_end'][0].tolist(),
                adjust=float(m.kI),route_fees=[m.kB,m.kR],feed=m.feed0.tolist(),
                toll_share=float(m.ded),reserve_cost=first('raw_cost'))


def solve(name):
    m,check=recenter(name)
    result=re.select_portfolio(PortfolioView(m))
    sol=result['solution']
    h=sol['holdings']
    m.center[m.hslice]=h[:2]
    x=m.center[None]
    z=m.recover(x,m.positive_anchor[None],h[None])
    cur=fa.detail(m,x,z)
    f={k:u[:,None] for k,u in z.items()}
    res=m.conditions(x,z,f,False,np.ones(1))
    gap=m.prob@m.successors(x,z)[0]-x[0]
    radius=np.abs(sol['closed_eigenvalues'])
    check.update(steady=float(max(abs(res))),transfer=float(max(cur['peak'])),
                 floor=float(min(cur['floor'])),transition=float(max(abs(gap))),
                 collateral=float(result['zero_risk_anchor_collateral_slack']),
                 variance=float(result['pricing']['conditional_spot_variance']),
                 portfolio=float(result['portfolio_scaled_residual']),
                 linear_error=float(sol['linear_equation_max_residual']),
                 radius=float(max(radius)),neutral=int(sum(abs(sol['closed_eigenvalues']-1)<2.e-7)),
                 holdings=h.tolist(),root_ok=bool(result['portfolio_solver_success']))
    require(max(check[k] for k in ['steady','transfer','transition','linear_error'])<1.e-9 and
            min(check[k] for k in ['collateral','floor','variance'])>0. and
            check['portfolio']<1.e-7 and check['radius']<1.00002 and check['neutral']==3,
            'Steady state and tangent')
    return m,sol,check,stock_levels(m,z)


def decision(m,s,x):
    v=(x-m.center)/m.scale
    y=m.positive_anchor*np.exp(v@s['policy'].T)
    h=np.tile(s['holdings'],(len(v),1))
    return m.recover(x,y,h)


def full_residual(m,s):
    """Retain all 16 first decisions and all 256 children at original scale."""
    def policy(x):
        z=decision(m,s,x)
        old=np.column_stack([x[:,14:16],-x[:,14:16].sum(1)])
        z['settlement_error']=abs((old*(z['spot']-x[:,16])[:,None]).sum(1))
        return z
    x=np.tile(m.center,(16,1))
    x[:,:4]+=m.eps*m.p.shock_scales
    checks=list(fa.audit(m,x,policy))
    return dict(peaks=[float(r['peak']) for r in checks],binding=[r['binding'] for r in checks],
                failures=sum(r['peak']>TOL for r in checks),peak=max(r['peak'] for r in checks),
                floor=min(r['floor'] for r in checks),settlement=max(r['settlement'] for r in checks),
                inventory=max(abs(r['inventory']) for r in checks),
                resource=max(abs(r['resource']) for r in checks))


def observed(m,s,v):
    z=decision(m,s,m.center+v*m.scale)
    cols={k:np.log(z[k]) for k in NAMES[:-2]}
    cols['basis']=cols['forward']-cols['spot']
    cols['half']=np.log(z['inv']+.5*(z['earmarked']+z['client']))
    return np.column_stack([cols[k] for k in NAMES])


def derivatives(m,s):
    n=m.ns
    D=1.e-20
    J=observed(m,s,np.eye(n)*D*1j).imag.T/D
    a=m.center+m.scale*np.eye(n)*D*1j
    z=decision(m,s,a)
    shift=(m.successors(a,z).mean(1).imag/m.scale).T/D
    errors=[float(abs(shift-s['transition']).max()),
            float(abs(J[8]-J[0]@s['transition']).max())]
    def residual(v):
        x=m.center+m.scale*v
        z=decision(m,s,x)
        nx=m.successors(x,z).mean(1)
        nxt=decision(m,s,nx)
        f={k:w[:,None] for k,w in nxt.items()}
        return m.conditions(x,z,f,False,np.ones(1))
    jac=residual(1j*D*np.eye(n)).imag/D
    errors.append(float(abs(jac).max()))
    for d in (1.e-3,1.e-4):
        v=np.eye(n)*d
        errors.append(float(abs((residual(v)-residual(-v))/(2*d)).max()))
        errors.append(float(abs((observed(m,s,v)-observed(m,s,-v)).T/(2*d)-J).max()))
    require(max(errors)<1.e-7, 'Raw derivative or price forecast')
    return J,errors


def responses(m,s,J):
    state=np.eye(m.ns,4)*(np.array(m.p.shock_scales)/m.scale[:4])
    out=[]
    for _ in range(PLAN['horizon']):
        out.append(J@state)
        state=s['transition']@state
    ir=np.array(out)
    require(np.max(abs(ir[:,:,3]))<1.e-12,'Slack collateral')
    np.testing.assert_allclose(ir[:-1,8],ir[1:,0],atol=1.e-12,rtol=0.)
    return ir


def draws(group):
    # t=0 is a deterministic steady state. Use tape[t] for the t to t+1 innovation.
    signs=lm.lr.tapes(group)
    require(np.array_equal(signs,read(lm.lr.OUT)[group]['tape']), 'Matched primitive tape')
    return signs


def paths(ir,eps,tape):
    n,t=tape.shape
    response=np.zeros((n,t,len(NAMES)))
    u=eps[tape]
    for j in range(1,t):
        response[:,j,:]=np.einsum('tks,nts->nk',ir[:j],u[:,j-1::-1,:])
    return response


def impact(m,ir,a):
    # At first order, averaging the other three independent signs isolates
    # one column. Report changes in physical levels, not just log responses.
    response=m.eps@ir[0].T
    out={}
    for j,name in enumerate(m.p.shock_names):
        mean=response[m.eps[:,j]==1].mean(axis=0)
        np.testing.assert_allclose(mean,ir[0,:,j],rtol=0,atol=1.e-15)
        out[name]={k:float(a[k]*mean[NAMES.index(k)]) for k in
                   ('spot','q','inv','hurry','forward','physical')}
        out[name].update(orders=float(a['orders']*mean[6]),log_basis=float(mean[9]))
    return out


def support(m,s,J,tape,log_devs):
    # Reconstruct the first-order state by transition. Check the local
    # interior branch with the raw level ledgers at these states, without
    # feeding their higher-order terms back into the linear experiment.
    n,t=tape.shape
    path=np.zeros((n,t,m.ns))
    shock=m.eps[tape]*np.array(m.p.shock_scales)/m.scale[:4]
    for j in range(1,t):
        path[:,j]=path[:,j-1]@s['transition'].T
        path[:,j,:4]+=shock[:,j-1]
    err=float(abs(path@J.T-log_devs).max())
    x=m.center+path.reshape(-1,m.ns)*m.scale
    z=decision(m,s,x)
    cur=fa.detail(m,x,z)
    require(err<1.e-12,'First-order state recursion')
    return dict(points=len(x),gap=err,floor=float(cur['floor'].min()),
                outside=int(np.sum(cur['floor']<=0.)),
                raw_stock_min=float(1.+z['raw_end'].min()),
                rush_min=float(z['hurry'].min()),free_min=float(z['inv'].min()))


def series(dev,stock,t):
    a=dev[:,t:t+16,:]
    return np.stack([np.diff(a[:,:,j],axis=1) for j in (0,1,stock)]+[a[:,1:,9]],axis=-1)


def summary(d, limits):
    metrics=lm.mj.profiles(d)
    lo,hi=limits
    return dict(n=len(metrics),median=np.median(metrics,axis=0).tolist(),
                partial=[float(min(metrics[:,6])),float(max(metrics[:,6]))],
                inside=int(((metrics[:,6]>=lo)&(metrics[:,6]<=hi)).sum()))


def compare(history,limits):
    scores={}
    for tag,starts in [('early',PLAN['starts'][:2]),('late',PLAN['starts'][2:])]:
        scores[tag]={}
        for stock in ('inv','half','physical'):
            obs=np.concatenate([series(history,NAMES.index(stock),t) for t in starts])
            scores[tag][stock]=summary(obs,limits)
    return scores


def validate(v):
    check_hashes(v,FILES)
    require(v['plan']==PLAN and list(v['cases'])==PLAN['cases'] and not v['estimated']
            and not v['nonlinear'] and v['bounds']==read(lm.OUT)['bounds']['partial'],'Scope')
    g=read(scale.SRC)['case']
    unit=g['daily']*g['days']/g['spot']
    base=v['cases']['reference']['anchor']
    for name,r in v['cases'].items():
        a,q,b=r['anchor'],r['quality'],r['residual']
        require(0.<a['inv']<a['physical'] and a['hurry']>0 and min(a['raw_buy'])>0 and
                min(a['raw_end'])>-1 and a['route_fees']==base['route_fees'] and
                a['adjust']==base['adjust'] and a['toll_share']==base['toll_share']
                and a['feed']==base['feed'],'Physical benchmark')
        require(q['neutral']==3 and q['radius']<1.00002 and q['root_ok'] and
                min(q['variance'],q['collateral'],q['floor'])>0 and
                max(q[k] for k in ('norm','steady','transition','transfer','linear_error'))<1.e-9 and
                max(*q['derivatives'],q['portfolio'])<1.e-7,'Steady and first order')
        require(len(b['peaks'])==len(b['binding'])==16 and max(b['peaks'])==b['peak'] and
                sum(y>TOL for y in b['peaks'])==b['failures'],'Full branch count')
        support_data=r['support']
        require(support_data['points']==48*120 and support_data['gap']<1.e-12 and
                (support_data['floor']>0.)==(support_data['outside']==0),'First-order support')
        for u in r['impact'].values():
            np.testing.assert_allclose(u['log_basis'],(u['forward']-u['spot'])/a['spot'],
                                       atol=1.e-13,rtol=0.)
        np.testing.assert_allclose([a['advance'],a['rush_expense'],a['storage']],
                    [a['point_price']-.25*a['rush_coefficient']*a['hurry']+a['linear'],
                     .5*a['rush_coefficient']*a['hurry']**2,
                     a['linear']*a['inv']+.5*a['quadratic']*a['inv']**2],atol=1.e-13,rtol=0.)
        require(0<=b['failures']<=16 and (b['failures']==0)==(b['peak']<=TOL)
                and b['floor']>0 and b['settlement']<1.e-12,'No nonlinear certification')
        np.testing.assert_allclose([a['H_price']+.0199,a['physical'],a['custody'],a['spot'],
                                    q['old_prepaid_error'],q['old_inventory_error']],
                                   [a['rush_value'],a['inv']+a['prepaid'],a['linear']*a['prepaid'],
                                    a['forward'],.25/.99*(a['linear']-.02),
                                    a['linear']-.02+(a['quadratic']-.05)*base['inv']],atol=1.e-10,rtol=0.)
        if name=='proportional':
            require(abs(a['H_price']-unit)<1.e-10 and abs(a['linear']/.02-a['quadratic']/.05)<1.e-10,
                    'Joint scaling')
        else:
            require(a['quadratic']==.05 and a['linear']==dict(reference=.02,zero_linear=0.,
                    linear_quote=base['spot']*unit)[name],'Shared linear cost')
        for k,n in [('early',96),('late',144)]:
            for stock in ('inv','half','physical'):
                u=r['windows'][k][stock]
                lo,hi=u['partial']
                require(u['n']==n and 0<=u['inside']<=n and
                        -1.00000001<=lo<=u['median'][6]<=hi<=1.00000001 and
                        len(u['median'])==11 and min(u['median'][7:])>0,'All comparison points')
    return v


def run(out):
    private_directory(out)
    check_hashes(read(scale.OUT),scale.FILES)
    limits=read(lm.OUT)['bounds']['partial']
    v=dict(plan=PLAN,sha256_lf=fingerprints(FILES),bounds=limits,cases={},estimated=False,nonlinear=False)
    for name in PLAN['cases']:
        m,s,q,a=solve(name)
        J,q['derivatives']=derivatives(m,s)
        ir=responses(m,s,J)
        tape=np.concatenate([draws(g) for g in PLAN['groups']])
        panels=paths(ir,m.eps,tape)
        path=out/(name+'.npz')
        with path.open('xb') as stream:
            np.savez(stream,impact=ir,log_deviations=panels,observables=J,policy=s['policy'],
                     transition=s['transition'],center=m.center,controls=m.positive_anchor,
                     scale=m.scale,holdings=s['holdings'],eps=m.eps)
        r=v['cases'][name]=dict(quality=q,anchor=a,residual=full_residual(m,s),
                                impact=impact(m,ir,a),support=support(m,s,J,tape,panels),
                                windows=compare(panels,limits),archive=digest(path))
        print(name,q['derivatives'],r['windows']['early']['half'],flush=True)
    write_json(out/'audit.json',validate(v))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,required=True)
    run(p.parse_args().out)
