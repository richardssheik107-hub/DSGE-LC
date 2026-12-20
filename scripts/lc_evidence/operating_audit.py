"""Independent checks of operating-line derivatives and the joint resource constraint."""
from pathlib import Path
import numpy as np
from . import operating_ratios as rat, reserved_audit as old
from .record import require

jets = rat.jets
FILES = list(dict.fromkeys([*jets.FILES,*old.FILES,Path(rat.__file__).resolve(),Path(__file__).resolve()]))


def cost(m,x,z):
    """Rebuild expenses and derivatives from levels, without the policy's line_cost."""
    K = x[:,6]+x[:,9:11]@m.p.ramp_weights
    A = z['active']
    q = z['q']
    prev = x[:,-1]
    dj = z['j']-x[:,8]
    run = m.p.alpha_q*q*(q/A)**m.b/(1+m.b)
    on = m.cscale*A*(A/K)**(m.eta-1)/m.eta
    switch = .5*m.chi*(A-prev)**2/K
    reference = m.p.alpha_q*q*(q/K)**m.p.nu_q/(1+m.p.nu_q)
    return dict(extra=run+on+switch-reference+.5*m.change*dj**2,
                rent=((m.eta-1)*on+switch-m.p.nu_q*reference)/K,
                marginal=((1+m.b)*run-(1+m.p.nu_q)*reference)/q,
                effort=(m.eta*on-m.b*run)/A,
                adjust=m.chi*(A-prev)/K,charge=m.change*dj,
                lower=A-q,upper=K-A)


def audit(m,x,policy,today=None):
    require(m.l==2 and m.ns==21 and m.npositive==20 and not m.delayed,'Operating branch')
    x = np.atleast_2d(x)
    z = policy(x) if today is None else today
    y = m.successors(x,z)
    n,w = y.shape[:2]
    flat = y.reshape(-1,m.ns)
    f = policy(flat)
    now,future = cost(m,x,z),cost(m,flat,f)

    def reuse(points):
        require(np.array_equal(points,flat),'Successor mismatch')
        return f

    weights = m.p.beta*m.prob*(f['consumption'][:,1].reshape(n,w)/z['consumption'][:,1,None])**(-m.p.gamma[1])
    later = np.sum(weights*future['adjust'].reshape(n,w),axis=1)
    for i,base in enumerate(old.audit(m,x,reuse,z)):
        a = i*w
        block = slice(a,a+w)
        r = base['raw'].copy()
        r['E09.production_foc'] -= now['marginal'][i]
        r['E14.mature_envelope'] -= now['rent'][i]
        for j,v in enumerate(m.p.ramp_weights):
            r[f'E14.ramp_envelope_{j}'] -= v*now['rent'][i]
        r['E15.construction_envelope_1'] -= now['charge'][i]
        gap = r['E16.investment.complementarity']/z['j'][i]+now['charge'][i]
        r['E16.investment.dual_violation'] = min(gap,0.)
        r['E16.investment.complementarity'] = z['j'][i]*gap
        r['investment_interior'] = gap
        r['activation'] = now['effort'][i]+now['adjust'][i]-later[i]
        r['A_transition'] = np.max(abs(y[i,:,20]-z['active'][i]))
        r['J_transition'] = np.max(abs(y[i,:,8]-z['j'][i]))
        r['E33.budget_I'] += now['extra'][i]
        r['E38.final_resources_redundant_audit'] -= now['extra'][i]
        for name,delta in (('marginal','delta_MC'),('rent','delta_rent'),('charge','dJ')):
            r['current_'+name] = z[delta][i]-now[name][i]
            r['next_'+name] = np.max(abs(f[delta][block]-future[name][block]))
        slack = min([base['floor']]+[min(now[k][i],min(future[k][block])) for k in ('lower','upper')])
        require(np.isfinite([*r.values(),slack]).all(),'Nonfinite')
        cond = max(r,key=lambda k:abs(r[k]))
        yield dict(base,peak=float(abs(r[cond])),binding=cond,raw={k:float(v) for k,v in r.items()},
                   floor=float(slack),resource=float(r['E38.final_resources_redundant_audit']))
