"""Independent branch audit and finite differences for the operating alternatives."""
import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np

from model.dsge.residuals import evaluate
from model.dsge.shocks import mappings
from model.dsge.state import Branch, Choice

from . import operations_grid as grid
from .record import (VERIFY, check_hashes, close, fingerprints, finish, private_directory,
                     read, require, write_json)

op = grid.op
OUT = VERIFY/'lc_evidence_operations_audit_20261220.json'
FILES = [*grid.FILES,grid.OUT,Path(__file__).resolve()]


def unpack(m,x,z,i):
    a = {k:v[i] for k,v in z.items()}
    sh = a['shadow']
    state = replace(m.unpack_state(x),inventory_prev=x[18])
    c = Choice(a['q'],a['j'],a['ds'],a['c'],a['inv'],a['consumption'],a['nw'],a['nd'],a['n0'],
               a['w'],a['spot'],a['forward'],a['p0'],a['pb'],a['y0'],a['yb'],a['output'],
               1/a['bond_price'],a['next_bonds'],a['h'],sh[0],sh[1:3],sh[3:])
    return state,c


def audit(m,x,control):
    """Full native kernel and accounting, explicit candidate edits from physical flows.

    Use the same frozen rule for current and future decisions. Retain even
    redundant price/wealth and resource identities. The interior Euler gap
    is checked unmultiplied as well as in complementarity form.
    """
    p = m.p
    a,d = p.inventory_survival,m.share
    z = control(x)
    nxt = m.successors(x,z)
    y = nxt.reshape(-1,m.ns)
    g = control(y)
    def short(s,c):
        prior = a*s.inventory_prev
        return d*(c.q+prior-c.inventory)-prior
    def rush(s,c):
        return m.u*max(0.,short(s,c))
    for i,xi in enumerate(x):
        s,c = unpack(m,xi,z,i)
        b = [Branch(prob,eps,*unpack(m,nxt[i,j],g,i*16+j))
             for j,(prob,eps) in enumerate(zip(m.prob,m.eps,strict=True))]
        v = evaluate(s,c,b,p)
        require(not v['domain_errors'],str(v['domain_errors']))
        r = v['residuals'].copy()
        schedule = z['planned'][i]
        if m.notice:
            news = replace(s,z=np.r_[xi[-1],s.z[1:]])
            w = mappings(news,p)['omega']
            r['E37.CES_demand_0'] = c.output_0-(1-w)*c.price_0**-p.epsilon*c.output
            r['E37.CES_demand_B'] = c.output_b-w*c.price_b**-p.epsilon*c.output
            t = 1-p.epsilon
            r['E37.CES_price_index'] = ((1-w)*c.price_0**t+w*c.price_b**t)**(1/t)-1
            r['notice'] = abs(nxt[i,:,-1]-xi[0]).max()
        weights = np.array([l.probability*p.beta*(l.choice.consumption[1]/c.consumption[1])**-p.gamma[1]
                            for l in b])
        r['S_forecast'] = weights@[schedule-l.choice.q for l in b]
        r['S_transition'] = abs(nxt[i,:,17]-schedule).max()
        r['I_transition'] = abs(nxt[i,:,18]-c.inventory).max()
        r['E09.production_foc'] -= d*rush(s,c)+m.k*(c.q-xi[17])
        gap = c.spot-d*rush(s,c)+p.storage_linear+p.storage_quadratic*c.inventory
        gap -= a*(weights@[l.choice.spot+(1-d)*rush(l.state,l.choice) for l in b])
        r['E24.inventory.dual_violation'] = min(gap,0.)
        r['E24.inventory.complementarity'] = gap*c.inventory
        if m.carry:
            r['inventory_interior'] = gap
        cost = (m.u*max(0.,short(s,c))**2+m.k*(c.q-xi[17])**2)/2
        r['E33.budget_I'] += cost
        r['E38.final_resources_redundant_audit'] -= cost
        r['settlement'] = max(z.get('settlement_error',np.zeros(len(x)))[i],
                        g.get('settlement_error',np.zeros(len(y)))[16*i:16*(i+1)].max())
        require(np.isfinite(list(r.values())).all(),'Nonfinite')
        name = max(r,key=lambda k:abs(r[k]))
        yield dict(peak=float(abs(r[name])),binding=name,inventory=float(gap),
                   resource=float(r['E38.final_resources_redundant_audit']),
                   settlement=float(r['settlement']),original=float(v['max_abs_residual']),
                   min_i=float(min([c.inventory]+[l.choice.inventory for l in b])),
                   early=float(min([short(s,c)]+[short(l.state,l.choice) for l in b])),
                   slack=float(v['diagnostics']['collateral_slack']),
                   min_wealth=float(v['diagnostics']['min_successor_F_net_worth']),
                   raw={k:float(t) for k,t in r.items()})


def derivatives(m,h,step):
    ref = h['solution']
    dr = ref['derivatives']
    center = m.moving_center(h['coefficients'])
    n = m.ns+m.npositive
    z = np.eye(2*n)*step
    data = np.vstack((z,-z))
    def at(arr):
        x = center + arr[:,:m.ns]*m.scale
        y = m.positive_anchor*np.exp(arr[:,m.ns:])
        return x,m.recover(x,y,np.tile(ref['holdings'],(len(x),1)))
    x,w = at(data[:,:n])
    _,g = at(data[:,n:])
    f = {k:v[:,None,...] for k,v in g.items()}
    eq = m.conditions(x,w,f,True,np.ones(1)).reshape(len(x),-1)[:,np.r_[0:11,13:m.nu]]
    tx = (m.prob@m.successors(x,w)-center)/m.scale
    def jac(v):
        return ((v[:2*n]-v[2*n:])/(2*step)).T
    return np.r_[(jac(eq)-np.hstack([dr[k] for k in ('fx','fy','fxp','fyp')])).ravel(),
                 (jac(tx)[:,:n]-np.hstack([dr['tx'],dr['ty']])).ravel()]


def differences(m,h):
    # Keep coarse truncation error and test convergence with a second stencil.
    a,b,c = [derivatives(m,h,s) for s in (1e-4,5e-5,1e-5)]
    return [float(abs(t).max()) for t in (a,b,c,(4*b-a)/3)]


def path_gap(m,h,tape):
    # Tangent to the conditional Euler gap, not a nonlinear path certificate.
    s = h['solution']
    center = m.moving_center(h['coefficients'])
    def margin(dx):
        def obs(z):
            x = center + z*m.scale
            y = m.positive_anchor*np.exp(s['policy']@z)
            return m.recover(x[None],y[None],s['holdings'][None])
        today = obs(dx)
        nxt = {k:v[:,None] for k,v in obs(s['transition']@dx).items()}
        return m.extras(today,nxt,np.ones(1))[1]
    v = op.re.complex_jacobian(margin,np.zeros(m.ns))[0]
    x = np.zeros((len(tape),m.ns))
    ans = []
    for col in tape.T:
        x = x@s['transition'].T
        x[:,:4] += m.eps[col]*np.array(m.p.shock_scales)/m.scale[:4]
        ans.append(x@v+m.anchor_check['gap'])
    return float(np.min(ans)),float(np.max(ans))


def validate(v):
    check_hashes(v,FILES)
    source = grid.validate(read(grid.OUT))
    require([item['id'] for item in v['checks']]==list(range(36)),'Grid coverage')
    for item,t in zip(v['checks'],source['cases'],strict=True):
        require(max(item['finite'][2:])<2e-7 and item['finite'][1]<item['finite'][0] and item['minimum_urgency']>0 and
                item['raw_failures']==16 and item['peak']>op.PLAN['raw_limit'],'Independent checks')
        require(item['gap'][0]>0 if not t['anchor']['inventory'] else max(map(abs,item['gap']))<1e-10,
                'Inventory tangent')
        for key in ('independent','free'):
            w = item[key]
            G = np.array(w['matrices'])
            v0 = np.array(w['support'])
            e = np.einsum('i,ijk->jk',v0,G)
            dev = np.linalg.eigvalsh(e)[-1] if key=='free' else e.diagonal().max()
            require(abs(v0).sum()<=1+1e-12 and dev<=1e-12,'Certificate')
            close(v0@source['empirical']['standardized'],t['moments'][key][0],2e-7)
    return v


def run(out):
    source = grid.validate(read(grid.OUT))
    target = np.array(source['empirical']['standardized'])
    plan = op.PLAN
    tape = np.random.default_rng(plan['seed']).integers(16,size=(plan['paths'],plan['periods']))
    log,items = [],[]
    for t in source['cases']:
        m,h,_ = op.solve(t['design'])
        fd = differences(m,h)
        x = np.tile(m.moving_center(h['coefficients']),(16,1))
        x[:,:4] += m.eps*np.array(m.p.shock_scales)
        errors = list(audit(m,x,lambda x:m.controls(h['coefficients'],x)))
        result = dict(id=t['id'],finite=fd,peak=max(v['peak'] for v in errors),
                      minimum_urgency=min(v['early'] for v in errors),gap=path_gap(m,h,tape),
                      raw_failures=sum(v['peak']>plan['raw_limit'] for v in errors))
        ir,_ = grid.loadings(m,h)
        a,b = grid.lag.g.loads(ir,34,69)
        g = grid.lag.forms(a[:,:,:3]/source['empirical']['p'],b[:,:,:3]/source['empirical']['q'])
        for key in ('independent','free'):
            w = grid.lag.solve(g,target,key)
            result[key] = dict(support=w['support'],matrices=g.tolist())
        items.append(result)
        for i,r in enumerate(errors):
            log.append(dict(case=t['id'],branch=i,**r))
    rec = validate(dict(sha256_lf=fingerprints(FILES),checks=items))
    return finish(private_directory(out),rec,{'branch.csv':log})


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--out',type=Path)
    cli.add_argument('--publish',action='store_true')
    opt = cli.parse_args()
    require(not opt.publish or opt.out,'Recompute before publishing')
    rec = run(opt.out) if opt.out else validate(read(OUT))
    if opt.publish:
        write_json(OUT,rec)
    print(len(rec['checks']),max(max(t['finite'][2:]) for t in rec['checks']))
