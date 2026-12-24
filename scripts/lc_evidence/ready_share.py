"""223. Fixed production technology, six advance fractions, including binding-stock tangents."""
import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

from . import carry_level as cl, feed_common as fc, market_joint as mj
from .record import (VERIFY, check_hashes, digest, fingerprints, private_directory,
                     read, require, write_json)

OUT = VERIFY/'lc_evidence_ready_share_20261224.json'
FILES = list(dict.fromkeys([*cl.FILES, cl.OUT, *fc.FILES, fc.OUT, *mj.FILES, mj.OUT,
                            Path(__file__).resolve()]))
PLAN = dict(key=cl.KEY, fractions=[.10, .25, .40, .55, .70, .85], late=.25, urgency=.25,
            toll=.5, shares=cl.PLAN['shares'], horizon=120, groups=cl.PLAN['groups'],
            windows={k:cl.lm.STARTS[k+'_fixed'] for k in ('early','late')}, dates=mj.DATES[2:16],
            clocks=[mj.LABELS[i] for i in (9,11,33,35)], metrics=['pi','qi','ib','post'],
            stocks=['current','previous','opening'], tol=1.e-10,
            series=cl.NAMES+['dual'], benchmark='221 stationary normalization; retrospective monthly clocks; 215 tapes',
            scope='Fixed-regime tangents, no path exclusion, no nonlinear or estimation claim.')


class Branch:
    """Keep the original adjustment and cost equations to evaluate the inventory multiplier."""
    def __init__(self, e):
        require(e in PLAN['fractions'], 'Advance grid')
        base = self.raw = cl.fa.fj.model(cl.fa.fj.CASES[cl.KEY])
        cl.fa.check_model(base)
        require((base.e,base.late,base.share,base.tau,base.loss)==(.25,.25,.25,.5,.99),
                'Baseline allocation')
        base.base_model.e = e
        self.binding = True
        # feed_audit.detail reconstructs dedicated *capacity* from c0. Supply
        # its equivalent benchmark order in that ledger only, so the installed
        # allocation stays fixed. Recovery, equations and pricing use raw.
        ref = base.ded*base.c0.q/(base.tau*(1-e+e/base.loss))
        self.c0 = replace(base.c0,commitment=ref)
        cl.fa.check_model(self)

    def __getattr__(self, name):
        return getattr(self.raw,name)

    def conditions(self, x, a, f, scaled=True, probabilities=None):
        r = self.raw.conditions(x,a,f,scaled,probabilities).reshape(len(x),self.nu)
        if self.binding:
            # Replace the whole Euler equation, including stock adjustment.
            r[:,19] = a['inv']/(self.qref if scaled else 1.)
        return r.ravel()


def multiplier(m,x,z,nxt):
    f = {k:v[:,None] for k,v in nxt.items()}
    return m.raw.conditions(x,z,f,False,np.ones(1)).reshape(len(x),-1)[:,19]


def solve(e):
    m = Branch(e)
    def station(v):
        return cl.anchor(m,v)[-1]
    def root(v):
        r = least_squares(station,v,jac='3-point',xtol=1.e-13,ftol=1.e-13,gtol=1.e-13)
        require(r.success and np.max(abs(r.fun))<1.e-10, 'Stationary root')
        return r.x,int(r.nfev)
    v,n = root(np.zeros(24))
    x,y,z,_ = cl.anchor(m,v)
    zero = float(multiplier(m,x[None],z,z)[0])
    require(abs(z['inv'][0])<1.e-12 and abs(zero)>PLAN['tol'],'Distinct regime')
    m.binding = zero>0.
    if not m.binding:
        v,n2 = root(v)
        n += n2
    x,y,z,_ = cl.anchor(m,v)
    m.raw.center,m.raw.positive_anchor = x,y
    m.raw.hedge_scale = float(y[0])
    result = cl.re.select_portfolio(cl.PortfolioView(m))
    s = result['solution']
    h = s['holdings']
    x[m.hslice] = h[:2]
    z = m.recover(x[None],y[None],h[None])
    f = {k:u[:,None] for k,u in z.items()}
    gap = float(multiplier(m,x[None],z,z)[0])
    cur = cl.fa.detail(m,x[None],z)
    errors = m.conditions(x[None],z,f,False,np.ones(1))
    eig = s['closed_eigenvalues']
    a = {k:float(z[k][0]) for k in cl.NAMES[:9]}
    a.update(half=(a['inv']+a['physical'])/2,dual=gap)
    a['months'] = {k:a[k]/a['q'] for k in ('inv','half','physical')}
    q = dict(nfev=n,zero_gap=zero,root=bool(result['portfolio_solver_success']),
             steady=float(max(abs(errors))),ledger=float(cur['peak'][0]),
             transfer=float(max(abs(m.prob@m.successors(x[None],z)[0]-x))),
             floor=float(cur['floor'][0]),linear=float(s['linear_equation_max_residual']),
             neutral=int(sum(abs(eig-1)<2.e-7)),radius=float(max(abs(eig))),
             variance=float(result['pricing']['conditional_spot_variance']),
             collateral=float(result['zero_risk_anchor_collateral_slack']),
             portfolio=float(result['portfolio_scaled_residual']),holdings=h.tolist())
    tech = dict(kI=float(m.kI),kR=m.kR,kB=m.kB,feed=m.feed0.tolist(),allocation=float(m.ded),
                chi=float(m.chi),slopes=m.slopes.tolist(),omega=m.p.omega_bar,alpha=m.p.alpha_c,
                flow=m.p.alpha_s,shocks=list(m.p.shock_scales),survival=m.loss,share=m.share,
                late=m.late,process=m.tau,adjust=m.p.adjustment_c,arrival=[m.now,m.later,m.end],
                reference_q=m.raw.c0.q,reference_p=m.raw.c0.spot,urgency=float(m.u))
    return m,s,dict(binding=m.binding,anchor=a,quality=q,technology=tech)


def derivatives(m,s):
    """First-order log responses except the raw multiplier and zero free stock (in levels)."""
    def sample(v):
        x = m.center+v*m.scale
        z = cl.decision(m,s,x)
        xp = m.successors(x,z).mean(1)
        nxt = cl.decision(m,s,xp)
        f = {k:w[:,None] for k,w in nxt.items()}
        err = m.conditions(x,z,f,False,np.ones(1))
        vals = [z[k] if k=='inv' and m.binding else np.log(z[k]) for k in cl.NAMES[:9]]
        vals.extend([vals[8]-vals[0],np.log((z['physical']+z['inv'])/2),multiplier(m,x,z,nxt)])
        return np.column_stack(vals).T,(xp/m.scale).T,err
    d = 1.e-20
    j,t,r = (u.imag/d for u in sample(1j*d*np.eye(m.ns)))
    errs = [float(abs(t-s['transition']).max()),float(abs(j[8]-j[0]@t).max()),float(abs(r).max())]
    for step in (1.e-4,1.e-5):
        a,b = (sample(k*step*np.eye(m.ns)) for k in (1,-1))
        errs.extend([float(abs((a[0]-b[0])/(2*step)-j).max()),
                     float(abs((a[2]-b[2])/(2*step)).max())])
    require(max(errs)<1.e-7,'Derivative check')
    return j,errs



def witness(m,s,j,k,constant,slope,bounds):
    """Earliest attainable first-order sign reversal for the tested inequality."""
    fail = np.flatnonzero(bounds < -PLAN['tol'])
    if not len(fail):
        return None
    length = int(fail[0]+1)
    # Dynamic adjoint, independent of the impulse convolution. The effect of
    # each dated sign is minimized separately; zero loadings receive +1.
    row = slope*j[k]
    sequence = []
    for _ in range(length):
        load = row[:4]*m.p.shock_scales/m.scale[:4]
        sequence.append(np.where(load>0.,-1.,1.))
        row = row@s['transition']
    signs = np.array(sequence[::-1])
    state = np.zeros((length+1,m.ns))
    for n,eps in enumerate(signs):
        require((m.eps==eps).all(axis=1).any(),'Unknown sign')
        state[n+1] = s['transition']@state[n]
        state[n+1,:4] += eps*m.p.shock_scales/m.scale[:4]
    x = m.center+state*m.scale
    z = cl.decision(m,s,x)
    ledger = cl.fa.detail(m,x,z)
    slack = constant+slope*(state@j[k])
    require(abs(slack[-1]-bounds[length-1])<1.e-12 and min(slack[:-1])>=-PLAN['tol']
            and slack[-1]<-PLAN['tol'], 'First feasible sign reversal')
    return dict(step=length,signs=signs.astype(int).tolist(),slack=slack.tolist(),
                floor=float(min(ledger['floor'])),trigger=x[-1].tolist())


def simulate(m,s,j,tape,a):
    ir = cl.responses(m,s,j)
    n,t = tape.shape
    panels = np.zeros((n,t,len(PLAN['series'])))
    u = m.eps[tape]
    states = np.zeros((n,t,m.ns))
    for i in range(1,t):
        panels[:,i] = np.einsum('tks,nts->nk',ir[:i],u[:,i-1::-1])
        states[:,i] = states[:,i-1]@s['transition'].T
        states[:,i,:4] += u[:,i-1]*m.p.shock_scales/m.scale[:4]
    err = float(abs(states@j.T-panels).max())
    x = m.center + states*m.scale
    # The time-t inherited opening is last month's sold and unsold stock
    # after survival. Delivery due now is predetermined, not the new order.
    end = a['half']*(1+panels[:,:,10])
    opening = m.loss*x[:,:,18]+.5*m.e*x[:,:,19]
    shift = float(np.max(abs(opening[:,1:]-m.loss*end[:,:-1])))
    require(max(err,shift)<1.e-11,'Stock and state recursion')
    cur = x.reshape(-1,m.ns)
    z = cl.decision(m,s,cur)
    detail = cl.fa.detail(m,cur,z)
    # Check signs from a tangent in levels, including the original Euler row
    # as the shadow price in the binding branch. Save the entire failure mask.
    k = 11 if m.binding else 2
    slope,constant = (1.,a['dual']) if m.binding else (a['inv'],a['inv'])
    slack = constant+slope*panels[:,:,k]
    require(np.max(abs(panels[:,:,2 if m.binding else 11]))<1.e-10,'Active equation')
    bounds = constant-slope*np.cumsum(abs(ir[:,k]).sum(1))
    domain = detail['floor'].reshape(n,t)
    bad = (slack < -PLAN['tol']) | (domain < -PLAN['tol'])
    first = np.argmax(np.column_stack((bad,np.ones(n,dtype=bool))),axis=1)
    first_step = constant+slope*(m.eps@ir[0,k])
    summary = dict(n=n*t,recursion=err,opening=shift,floor=float(domain.min()),
                   ledger=int((domain < -PLAN['tol']).sum()),min_slack=float(slack.min()),
                   failures=int(bad.sum()),paths=int((first<t).sum()),
                   first=int(first.min()) if bad.any() else None,
                   first_step_min=float(first_step.min()),
                   first_step_bad=int((first_step < -PLAN['tol']).sum()),
                   min_bound=float(bounds[t-2]),bound_horizon=t-1,
                   witness=witness(m,s,j,k,constant,slope,bounds[:t-1]),
                   support_holds=bool(bounds[t-2] >= -PLAN['tol']))
    return dict(tape=tape,impact=ir,states=states,panels=panels,opening=opening,
                slack=slack,bad=bad,domain=domain,policy=s['policy'],transition=s['transition'],
                jacobian=j,center=m.center,anchor=m.positive_anchor,holdings=s['holdings'],
                scale=m.scale,eps=m.eps),summary


JOINT = dict(price=[0],output=[1],raw=[2],post=[3],post_joint=[0,1,3])


def counts(sample,observed):
    inside = (sample>=observed.min(axis=0)) & (sample<=observed.max(axis=0))
    out = {}
    for label,idx in JOINT.items():
        ok = inside[:,:,idx].all(axis=2)
        out[label] = {k:int(x.sum()) for k,x in zip(PLAN['stocks'],ok.T,strict=True)}
        out[label]['both'] = int(ok[:,:2].all(axis=1).sum())
    return out


def timing(d):
    require(d.shape[1:]==(15,4),'Fixed 16 months')
    results = []
    # All log levels are relative to the first month. That constant drops
    # from correlations (and from partial correlations with an intercept).
    change = d[:,:,2]
    for stock in (change[:,1:],change[:,:-1],np.cumsum(change[:,:-1],axis=1)):
        x = d[:,1:].copy()
        x[:,:,2] = stock
        results.append(mj.profiles(x)[:,[1,3,5,6]])
    return np.stack(results,axis=1)


def market(base):
    panel,_,_,_ = mj.observations(base,base/'夜间推进_20261223')
    all15 = panel[:,:15]
    partial = mj.profiles(all15)[:,6]
    np.testing.assert_allclose([min(partial),max(partial)],read(cl.OUT)['bounds'],atol=1.e-11,rtol=0.)
    return timing(all15[[mj.LABELS.index(k) for k in PLAN['clocks']]])


def compare(d,report,limits,observed):
    panels = d['panels']
    report['windows'] = {}
    for tag,starts in PLAN['windows'].items():
        group = report['windows'][tag] = {}
        for k in ('inv','half','physical'):
            if k=='inv' and report['binding']:
                continue
            j = cl.NAMES.index(k)
            all15 = np.concatenate([cl.series(panels,j,t) for t in starts])
            sample = d[tag+'_'+k] = timing(all15)
            lag = dict(n=len(sample),median=np.median(sample,axis=0).tolist(),
                       counts=counts(sample,observed))
            group[k] = dict(timing=lag,concurrent=cl.summary(all15,limits))
        group['invalid_windows'] = sum(int(np.sum(d['bad'][:,:t+16].any(1))) for t in starts)
        # A path which has left its local regime cannot re-enter as a fresh
        # path by starting the measurement window after the first failure.


def validate(v):
    check_hashes(v,FILES)
    ref = read(cl.OUT)['cases']['reference']
    require(v['plan']==PLAN and list(v['cases'])==[str(e) for e in PLAN['fractions']]
            and v['surveys']==read(fc.OUT)['sizes'] and np.shape(v['observed'])==(4,3,4)
            and np.max(abs(np.asarray(v['observed'])))<=1.
            and v['limits']==read(cl.OUT)['bounds'] and not v['estimated'] and not v['nonlinear'],
            'Complete plan and comparison data')
    base = v['cases']['0.25']
    for key,r in v['cases'].items():
        a,q,w = r['anchor'],r['quality'],r['support']
        t,b = r['technology'],r['binding']
        require(t==base['technology'] and (t['share'],t['late'],t['process'])==(.25,.25,.5)
                and t['shocks']==[.0025,.01,.01,.01] and t['arrival']==[.25,.5,.25]
                and len(r['archive'])==64,'Fixed technology')
        require(q['root'] and q['neutral']==3 and q['radius']<1.00002
                and max(q[k] for k in ('steady','ledger','transfer','linear'))<1.e-9
                and max(q['portfolio'],*q['derivatives'])<1.e-7
                and q['floor']>=-PLAN['tol'] and min(q['variance'],q['collateral'])>0,
                'Equilibrium and first-order conditions')
        require((q['zero_gap']>0)==b and (abs(a['inv'])<1.e-10 if b else a['inv']>0.)
                and (a['dual']>0. if b else abs(a['dual'])<1.e-10)
                and min(a[k] for k in ('q','spot','c','hurry','physical'))>0.,'KKT regime')
        e = float(key)
        paid = e*a['c']/t['survival']
        np.testing.assert_allclose([a['earmarked'],a['client'],a['physical'],a['half'],a['spot']],
                                   [.5*paid,.5*paid,a['inv']+paid,a['inv']+.5*paid,a['forward']],
                                   atol=1.e-10,rtol=0.)
        for k,y in a['months'].items():
            require(abs(y-a[k]/a['q'])<1.e-10,'Stock scale')
        require(w['n']==5760 and w['bound_horizon']==119 and max(w['opening'],w['recursion'])<1.e-11
                and 0<=w['paths']<=48 and w['paths']<=w['failures']<=w['n']
                and 0<=w['first_step_bad']<=16 and w['min_bound']<=w['min_slack']+1.e-11
                and w['support_holds']==(w['min_bound']>=-PLAN['tol'])
                and (w['first'] is None)==(w['failures']==0)
                and (w['failures']==0)==(w['ledger']==0 and w['min_slack']>=-PLAN['tol']),
                'No loss of regime failures')
        trace = w['witness']
        require((trace is None)==w['support_holds'],'Full support check')
        if trace is not None:
            signs = np.array(trace['signs'])
            require(signs.shape==(trace['step'],4) and (abs(signs)==1).all()
                    and len(trace['slack'])==trace['step']+1 and min(trace['slack'][:-1])>=-PLAN['tol']
                    and trace['slack'][-1]<-PLAN['tol'] and trace['floor']>=-PLAN['tol']
                    and len(trace['trigger'])==27,'First adverse path')
        for tag,n in [('early',96),('late',144)]:
            g = r['windows'][tag]
            require(0<=g['invalid_windows']<=n and (not b)==('inv' in g),'Timing coverage')
            for k in (['half','physical'] if b else ['inv','half','physical']):
                u,h = g[k]['timing'],g[k]['concurrent']
                med = np.array(u['median'])
                require(u['n']==h['n']==n and med.shape==(3,4) and abs(med).max()<=1.00000001
                        and 0<=h['inside']<=n and len(h['median'])==11 and min(h['median'][7:])>0,
                        'All fixed windows')
                require(set(u['counts'])==set(JOINT),'Timing tests')
                for c in u['counts'].values():
                    require(0<=c['both']<=min(c['current'],c['previous']) and max(c.values())<=n,
                            'Joint windows')
                if r is base:
                    prior = ref['windows'][tag][k]
                    np.testing.assert_allclose(h['median'],prior['median'],atol=1.e-9,rtol=0.)
                    require(h['inside']==prior['inside'],'221 baseline')
    return v


def run(base,out):
    private_directory(out)
    for mod in (cl,fc,mj):
        check_hashes(read(mod.OUT),mod.FILES)
    observed = market(base)
    require(fc.scale(base)==read(fc.OUT)['sizes'],'Matched survey volumes')
    v = dict(plan=PLAN,sha256_lf=fingerprints(FILES),observed=observed.tolist(),
             limits=read(cl.OUT)['bounds'],surveys=read(fc.OUT)['sizes'],
             cases={},estimated=False,nonlinear=False)
    tape = np.concatenate([cl.draws(g) for g in PLAN['groups']])
    for e in PLAN['fractions']:
        m,s,r = solve(e)
        j,r['quality']['derivatives'] = derivatives(m,s)
        d,r['support'] = simulate(m,s,j,tape,r['anchor'])
        compare(d,r,v['limits'],observed)
        path = out/(str(e)+'.npz')
        with path.open('xb') as stream:
            np.savez_compressed(stream,**d)
        r['archive'] = digest(path)
        v['cases'][str(e)] = r
        print(e,r['anchor']['months'],r['support']['failures'],flush=True)
    write_json(out/'audit.json',validate(v))


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--base',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    args = p.parse_args()
    run(args.base,args.out)
