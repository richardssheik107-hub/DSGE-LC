"""Stock and price-output restrictions across the reservation regimes."""
import argparse
from pathlib import Path

import numpy as np

from . import reserved as rv, batch_grid as bg
from .record import (VERIFY,read,check_hashes,fingerprints,require,finish,
                     close,write_json,private_directory)

SCOPE = rv.SCOPE
OUT = VERIFY/'lc_evidence_reserved_grid_20261220.json'
FILES = list(dict.fromkeys([*rv.FILES,*bg.FILES,bg.OUT,Path(__file__).resolve()]))


def solve(design):
    m = rv.Reserved(**design)
    h = rv.b.op.re.select_portfolio(m)
    s = h['solution']
    eig = s['closed_eigenvalues']
    check = dict(anchor=m.stationary_check(s),neutral=int(np.sum(abs(eig-1)<2e-7)),
                 radius=float(np.max(abs(eig))),hedge=float(h['portfolio_scaled_residual']),
                 status=bool(h['portfolio_solver_success']),linear=float(s['linear_equation_max_residual']),
                 margin=float(h['zero_risk_anchor_collateral_slack']))
    require(check['linear']<1e-8 and check['hedge']<1e-7 and check['neutral']==3 and
            check['radius']<1.00002 and check['margin']>0,'Local branch')
    return m,h,check


def supports(m,h,tape):
    s = h['solution']
    center = m.moving_center(h['coefficients'])
    def given(z):
        x = center+m.scale*z
        u = m.positive_anchor*np.exp(s['policy']@z)
        return x,m.recover(x[None],u[None],s['holdings'][None])
    keys = ['free','seller','client','total','dual','urgent','ordinary','own','fee','early_fee',
            'prepaid','ds','q','capacity','collateral','order','due','book','toll']
    def at(z):
        x,c = given(z)
        _,fp = given(s['transition']@z)
        f = {k:v[:,None,...] for k,v in fp.items()}
        gap = m.extras(c,f,np.ones(1))[1]
        d = c['delivered']-c['earmarked']-c['client']
        ordinary = (1-m.share)*d - m.tau*(1-m.e)*c['due']
        # h_F is held at its leading order here. This slack is a diagnostic only.
        margin = c['next_bonds'][:,3]*c['bond_price']-c['collateral']*c['spot']*abs(c['h'][:,2])
        return np.concatenate([c['inv'],c['earmarked'],c['client'],c['physical'],gap,c['hurry'],
            ordinary,c['own'],c['fee'],c['fee']-m.share*c['U'],c['spot']-m.share*c['U'],
            c['ds'],c['q'],c['capacity']-c['q'],margin,c['c'],c['due'],
            c['c']+m.late*x[5],c['toll']])
    base = at(np.zeros(m.ns))
    J = rv.b.op.re.complex_jacobian(at,np.zeros(m.ns))
    K = np.eye(m.ns,4)*np.array(m.p.shock_scales)/m.scale[:4]
    span = np.zeros_like(base)
    co = []
    for _ in range(SCOPE['months']):
        load = J@K
        span += abs(load).sum(axis=1)
        co.append(load)
        K = s['transition']@K
    floor = dict(zip(keys,(base-span).tolist(),strict=True))
    upper = dict(zip(keys,(base+span).tolist(),strict=True))
    relevant = ['urgent','ordinary','own','ds','q','capacity','order','due','book',
                'free' if m.interior else 'dual']
    if m.e>0:
        relevant.append('prepaid')
    if m.tau>0:
        relevant.append('early_fee' if m.e>0 else 'fee')
    limits = min(floor[k] for k in relevant)
    # Distinguish the base active set from its support over sign histories.
    witness = {}
    for k in relevant:
        if floor[k] <= 0:
            j = keys.index(k)
            tape0 = np.where(np.array(co)[::-1,j,:]>0,-1.,1.)
            st = np.zeros(m.ns)
            for row in tape0:
                st = s['transition']@st
                st[:4] += np.array(m.p.shock_scales)*row/m.scale[:4]
            close(base[j]+J[j]@st,floor[k],1e-11)
            witness[k] = dict(terminal=floor[k],signs=tape0.astype(int).tolist())
    st = np.zeros((len(tape),m.ns))
    ratios,bad = [],[]
    idx = [keys.index(k) for k in relevant]
    for col in tape.T:
        st = st@s['transition'].T
        st[:,:4] += m.eps[col]*np.array(m.p.shock_scales)/m.scale[:4]
        levels = base+st@J.T
        ratios.append(levels[:,3]/levels[:,12])
        bad.append(np.min(levels[:,idx],axis=1)<=0)
    return dict(lower=floor,upper=upper,min_relevant=limits,
                maximum_ratio_bound=float(upper['total']/floor['q']) if floor['q']>0 else None,
                sample_peak_ratio=float(np.max(ratios)),
                crossed=int(np.any(bad,axis=0).sum())),witness


def impact(m,h):
    x = np.tile(m.moving_center(h['coefficients']),(16,1))
    x[:,:4] += m.eps*np.array(m.p.shock_scales)
    z = m.controls(h['coefficients'],x)
    f = m.controls(h['coefficients'],m.successors(x,z).reshape(-1,m.ns))
    g = {k:v.reshape(16,16,*v.shape[1:]) for k,v in f.items()}
    res = m.conditions(x,z,g,False).reshape(16,-1)
    physical = z['q']+m.loss*x[:,18]+m.e*x[:,19]-z['ds']-z['due']-z['physical']
    res0 = z['output']-z['consumption'].sum(axis=1)-sum(z[k] for k in
           ['cq','cj','storage','ac','extra'])-m.charge_store*(z['client']+z['earmarked'])
    gap = m.extras(z,g,m.prob)[1]
    residual = np.column_stack([res[:,:11],res[:,13:],physical,res0,
                                np.minimum(gap,0.) if not m.interior else gap])
    require(abs(physical).max()<1e-12,'Physical clearing')
    return dict(raw_failed=int(np.sum(abs(residual).max(axis=1)>1e-8)),peak=float(abs(residual).max()),
                physical=float(abs(physical).max()),minimum_gap=float(gap.min()))


def validate(v):
    check_hashes(v,FILES)
    ref = bg.validate(read(bg.OUT))
    cases = list(rv.designs())
    require(v['scope']==SCOPE and len(cases)==90 and v['benchmark']==ref['benchmark'],'Design')
    require(sorted(r['id'] for r in v['cases']+v['failures'])==list(range(90)),'Coverage')
    for t in v['cases']+v['failures']:
        require(t['design']==cases[t['id']],'Ordering')
    for t in v['cases']:
        a,g,s = t['anchor'],t['check'],t['support']
        close(a['total'],a['free']+a['customer']+a['reserved'],1e-13)
        close(a['reserved']+a['customer'],t['design']['advance']*a['order']/(a['q']*.99),1e-12)
        require(g['linear']<1e-8 and g['hedge']<1e-7 and g['anchor']<1e-10 and
                g['neutral']==3 and g['radius']<1.00002 and max(t['fd'][2:])<2e-7 and
                abs(a['resource'])<1e-10 and abs(a['gap']*a['free'])<1e-10 and
                min(a['free'],a['gap'])>=-1e-10 and
                t['branch']==('interior' if a['free']>0 else 'corner'),'Branch audit')
        require(t['physical']<1e-12 and 0<=t['raw_failed']<=16 and
                (s['min_relevant']>0 or s['witnesses']>0),'Invalid status')
        require(s['min_relevant']<=0 or s['crossed']==0,'Support violation')
        for row in t['local']:
            close(sum(row['contribution']),row['shape'][2])
        if t['design']['advance']==0:
            k = {n:z for n,z in t['design'].items() if n!='advance'}
            if not k['processing']:
                k['routing'] = 0
            other = next(x for x in ref['cases'] if x['design']==k)
            for a0,b0 in zip(t['local'],other['local'],strict=True):
                require(np.max(abs(np.array(a0['shape'])-b0['shape']))<1e-8,'Nested moments')
    return v


def run(out):
    saved = private_directory(out)
    sig = fingerprints(FILES)
    bench = bg.validate(read(bg.OUT))['benchmark']
    tape = np.random.default_rng(SCOPE['seed']).integers(16,size=(SCOPE['paths'],SCOPE['months']))
    cases,failures,series = [],[],[]
    for i,case in enumerate(rv.designs()):
        try:
            m,h,check = solve(case)
            fd = bg.au.prior.differences(m,h)
            ir,_ = bg.og.loadings(m,h)
            local = [bg.moment(ir,lo,hi,v['sd'])[0] for (lo,hi),v in zip(
                     bg.PLAN['windows'],bench,strict=True)]
            support,witness = supports(m,h,tape)
            support['witnesses'] = len(witness)
            t = dict(id=i,design=case,check=check,fd=fd,local=local,anchor=m.anchor_check,
                     branch='interior' if m.interior else 'corner',support=support,**impact(m,h))
            cases.append(t)
            series.append(dict(id=i,witness=witness,loadings=ir.tolist()))
            print(i,t['branch'],round(support['min_relevant'],6),round(local[1]['shape'][2],4),flush=True)
        except (ValueError,RuntimeError,ArithmeticError,np.linalg.LinAlgError) as err:
            failures.append(dict(id=i,design=case,error=str(err)[:300]))
            print('failed',failures[-1],flush=True)
    v = validate(dict(sha256_lf=sig,scope=SCOPE,benchmark=bench,cases=cases,failures=failures))
    return finish(saved,v,{'branches.csv':series})


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--out',type=Path)
    cli.add_argument('--publish',action='store_true')
    opt = cli.parse_args()
    require(not opt.publish or opt.out,'Recompute before publishing')
    v = run(opt.out) if opt.out else validate(read(OUT))
    if opt.publish:
        write_json(OUT,v)
    print(len(v['cases']),len(v['failures']))
